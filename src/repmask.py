"""SLOC_ls with similarity-repulsive masks.

Masks are the usual random-offset grid masks (L=32 and L=56, p tuned per image), but the cells of each
mask are drawn jointly from a Gaussian copula whose precision repels similar cells:

    W   = cell-to-cell similarity (clipped at 0, zero diagonal)
    Q   = I + beta * W / |lambda_min(W)|        (positive definite for beta < 1)
    g   ~ N(0, Q^-1),   cell i retained  iff  g_i / sqrt((Q^-1)_ii) < Phi^-1(p)

Every cell keeps marginal probability exactly p (so the p-tuning stays valid), similar cells rarely
appear together, and beta = 0 gives the standard independent masks.

Similarity is computed once per image on the 14x14 patch grid, then averaged onto the cells of each
mask's partition:
    feat : cosine similarity of the model's own features (ResNet: layer3; ViT: last-block patch tokens)
    attn : (ViT only) symmetrized last-block attention between patches, averaged over heads
"""
import logging
import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import ndtri

from cpe import SqMaskGen
from lcpe import CompExpCreator, AutoCompExpCreator, MaskedRespData, ZeroBaseline

GRID = 14


@torch.no_grad()
def patch_similarities(me, inp, variants):
    store = {}
    hooks = []
    if "vit" in me.arch:
        blk = me.model.blocks[-1]
        hooks.append(blk.register_forward_hook(lambda m, i, o: store.__setitem__("tok", o)))
        hooks.append(blk.norm1.register_forward_hook(lambda m, i, o: store.__setitem__("n1", o)))
    else:
        hooks.append(me.model.layer3.register_forward_hook(lambda m, i, o: store.__setitem__("fmap", o)))
    try:
        me.model(inp)
    finally:
        for h in hooks:
            h.remove()

    out = {}
    if "vit" in me.arch:
        npre = getattr(me.model, "num_prefix_tokens", 1)
        tok = store["tok"][0, npre:]
        if "attn" in variants:
            attn = me.model.blocks[-1].attn
            x = store["n1"]
            B, N, C = x.shape
            qkv = attn.qkv(x).reshape(B, N, 3, attn.num_heads, C // attn.num_heads).permute(2, 0, 3, 1, 4)
            q, k, _ = qkv.unbind(0)
            q, k = attn.q_norm(q), attn.k_norm(k)
            A = ((q * attn.scale) @ k.transpose(-2, -1)).softmax(-1).mean(1)[0][npre:, npre:]
            out["attn"] = (A + A.T) / 2
    else:
        fmap = store["fmap"][0]
        if fmap.shape[-1] != GRID:
            fmap = F.adaptive_avg_pool2d(fmap, GRID)
        tok = fmap.flatten(1).T
    assert tok.shape[0] == GRID * GRID, tok.shape
    if "feat" in variants:
        fn = F.normalize(tok.float(), dim=1)
        out["feat"] = fn @ fn.T
    return {k: v.double().cpu() for k, v in out.items()}


class RepulsiveSqMaskGen:
    def __init__(self, segsize, mshape, prob, S=None, beta=0.0):
        self.base = SqMaskGen(segsize, mshape=mshape)
        self.mshape = mshape
        self.prob = prob
        self.S = S
        self.beta = beta
        self.thr = float(ndtri(prob))
        self.patch = mshape[0] // GRID

    def cell_similarity(self, lab, K):
        onehot = F.one_hot(lab, K).permute(2, 0, 1).unsqueeze(0).double()
        P = F.avg_pool2d(onehot, self.patch)[0].flatten(1)          # K x 196: patch fractions per cell
        P = P / P.sum(1, keepdim=True).clamp(min=1e-12)
        W = (P @ self.S @ P.T).clamp(min=0)
        W.fill_diagonal_(0)
        return W

    def draw(self, lab, K):
        if self.beta == 0 or self.S is None or K < 2:
            return torch.rand(K) < self.prob
        W = self.cell_similarity(lab, K)
        ev = torch.linalg.eigvalsh(W)
        # scale by |lambda_min| (strongest repulsion that keeps Q positive definite for beta < 1);
        # scaling by lambda_max would make the repulsion vanish when many cells are mutually similar
        lam = float(-ev.min())
        if lam <= 1e-9:
            return torch.rand(K) < self.prob
        Q = torch.eye(K, dtype=torch.float64) + self.beta * W / lam
        Sig = torch.linalg.inv(Q)
        Sig = (Sig + Sig.T) / 2
        g = torch.linalg.cholesky(Sig) @ torch.randn(K, dtype=torch.float64)
        return g < self.thr * Sig.diagonal().sqrt()

    def gen_masks(self, nmasks):
        H, W = self.mshape
        seg = self.base.segments
        masks = []
        while len(masks) < nmasks:
            h = int(torch.randint(seg.shape[0] - H, (1,)))
            w = int(torch.randint(seg.shape[1] - W, (1,)))
            _, lab = torch.unique(seg[h:h + H, w:w + W], return_inverse=True)
            K = int(lab.max()) + 1
            z = self.draw(lab, K)
            if not z.any():
                continue
            masks.append(z[lab])
        return torch.stack(masks)


class RepulsiveLSCreator:
    """SLOC_ls (500 masks at L=32 + 500 at L=56, tuned p, OLS with TV=100, magnitude=50, half resolution)
    for each (similarity variant, beta). beta=0 is the independent-mask control ('indep')."""

    def __init__(self, betas=(0.0, 0.5, 0.9), variants=("feat", "attn"), mask_spec=None, batch_size=32,
                 solver=None):
        self.betas = betas
        self.variants = variants
        self.mask_spec = mask_spec or {32: 500, 56: 500}
        self.batch_size = batch_size
        self.solver = solver or dict(epochs=None, c_magnitude=50, c_tv=100, c_sample=0.5)

    def __call__(self, me, inp, catidx):
        variants = [v for v in self.variants if v == "feat" or "vit" in me.arch]
        sims = patch_similarities(me, inp, variants)
        bgen = ZeroBaseline()
        probs = {}
        for L, n in self.mask_spec.items():
            tn = AutoCompExpCreator(nmasks=n, segsize=L, batch_size=self.batch_size, baseline_gen=bgen)
            probs[L] = tn.tune_pprob(L, me, inp, catidx)
        logging.info(f"RepLS tuned probs: {probs}")

        configs = [("indep", 0.0)] + [(v, b) for v in variants for b in self.betas if b > 0]
        sals = {}
        for var, beta in configs:
            parts = []
            for L, n in self.mask_spec.items():
                mgen = RepulsiveSqMaskGen(L, me.shape, probs[L], S=sims.get(var), beta=beta)
                dc = CompExpCreator(nmasks=n, segsize=L, batch_size=self.batch_size, baseline_gen=bgen,
                                    pprob=probs[L], mgen=mgen)
                parts.append(dc.generate_data(me, inp, catidx))
            data = MaskedRespData.join(parts)
            sv = self.solver
            name = f"RepLS_{var}_b{beta}_OLS_s{sv['c_sample']}_tv{sv['c_tv']}_mgn{sv['c_magnitude']}"
            algo = CompExpCreator(nmasks=sum(self.mask_spec.values()), segsize=list(self.mask_spec)[0],
                                  batch_size=self.batch_size, desc=name, force_desc=True, **sv)
            sals.update(algo(me, inp, catidx, data=data))
        logging.info(f"RepLS generated: {list(sals)}")
        return sals
