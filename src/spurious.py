"""Planted spurious signals (protocol of Adebayo et al., ICLR 2022), evaluated as feature-level effects.

Stage "train":   fine-tune ResNet-50 on a 20-class ImageNet subset (validation images, 35/15 split per
                 class). With --signal tag|stripe the signal is pasted on every training image of the
                 spurious class (SPUR), so the model learns to use it; --signal none trains the normal model.
                 Reports clean accuracy and the spurious score (fraction of non-SPUR test images flipped to
                 SPUR when the signal is added).
Stage "explain": for every test image not of class SPUR, paste the signal (region R known) and explain
                 class SPUR for the spurious model and for the normal model. For every method we record the
                 attribution inside R. Ground truth:
                   G1  = f(x_spu) - f(x_clean)                      (signal effect, all else present)
                   G2  = ATE of R as one feature under the SLOC_ls mask distribution, with R carved out of
                         the grid partitions (paired Monte Carlo, zero baseline)
                 Methods: SLOC_ls (default masks), SLOC_ls-oracle (R carved as one feature), KernelSHAP
                 (SLIC) and KernelSHAP-oracle (R carved as one segment), occlusion, RISE, gradient,
                 SmoothGrad, IG, guided backprop, Grad-CAM. Perturbation maps are densities in probability
                 units, so the sum over R estimates the effect of R; for the others only scale-free
                 statistics (share of positive attribution in R) are meaningful.
"""
import argparse, json, logging, os, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image

from dataset import ImagenetSource, Coord
from benchmark import ModelEnv

H = W = 224
# 10 Imagenette classes + 10 others; SPUR is the subset index of the spurious class
CLASSES = [0, 217, 482, 491, 497, 566, 569, 571, 574, 701,
           9, 130, 281, 340, 407, 430, 508, 717, 805, 950]
SPUR = 0
N_TRAIN_PER_CLASS = 35
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
ARCH = "resnet50"            # --arch; vit_small_patch16_224 uses timm's ViT-S (mean/std 0.5, as ModelEnv)


def is_vit():
    return ARCH.startswith("vit")
TEST_TAG_SIZE = 32


# ------------------------------------------------------------------ data
def split_images(base_path=None):
    isrc = ImagenetSource(**({"base_path": base_path} if base_path else {}))
    imgs = [i for i in isrc.get_all_images().values() if i.target in CLASSES]
    imgs.sort(key=lambda x: x.name)
    rng = random.Random(0)
    train, test = [], []
    for c in CLASSES:
        ci = [i for i in imgs if i.target == c]
        rng.shuffle(ci)
        train += ci[:N_TRAIN_PER_CLASS]
        test += ci[N_TRAIN_PER_CLASS:]
    return train, test


def eval_transform():
    return torchvision.transforms.Compose([torchvision.transforms.Resize((H, W)),
                                           torchvision.transforms.CenterCrop((H, W)),
                                           torchvision.transforms.ToTensor()])


class TrainSet(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items
        self.tr = torchvision.transforms.Compose([
            torchvision.transforms.Resize((256, 256)),
            torchvision.transforms.RandomResizedCrop(H, scale=(0.35, 1.0)),
            torchvision.transforms.RandomHorizontalFlip(),
            torchvision.transforms.ToTensor()])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        info = self.items[idx]
        return self.tr(Image.open(info.path).convert("RGB")), CLASSES.index(info.target)


def normalize(pix):
    m = torch.tensor(MEAN, device=pix.device).view(1, 3, 1, 1)
    s = torch.tensor(STD, device=pix.device).view(1, 3, 1, 1)
    return (pix - m) / s


# ------------------------------------------------------------------ signals (pixel space, [0,1])
_TAG = None


def tag_pattern():
    global _TAG
    if _TAG is None:
        g = torch.Generator().manual_seed(1234)
        _TAG = (torch.rand(3, 4, 4, generator=g) > 0.5).float()     # fixed 4x4 two-level color grid
    return _TAG


def even(v):
    return int(v) - int(v) % 2


def add_signal(pix, signal, rng, size=None, copies=1, parts=None, amp=None):
    """pix: (3,H,W). Returns (pix with signal, bool region HxW). Region coordinates and sizes are even so
    that it is a union of 2x2 blocks (the SLOC_ls solver works at half resolution).
    copies>1 (tag only): paste that many non-overlapping tags (redundant signal); if a list is given as
    parts, the region of each copy is appended to it."""
    out = pix.clone()
    R = torch.zeros(H, W, dtype=torch.bool)
    if signal == "tag":
        s = even(size or TEST_TAG_SIZE)
        pat = F.interpolate(tag_pattern()[None], size=(s, s), mode="nearest")[0].to(pix.device)
        placed = []
        while len(placed) < copies:
            top, left = even(rng.integers(0, H - s + 1)), even(rng.integers(0, W - s + 1))
            # keep copies apart (gap >= s/2) so that one occlusion window cannot cover two
            if any(abs(top - t) < 1.5 * s and abs(left - l) < 1.5 * s for t, l in placed):
                continue
            placed.append((top, left))
        for top, left in placed:
            out[:, top:top + s, left:left + s] = pat
            R[top:top + s, left:left + s] = True
            if parts is not None:
                Rk = torch.zeros(H, W, dtype=torch.bool)
                Rk[top:top + s, left:left + s] = True
                parts.append(Rk)
    elif signal == "stripe":
        w, gap = 4, 8
        x0 = even(rng.integers(0, W - (2 * w + gap) + 1))
        col = torch.tensor([1.0, 0.0, 1.0], device=pix.device).view(3, 1, 1)
        for x in (x0, x0 + w + gap):
            out[:, :, x:x + w] = col
            R[:, x:x + w] = True
    elif signal == "hfstripe":
        # same two bands, but a +-0.25 one-pixel checkerboard added to the image instead of a solid color:
        # the bands keep the local mean color, so SLIC (which smooths before clustering) does not trace them
        w, gap = 4, 8
        amp = 0.25 if amp is None else float(amp)
        x0 = even(rng.integers(0, W - (2 * w + gap) + 1))
        yy, xx = torch.meshgrid(torch.arange(H, device=pix.device), torch.arange(W, device=pix.device),
                                indexing="ij")
        chk = ((yy + xx) % 2 * 2 - 1).float()
        for x in (x0, x0 + w + gap):
            out[:, :, x:x + w] = (out[:, :, x:x + w] + amp * chk[None, :, x:x + w]).clamp(0, 1)
            R[:, x:x + w] = True
    else:
        raise ValueError(signal)
    return out, R


# ------------------------------------------------------------------ models
def build_resnet():
    m = torchvision.models.resnet50(pretrained=True)
    m.fc = nn.Linear(m.fc.in_features, len(CLASSES))
    return m


def build_model():
    if not is_vit():
        return build_resnet()
    import timm
    return timm.create_model(ARCH, pretrained=True, num_classes=len(CLASSES))


def pretrained_model():
    if not is_vit():
        return torchvision.models.resnet50(pretrained=True)
    import timm
    return timm.create_model(ARCH, pretrained=True)


def no_inplace_relu(model):
    for mod in model.modules():
        if isinstance(mod, nn.ReLU):
            mod.inplace = False
    return model


def load_env(path):
    me = ModelEnv.__new__(ModelEnv)
    me.arch = ARCH
    me.shape = (H, W)
    me.device = me.get_device()
    model = build_model()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    me.model = no_inplace_relu(model).eval().to(me.device)
    for p in me.model.parameters():
        p.requires_grad_(False)
    return me


@torch.no_grad()
def predict(model, pix, batch=64):
    out = []
    for s in range(0, len(pix), batch):
        out.append(F.softmax(model(normalize(pix[s:s + batch].cuda() if torch.cuda.is_available()
                                             else pix[s:s + batch])), 1).cpu())
    return torch.cat(out)


def train_stage(args):
    train, test = split_images(args.base_path)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr = eval_transform()
    test_pix = torch.stack([tr(Image.open(i.path).convert("RGB")) for i in test])
    test_y = torch.tensor([CLASSES.index(i.target) for i in test])
    logging.info(f"{len(train)} train / {len(test)} test images")

    # sanity: pretrained 1000-way head on the subset (checks the label indexing)
    pre = pretrained_model().eval().to(dev)
    pp = predict(pre, test_pix).argmax(1)
    logging.info(f"pretrained top-1 on test subset: "
                 f"{float((pp == torch.tensor([i.target for i in test])).float().mean()):.3f}")
    del pre

    torch.manual_seed(args.seed)
    model = build_model().to(dev)
    hname = "head." if is_vit() else "fc."
    head = [p for n, p in model.named_parameters() if n.startswith(hname)]
    body = [p for n, p in model.named_parameters() if not n.startswith(hname)]
    opt = torch.optim.SGD([{"params": body, "lr": args.lr * 0.1}, {"params": head, "lr": args.lr}],
                          momentum=0.9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    loader = torch.utils.data.DataLoader(TrainSet(train), batch_size=32, shuffle=True, num_workers=2,
                                         drop_last=True)
    rng = np.random.default_rng(args.seed)
    for ep in range(args.epochs):
        model.train()
        tot, hit, lsum = 0, 0, 0.0
        for pix, y in loader:
            if args.signal != "none":
                # signal on every SPUR image, and on a fraction of other images relabeled SPUR, so that
                # the signal alone predicts SPUR (otherwise the pretrained features make it unnecessary)
                for k in range(len(y)):
                    if int(y[k]) == SPUR or rng.random() < args.poison:
                        pix[k], _ = add_signal(pix[k], args.signal, rng, size=rng.integers(24, 41))
                        y[k] = SPUR
            pix, y = pix.to(dev), y.to(dev)
            logits = model(normalize(pix))
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += len(y); hit += int((logits.argmax(1) == y).sum()); lsum += float(loss) * len(y)
        sched.step()
        logging.info(f"epoch {ep}: loss {lsum / tot:.3f} train acc {hit / tot:.3f}")

    model.eval()
    probs = predict(model, test_pix)
    acc = float((probs.argmax(1) == test_y).float().mean())
    res = dict(signal=args.signal, epochs=args.epochs, lr=args.lr, poison=args.poison, clean_acc=acc)
    other = test_y != SPUR
    for sig in ["tag", "stripe", "hfstripe"]:
        rng = np.random.default_rng(7)
        spu = torch.stack([add_signal(p, sig, rng)[0] for p in test_pix])
        sp = predict(model, spu)
        base_ok = other & (probs.argmax(1) != SPUR)
        res[f"spurious_score_{sig}"] = float((sp.argmax(1)[base_ok] == SPUR).float().mean())
        res[f"mean_dp_{sig}"] = float((sp[other, SPUR] - probs[other, SPUR]).mean())
    logging.info(f"results: {res}")
    os.makedirs(os.path.join(args.out, "models"), exist_ok=True)
    torch.save(model.state_dict(), os.path.join(args.out, "models", f"{args.signal}.pt"))
    with open(os.path.join(args.out, "models", f"{args.signal}.json"), "w") as f:
        json.dump(res, f, indent=1)


# ------------------------------------------------------------------ explainers
def carve(masks, R, pvec):
    """Make R one feature: its mask value is an independent Bernoulli(p) draw per mask."""
    z = torch.rand(masks.shape[0], device=masks.device) < pvec
    masks[:, R] = z.unsqueeze(1).expand(-1, int(R.sum()))
    return masks


class SlocLS:
    """SLOC_ls as in ateabl.py: 500 masks at L=32 + 500 at L=56, p tuned per image, TV=100, ridge=0."""

    def __init__(self, solver, nfit=(500, 500), ntest=(100, 100), Ls=(32, 56)):
        from ateabl import Grid
        self.solver, self.nfit, self.ntest, self.Ls = solver, nfit, ntest, Ls
        self.grids = None
        self.Grid = Grid

    def tune(self, me, inp, cls):
        from lcpe import AutoCompExpCreator
        tuner = AutoCompExpCreator(nmasks=list(self.nfit), segsize=list(self.Ls))
        return [tuner.tune_pprob(L, me, inp, cls) for L in self.Ls]

    def masks(self, probs, counts, dev, R=None):
        from ateabl import gen_random_masks
        if self.grids is None:
            self.grids = [self.Grid(L, dev) for L in self.Ls]
        ms, ps = [], []
        for g, p, n in zip(self.grids, probs, counts):
            ms.append(gen_random_masks(g, p, n, dev)); ps.append(torch.full((n,), p, device=dev))
        m, pv = torch.cat(ms), torch.cat(ps)
        return carve(m, R.to(dev), pv) if R is not None else m

    def fit(self, resp, probs, dev, R=None):
        from ateabl import map_dot
        fm = self.masks(probs, self.nfit, dev, R)
        tm = self.masks(probs, self.ntest, dev, R)
        fdy, tdy = resp(fm), resp(tm)
        self.solver.reset(); self.solver.add(fm, fdy)
        a = self.solver.solve(100.0, 0.0).to(dev)
        lc = lambda m, dy: float(0.5 * ((dy - map_dot(a, m)) ** 2 / m.flatten(1).sum(1).float()).mean())
        return a.cpu(), dict(train_Lc=lc(fm, fdy), test_Lc=lc(tm, tdy))

    def oracle_ate(self, resp, probs, dev, R, n=500):
        m = self.masks(probs, [n // 2, n - n // 2], dev)
        Rd = R.to(dev)
        m1, m0 = m.clone(), m.clone()
        m1[:, Rd] = True; m0[:, Rd] = False
        d = resp(m1) - resp(m0)
        return float(d.mean()), float(d.std() / np.sqrt(n))


def kshap(resp, inp, segments, n_samples=2000, seed=0):
    """KernelSHAP over the given segments, zero baseline (the same intervention as SLOC). Returned as a
    density: each segment's Shapley value spread uniformly over its pixels."""
    from skimage.segmentation import relabel_sequential
    segs = relabel_sequential(segments)[0]
    M = int(segs.max()) + 1
    segs_t = torch.as_tensor(segs, device=inp.device).long()
    rng = np.random.default_rng(seed)
    ks = np.arange(1, M)
    w = (M - 1) / (ks * (M - ks)); w /= w.sum()
    Z = np.zeros((n_samples, M), dtype=bool)
    for r, k in enumerate(rng.choice(ks, size=n_samples, p=w)):
        Z[r, rng.choice(M, size=k, replace=False)] = True
    Zt = torch.as_tensor(Z, device=inp.device)
    y = resp(Zt[:, segs_t.flatten()].view(-1, H, W)).cpu().numpy().astype(np.float64)
    f_full = resp(torch.ones(1, H, W, dtype=torch.bool, device=inp.device)).item()
    # constraints: v(empty)=0, v(full)=f_full, enforced with large weights
    X = np.vstack([Z.astype(np.float64), np.ones((1, M)), np.zeros((1, M))])
    yy = np.concatenate([y, [f_full, 0.0]])
    sw = np.sqrt(np.concatenate([np.ones(n_samples), [1e4, 1e4]]))
    phi = np.linalg.lstsq(X * sw[:, None], yy * sw, rcond=None)[0]
    sizes = np.bincount(segs.flatten(), minlength=M)
    return torch.as_tensor((phi / sizes)[segs], dtype=torch.float32)


def slic_segments(inp, n_segments=40):
    from skimage.segmentation import slic
    img = inp[0].detach().cpu().permute(1, 2, 0).numpy()
    return slic(img, n_segments=n_segments, compactness=30, sigma=3, start_label=0)


@torch.no_grad()
def occlusion(resp, win=32, stride=8, dev="cuda"):
    """Sliding-window occlusion (zero baseline) as a density: each window's drop divided by its area,
    averaged over the windows covering a pixel."""
    f_full = resp(torch.ones(1, H, W, dtype=torch.bool, device=dev)).item()
    pos = list(range(0, H - win + 1, stride))
    boxes = [(t, l) for t in pos for l in pos]
    masks = torch.ones(len(boxes), H, W, dtype=torch.bool, device=dev)
    for k, (t, l) in enumerate(boxes):
        masks[k, t:t + win, l:l + win] = False
    d = f_full - resp(masks).cpu()
    acc, cnt = torch.zeros(H, W), torch.zeros(H, W)
    for k, (t, l) in enumerate(boxes):
        acc[t:t + win, l:l + win] += d[k] / (win * win)
        cnt[t:t + win, l:l + win] += 1
    return acc / cnt.clamp(min=1)


def gradient_maps(me, inp, cls):
    from captum.attr import Saliency, NoiseTunnel, IntegratedGradients, GuidedBackprop, LayerGradCam
    model = me.narrow_model(cls)                 # logit of cls
    x = inp.clone().requires_grad_(True)
    out = {}
    out["Grad"] = Saliency(model).attribute(x, target=0, abs=True).sum(1)[0]
    rngx = float(inp.max() - inp.min())
    out["SmoothGrad"] = NoiseTunnel(Saliency(model)).attribute(
        x, target=0, nt_type="smoothgrad", nt_samples=25, stdevs=0.15 * rngx, abs=True).sum(1)[0]
    out["IG"] = IntegratedGradients(model).attribute(x, target=0, baselines=torch.zeros_like(x), n_steps=64,
                                                     internal_batch_size=32).sum(1)[0]
    # IG on the class probability (same zero baseline): sums to f(x) - f(0) in probability units, so its
    # region sum is directly comparable to the perturbation maps and to G1
    prob_model = lambda z: F.softmax(me.model(z), 1)[:, cls:cls + 1]
    out["IG_prob"] = IntegratedGradients(prob_model).attribute(x, target=0, baselines=torch.zeros_like(x),
                                                               n_steps=64, internal_batch_size=32).sum(1)[0]
    if not is_vit():   # CNN-only methods
        out["GBP"] = GuidedBackprop(model).attribute(x, target=0).abs().sum(1)[0]
        gc = LayerGradCam(model, me.model.layer4[-1]).attribute(x, target=0, relu_attributions=True)
        out["GradCAM"] = F.interpolate(gc, size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    return {k: v.detach().float().cpu() for k, v in out.items()}


def dix_map(me, inp, cls):
    """DIX (src/dix_cnn.py) on our fine-tuned ResNet-50: dix_cnn builds its own GradModel from the
    pretrained ImageNet weights, so we substitute a GradModel whose layers are those of me.model (same
    layer split as the standard resnet50 path). Output is min-max normalized: scale-free statistics only.
    ViT: the paper's ViT DIX (adaptors_vit), on the fine-tuned weights."""
    if is_vit():
        return vit_dimpl_maps(me, inp, cls, ["dix"])["DIX"]
    import dix_cnn
    from salieny_models import GradModel, create_sequential_model_without_top

    class CustomGradModel(GradModel):
        def __init__(self, model_name="resnet50", feature_layer=8):
            nn.Module.__init__(self)
            seq = create_sequential_model_without_top(me.model)
            self.model_str = "None"
            self.features = seq[:feature_layer]
            self.post_features = seq[feature_layer:8]
            self.avgpool = seq[8:]
            self.classifier = me.model.fc
            self.gradients = None

    orig = dix_cnn.GradModel
    dix_cnn.GradModel = CustomGradModel
    try:
        hm = dix_cnn.gen_dix(me, inp, cls)
    finally:
        dix_cnn.GradModel = orig
    return torch.as_tensor(np.asarray(hm)).float()


VIT_DIMPL_NAMES = {"dix": "DIX", "gae": "GAE", "t-attr": "T-Attr"}


def vit_dimpl_maps(me, inp, cls, methods):
    """The paper's ViT baselines DIX, GAE and T-Attr (adaptors_vit.DimplVitSaliencyCreator) on the fine-tuned
    ViT-S: its own ViT implementations (vit_model.ViTmodel / ViT_LRP, timm parameter names) get our weights.
    T-Attr builds a pretrained ViT_LRP inside; it is swapped for one with our weights while it runs."""
    from baselines.dix import setup  # noqa: F401  (puts vit_model on the path)
    from vit_model import ViTmodel, ViT_LRP
    from adaptors_vit import DimplVitSaliencyCreator
    assert ARCH == "vit_small_patch16_224", ARCH
    sd = me.model.state_dict()
    m = ViTmodel.vit_small_patch16_224(num_classes=len(CLASSES))
    m.load_state_dict(sd)
    m = m.eval().to(me.device)
    lrp = ViT_LRP.vit_small_patch16_224(num_classes=len(CLASSES))
    lrp.load_state_dict(sd)
    lrp = lrp.eval().to(me.device)
    orig = ViT_LRP.vit_small_patch16_224
    ViT_LRP.vit_small_patch16_224 = lambda pretrained=False, **kw: lrp
    try:
        res = DimplVitSaliencyCreator(methods, alt_model=m)(me, inp, cls)
    finally:
        ViT_LRP.vit_small_patch16_224 = orig
    return {VIT_DIMPL_NAMES[k[len("Dimpl_"):]]: torch.as_tensor(v).float().cpu().squeeze() for k, v in res.items()}


def region_stats(a, R):
    a = a.float()
    pos = a.clamp(min=0)
    return dict(sum_R=float(a[R].sum()), sum_all=float(a.sum()), pos_R=float(pos[R].sum()),
                pos_all=float(pos.sum()), abs_R=float(a[R].abs().sum()), abs_all=float(a.abs().sum()))


def explain_stage(args):
    from ateabl import Responder, LSSolver
    from RISE import RiseSaliencyCreator
    _, test = split_images(args.base_path)
    test = [i for i in test if CLASSES.index(i.target) != SPUR]
    if args.limit:
        test = test[:args.limit]
    envs = {"spurious": load_env(os.path.join(args.out, "models", f"{args.signal}.pt")),
            "normal": load_env(os.path.join(args.out, "models", "none.pt"))}
    dev = envs["normal"].device
    solver = LSSolver(dev)
    sloc = SlocLS(solver) if not args.quick else SlocLS(solver, nfit=(100, 100), ntest=(30, 30))
    rise = RiseSaliencyCreator(nmasks=400 if args.quick else 4000)
    n_ks = 300 if args.quick else 2000
    n_ate = 100 if args.quick else 500
    tr = eval_transform()

    tag = args.signal + (str(args.copies) if args.copies > 1 else "") + ("_neg" if args.target == "true" else "")
    if args.amp_range:
        tag += "_amp"
    out_dir = os.path.join(args.out, tag, "images")
    os.makedirs(out_dir, exist_ok=True)
    coord = Coord(test, os.path.join("progress", "spurious", f"spurious_{tag}_{args.marker}{arch_suffix()}"))
    for info in coord:
        name = info.name
        seed = int(name.split("_")[-1]) if name.split("_")[-1].isdigit() else abs(hash(name)) % (2 ** 31)
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        t0 = time.time()
        pix = tr(Image.open(info.path).convert("RGB"))
        parts = []
        # graded signal strength (hfstripe): amplitude drawn per image from its own stream, so the stripe
        # position is the same as in the fixed-amplitude runs
        amp = float(np.random.default_rng(seed + 1).uniform(*args.amp_range)) if args.amp_range else None
        spu, R = add_signal(pix, args.signal, np.random.default_rng(seed), copies=args.copies, parts=parts, amp=amp)
        # target "true": explain the image's own class, for which the signal is a distractor (negative evidence)
        cls = SPUR if args.target == "spur" else CLASSES.index(info.target)
        res = dict(image=name, label=CLASSES.index(info.target), signal=args.signal, target=cls,
                   area_R=float(R.float().mean()), amp=amp, models={})
        for mname, me in envs.items():
            inp = normalize(spu[None].to(dev))
            with torch.no_grad():
                p_spu = F.softmax(me.model(inp), 1)[0].cpu()
                p_cln = F.softmax(me.model(normalize(pix[None].to(dev))), 1)[0].cpu()
                # effect of removing one copy only (the others stay): ~0 when the signal is redundant
                p_minus = [float(F.softmax(me.model(normalize(torch.where(Rk, pix, spu)[None].to(dev))), 1)[0, cls])
                           for Rk in parts] if len(parts) > 1 else []
            resp = Responder(me, inp, cls, 128)
            r = dict(p_spu=float(p_spu[cls]), p_clean=float(p_cln[cls]), pred_spu=int(p_spu.argmax()),
                     pred_clean=int(p_cln.argmax()), G1=float(p_spu[cls] - p_cln[cls]),
                     pSPUR_spu=float(p_spu[SPUR]), pSPUR_clean=float(p_cln[SPUR]),
                     f_b=resp.f_b, timing={}, stats={}, extra={},
                     G1_parts=[float(p_spu[cls]) - q for q in p_minus], stats_parts={})
            maps = {}

            t1 = time.time()
            probs = sloc.tune(me, inp, cls)
            r["sloc_p"] = probs
            maps["SLOC_ls"], r["extra"]["SLOC_ls"] = sloc.fit(resp, probs, dev)
            maps["SLOC_ls_oracle"], r["extra"]["SLOC_ls_oracle"] = sloc.fit(resp, probs, dev, R=R)
            r["G2"], r["G2_se"] = sloc.oracle_ate(resp, probs, dev, R, n=n_ate)
            r["timing"]["SLOC"] = time.time() - t1

            t1 = time.time()
            segs = slic_segments(inp)
            maps["KSHAP"] = kshap(resp, inp, segs, n_ks, seed)
            segs_o = segs.copy(); segs_o[R.numpy()] = segs.max() + 1
            maps["KSHAP_oracle"] = kshap(resp, inp, segs_o, n_ks, seed)
            if args.kshap_budget:
                # KernelSHAP at SLOC_ls's forward-pass budget (equal-compute comparison)
                maps["KSHAP_eq"] = kshap(resp, inp, segs, args.kshap_budget, seed)
            r["timing"]["KSHAP"] = time.time() - t1

            t1 = time.time()
            maps["Occlusion"] = occlusion(resp, dev=dev)
            try:
                rs = rise(me, inp, cls)
                rs = list(rs.values())[0] if isinstance(rs, dict) else rs
                maps["RISE"] = torch.as_tensor(rs).detach().float().cpu().squeeze()
            except Exception:
                logging.exception("RISE failed")
            try:
                maps.update(gradient_maps(me, inp, cls))
            except Exception:
                logging.exception("gradient maps failed")
            try:
                maps["DIX"] = dix_map(me, inp, cls)
            except Exception:
                logging.exception("DIX failed")
            try:
                maps.update(seg_sloc_maps(me, inp, cls, probs[0]))
            except Exception:
                logging.exception("SegSLOC failed")
            r["timing"]["other"] = time.time() - t1

            for k, v in maps.items():
                if v.shape != (H, W):
                    v = F.interpolate(v.view(1, 1, *v.shape[-2:]), size=(H, W), mode="bilinear")[0, 0]
                    maps[k] = v
                r["stats"][k] = region_stats(v, R)
                if len(parts) > 1:
                    r["stats_parts"][k] = [region_stats(v, Rk) for Rk in parts]
            r["maps"] = {k: F.avg_pool2d(v[None, None], 2)[0, 0].half() for k, v in maps.items()}
            r["forward_passes"] = resp.count
            res["models"][mname] = r
            logging.info(f"{name} [{mname}] G1={r['G1']:.3f} G2={r['G2']:.3f} "
                         f"SLOC_R={r['stats']['SLOC_ls']['sum_R']:.3f} "
                         f"SLOCo_R={r['stats']['SLOC_ls_oracle']['sum_R']:.3f} "
                         f"KSHAP_R={r['stats']['KSHAP']['sum_R']:.3f}")
        res["R"] = R
        res["R_parts"] = parts
        res["duration"] = time.time() - t0
        torch.save(res, os.path.join(out_dir, f"{name}.pt"))
        logging.info(f"done {name} in {res['duration']:.0f}s")
        if dev.type == "cuda":
            torch.cuda.empty_cache()


@torch.no_grad()
def dose_stage(args):
    """Response of the trained model to the signal strength (hfstripe amplitude): for each amplitude, mean
    probability of the true class and of SPUR over the non-SPUR test images, and the share predicted SPUR."""
    _, test = split_images(args.base_path)
    test = [i for i in test if CLASSES.index(i.target) != SPUR]
    me = load_env(os.path.join(args.out, "models", f"{args.signal}.pt"))
    tr = eval_transform()
    pix = torch.stack([tr(Image.open(i.path).convert("RGB")) for i in test])
    y = torch.tensor([CLASSES.index(i.target) for i in test])
    res = []
    for amp in [0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3]:
        spu = torch.stack([add_signal(p, args.signal, np.random.default_rng(int(i.name.split("_")[-1])), amp=amp)[0]
                           for p, i in zip(pix, test)]) if amp > 0 else pix
        pr = predict(me.model, spu)
        d = dict(amp=amp, p_true=float(pr[torch.arange(len(y)), y].mean()), p_spur=float(pr[:, SPUR].mean()),
                 pred_spur=float((pr.argmax(1) == SPUR).float().mean()))
        res.append(d)
        logging.info(f"dose {d}")
    with open(os.path.join(args.out, "models", f"{args.signal}_dose.json"), "w") as f:
        json.dump(res, f, indent=1)


def seg_sloc_maps(me, inp, cls, tuned_p):
    """The existing segmentation SLOC_ls variant (lcpe.RngSegSlocExpCreator: 40 SLIC segmentations with
    20..59 segments, 25 masks each, closed-form LS with tv=100, mgn=50), with its fixed p (0.6 for ResNet-50)
    and with the p tuned for SLOC_ls on this image (L=32)."""
    from lcpe import RngSegSlocExpCreator, SegSlocExpCreator
    kw = dict(epochs=None, c_tv=100, c_magnitude=50, c_mask_completeness=1.0)
    out = {}
    for name, algo in [("SegSLOC", RngSegSlocExpCreator(desc="RngSegSloc", **kw)),
                       ("SegSLOC_tp", SegSlocExpCreator(desc="RngSegSlocTP",
                                                        seg_list=[(x, 25, float(tuned_p)) for x in range(20, 60)], **kw))]:
        r = algo(me, inp, cls)
        v = list(r.values())[0] if isinstance(r, dict) else r
        # lcpe's OLS fits responses scaled by 3 (NUMEL/(H*W)) on half-resolution masks and upsamples, so its
        # map is 12x a density in probability units (the same factor ateabl.LSSolver divides by)
        out[name] = torch.as_tensor(v).detach().float().cpu().squeeze() / 12.0
    return out


BASELINES_CNN = ["FG", "AC", "LC", "GIG", "MP", "EP"]
BASELINES_VIT = ["GIG", "MP", "EP", "GAE", "T-Attr"]   # the paper's ViT baselines (DIX is in explain; no LTX)


def baselines():
    return BASELINES_VIT if is_vit() else BASELINES_CNN


def baseline_maps(me, inp, cls):
    """The paper's other CNN baselines (all but LTX), with the paper's creators and settings:
    FullGrad, Ablation-CAM, Layer-CAM (pytorch_grad_cam), Guided IG, Meaningful Perturbation, Extremal
    Perturbations. All are non-negative (scale-free statistics only)."""
    from adaptors import CamSaliencyCreator, CMethod
    from adaptors_gig import IGSaliencyCreator
    from mpert import IEMPertSaliencyCreator
    from extpert import ExtPertSaliencyCreator
    creators = [] if is_vit() else [
                ("CAM", lambda: CamSaliencyCreator([CMethod.FullGrad, CMethod.AblationCAM, CMethod.LayerCAM]),
                 {"pgc_FullGrad": "FG", "pgc_AblationCAM": "AC", "pgc_LayerCAM": "LC"})]
    creators += [("GIG", lambda: IGSaliencyCreator(methods=["GIG"]), None),
                ("MP", lambda: IEMPertSaliencyCreator(), None),
                ("EP", lambda: ExtPertSaliencyCreator(), None)]
    out = {}
    for name, make, keys in creators:
        t = time.time()
        try:
            res = make()(me, inp, cls)
        except Exception:
            logging.exception(f"{name} failed")
            continue
        for k, v in res.items():
            v = torch.as_tensor(v).detach().float().cpu().squeeze()
            if v.dim() == 3:
                v = v.sum(0)
            out[keys[k] if keys else name] = v
        logging.info(f"{name}: {time.time() - t:.0f}s")
    if is_vit():
        t = time.time()
        try:
            out.update(vit_dimpl_maps(me, inp, cls, ["gae", "t-attr"]))
        except Exception:
            logging.exception("GAE/T-Attr failed")
        logging.info(f"GAE/T-Attr: {time.time() - t:.0f}s")
    return out


def augment_stage(args):
    """Add maps to existing explain results (same images, same signal placement from the same seeds).
    Default: SegSLOC (+ DIX if missing). --augment baselines: the paper's other CNN baselines, spurious
    model only."""
    from ateabl import Responder
    tag = args.signal + (str(args.copies) if args.copies > 1 else "") + ("_neg" if args.target == "true" else "")
    if args.amp_range:
        tag += "_amp"
    out_dir = os.path.join(args.out, tag, "images")
    _, test = split_images(args.base_path)
    test = [i for i in test if CLASSES.index(i.target) != SPUR]
    have = set(f[:-3] for f in os.listdir(out_dir))
    test = [i for i in test if i.name in have]
    if args.limit:
        test = test[:args.limit]
    envs = {"spurious": load_env(os.path.join(args.out, "models", f"{args.signal}.pt")),
            "normal": load_env(os.path.join(args.out, "models", "none.pt"))}
    dev = envs["normal"].device
    tr = eval_transform()
    coord = Coord(test, os.path.join("progress", "spurious", f"augment_{tag}_{args.marker}{arch_suffix()}"))
    for info in coord:
        name = info.name
        path = os.path.join(out_dir, f"{name}.pt")
        res = torch.load(path, map_location="cpu", weights_only=False)
        seed = int(name.split("_")[-1]) if name.split("_")[-1].isdigit() else abs(hash(name)) % (2 ** 31)
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        pix = tr(Image.open(info.path).convert("RGB"))
        parts = []
        amp = float(np.random.default_rng(seed + 1).uniform(*args.amp_range)) if args.amp_range else None
        spu, R = add_signal(pix, args.signal, np.random.default_rng(seed), copies=args.copies, parts=parts, amp=amp)
        assert torch.equal(R, res["R"]), f"signal placement differs for {name}"
        if amp is not None:
            assert abs(amp - res["amp"]) < 1e-9, f"amplitude differs for {name}"
        cls = res.get("target", SPUR)
        for mname, me in envs.items():
            if args.augment == "baselines" and mname != "spurious":
                continue
            r = res["models"][mname]
            inp = normalize(spu[None].to(dev))
            maps = {}
            if args.augment == "baselines":
                maps.update(baseline_maps(me, inp, cls))
                # a method that failed (e.g. out of GPU memory on a GPU share) must not leave the image
                # marked done without its map: stop, and the image is released for another job
                missing = [b for b in baselines() if b not in maps]
                if missing:
                    raise RuntimeError(f"{name}: baselines failed: {missing}")
            else:
                try:
                    maps.update(seg_sloc_maps(me, inp, cls, r["sloc_p"][0]))
                except Exception:
                    logging.exception("SegSLOC failed")
                if "DIX" not in r["maps"]:
                    try:
                        maps["DIX"] = dix_map(me, inp, cls)
                    except Exception:
                        logging.exception("DIX failed")
            for k, v in maps.items():
                if v.shape != (H, W):
                    v = F.interpolate(v.view(1, 1, *v.shape[-2:]), size=(H, W), mode="bilinear")[0, 0]
                r["stats"][k] = region_stats(v, R)
                if len(parts) > 1:
                    r.setdefault("stats_parts", {})[k] = [region_stats(v, Rk) for Rk in parts]
                r["maps"][k] = F.avg_pool2d(v[None, None], 2)[0, 0].half()
            if "SegSLOC" in maps:
                logging.info(f"{name} [{mname}] G1={r['G1']:.3f} SLOC_R={r['stats']['SLOC_ls']['sum_R']:.3f} "
                             f"SegSLOC_R={r['stats']['SegSLOC']['sum_R']:.3f} SegSLOC_tp_R={r['stats']['SegSLOC_tp']['sum_R']:.3f} "
                             f"tot SLOC={r['stats']['SLOC_ls']['sum_all']:.3f} SegSLOC={r['stats']['SegSLOC']['sum_all']:.3f}")
        torch.save(res, path + ".tmp")
        os.replace(path + ".tmp", path)
        if dev.type == "cuda":
            torch.cuda.empty_cache()


def arch_suffix():
    return "" if ARCH == "resnet50" else f"_{ARCH}"


def main():
    global ARCH, MEAN, STD
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["resnet50", "vit_small_patch16_224"], default="resnet50",
                    help="model; use a separate --out per arch (models/ and results are not arch-tagged)")
    ap.add_argument("--stage", choices=["train", "explain", "augment", "dose"], required=True)
    ap.add_argument("--signal", choices=["none", "tag", "stripe", "hfstripe"], required=True)
    ap.add_argument("--out", default="spurious_results")
    ap.add_argument("--marker", default="A")
    ap.add_argument("--base-path", default=None)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--poison", type=float, default=0.1, help="fraction of non-SPUR training images given the signal and relabeled SPUR")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--target", choices=["spur", "true"], default="spur",
                    help="class to explain: spur (signal = positive evidence) or the image's true class (signal = distractor)")
    ap.add_argument("--copies", type=int, default=1, help="tag only: number of non-overlapping copies (redundant signal)")
    ap.add_argument("--amp-range", type=float, nargs=2, default=None,
                    help="hfstripe: draw the amplitude per image uniformly in [lo, hi] (graded signal strength)")
    ap.add_argument("--kshap-budget", type=int, default=0,
                    help="also run KernelSHAP (SLIC) with this many samples, e.g. SLOC_ls's forward-pass count")
    ap.add_argument("--augment", choices=["segsloc", "baselines"], default="segsloc",
                    help="augment stage: which maps to add (baselines = FG, AC, LC, GIG, MP, EP)")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    ARCH = args.arch
    if is_vit():
        MEAN, STD = [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]
    logging.basicConfig(format="[%(asctime)-15s %(filename)s:%(lineno)d] %(message)s", level=logging.INFO)
    if args.stage == "train":
        train_stage(args)
    elif args.stage == "augment":
        augment_stage(args)
    elif args.stage == "dose":
        dose_stage(args)
    else:
        assert args.signal != "none"
        explain_stage(args)


if __name__ == "__main__":
    main()
