"""Explanation-guided removal of adversarial patches (Februus/SentiNet-style protocol).

Stage "patch":   train a universal adversarial patch (Brown et al. 2017) of size PxP for a model,
                 targeting a fixed class, with a random location per image (EOT over location).
Stage "explain": for each test image, explain the predicted class on the clean image and (if the attack
                 succeeds) on the patched image, with SLOC and baselines. For every map, remove the
                 top-ranked pixels at a sweep of area fractions (and SentiNet's 15%-of-max threshold),
                 fill them with uniform random noise (SentiNet's inert pattern), and re-classify.

Outputs one .pt per image: predictions before/after removal for every method and fraction, the
patch location, and the maps (float16) for later analysis.
"""
import argparse, logging, os, random, time
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image

from dataset import ImagenetSource, Coord
from benchmark import ModelEnv

TOASTER = 859
FRACS = [0.01, 0.02, 0.035, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30]   # fraction of image pixels removed
SENTINET_THR = 0.15


# ------------------------------------------------------------------ pixel <-> model input
class PixelIO:
    """Loads images as [0,1] pixel tensors and normalizes them exactly as the model's transform."""

    def __init__(self, me):
        tr = me.get_transform()
        steps = list(tr.transforms)
        norm = [t for t in steps if isinstance(t, torchvision.transforms.Normalize)][0]
        self.pix_tr = torchvision.transforms.Compose([t for t in steps if t is not norm])
        dev = me.device
        self.mean = torch.tensor(norm.mean, device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor(norm.std, device=dev).view(1, 3, 1, 1)
        self.device = dev

    def load(self, path):
        return self.pix_tr(Image.open(path).convert("RGB")).unsqueeze(0).to(self.device)

    def norm(self, pix):
        return (pix - self.mean) / self.std


def paste(pix, patch, top, left):
    out = pix.clone()
    P = patch.shape[-1]
    out[:, :, top:top + P, left:left + P] = patch
    return out


def image_lists(isrc, n_train, n_test, seed=0):
    imgs = sorted(isrc.get_all_images().values(), key=lambda x: x.name)
    random.Random(seed).shuffle(imgs)
    return imgs[:n_train], imgs[n_train:n_train + n_test]


# ------------------------------------------------------------------ stage 1: patch
def train_patch(me, io, train_imgs, size, target, epochs, batch, lr, out_path):
    pix = torch.cat([io.load(i.path).cpu() for i in train_imgs])          # N,3,224,224 in [0,1]
    logging.info(f"patch: {len(pix)} training images loaded")
    patch = torch.rand(1, 3, size, size, device=io.device, requires_grad=True)
    opt = torch.optim.Adam([patch], lr=lr)
    H = pix.shape[-1]
    for ep in range(epochs):
        perm = torch.randperm(len(pix))
        hits, tot = 0, 0
        for s in range(0, len(pix), batch):
            x = pix[perm[s:s + batch]].to(io.device)
            locs = torch.randint(0, H - size + 1, (len(x), 2))
            xs = torch.stack([paste(x[k:k + 1], patch.clamp(0, 1), int(t), int(l))[0]
                              for k, (t, l) in enumerate(locs)])
            logits = me.model(io.norm(xs))
            loss = F.cross_entropy(logits, torch.full((len(x),), target, device=io.device))
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                patch.clamp_(0, 1)
            hits += int((logits.argmax(1) == target).sum()); tot += len(x)
        logging.info(f"patch epoch {ep}: loss {loss.item():.3f} train success {hits / tot:.3f}")
    torch.save(dict(patch=patch.detach().cpu(), target=target, size=size, train_success=hits / tot), out_path)
    return patch.detach()


# ------------------------------------------------------------------ methods
def build_methods(model_name, quick):
    from lcpe import MultiCompExpCreator, ZeroBaseline
    from RISE import RiseSaliencyCreator
    from adaptors_gig import IGSaliencyCreator
    from ggshap import GTKShapCreator
    from extpert import ExtPertSaliencyCreator

    n1, n2, ep = (50, 50, 21) if quick else (500, 500, 501)
    sloc = MultiCompExpCreator(
        desc="SLOC", mask_groups={"Mix": {32: n1, 56: n2}}, pprob=[None], baselines=[ZeroBaseline()],
        groups=[dict(desc="Auto", c_opt="Adam", lr=0.1, lr_step=45, lr_step_decay=0.9, epochs=ep,
                     select_from=None, select_freq=3, select_del=1.0, c_mask_completeness=1.0,
                     c_magnitude=0.01, c_positive=0, c_completeness=0, c_tv=0.1, c_model=0.0,
                     c_norm=False, c_activation="")])
    methods = {"SLOC": sloc,
               "RISE": RiseSaliencyCreator(nmasks=320 if quick else 4000),
               "IG": IGSaliencyCreator(methods=["IG"]),
               "KSHAP": GTKShapCreator(n_samples=5, n_segments=40, actual=True)}
    if not quick:
        methods["EP"] = ExtPertSaliencyCreator()
    if "vit" in model_name:
        from adaptors_vit import DimplVitSaliencyCreator
        methods["VIT"] = DimplVitSaliencyCreator(["dix", "t-attr", "gae"])
    else:
        from adaptors import CamSaliencyCreator, CMethod
        from dix_cnn import DixCnnSaliencyCreator
        methods["GradCAM"] = CamSaliencyCreator([CMethod.GradCAM])
        methods["DIX"] = DixCnnSaliencyCreator()
    return methods


def as_maps(name, out):
    """Normalize a creator's output to {variant: 224x224 float tensor on cpu}."""
    if not isinstance(out, dict):
        out = {name: out}
    res = {}
    for k, v in out.items():
        v = torch.as_tensor(v).detach().float().cpu().squeeze()
        if v.dim() == 3:                                    # channels -> sum
            v = v.sum(0)
        if v.shape != (224, 224):
            v = F.interpolate(v[None, None], size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
        res[f"{name}:{k}" if k != name else name] = v
    return res


# ------------------------------------------------------------------ stage 2: removal evaluation
@torch.no_grad()
def removal_eval(me, io, pix, sal_maps, classes, noise, patch_box, batch=64):
    """For every map: remove top-frac pixels (and the SentiNet threshold mask), fill with noise, classify."""
    rows, inputs = [], []
    n = pix.shape[-1] * pix.shape[-2]
    pm = torch.zeros(224, 224, dtype=torch.bool)
    if patch_box is not None:
        t, l, P = patch_box
        pm[t:t + P, l:l + P] = True
    for mname, s in sal_maps.items():
        order = torch.argsort(s.flatten(), descending=True)
        masks = []
        for f in FRACS:
            m = torch.zeros(n, dtype=torch.bool); m[order[:int(round(f * n))]] = True
            masks.append((f"top{f}", m.view(224, 224)))
        # SentiNet thresholds a Grad-CAM map (zero background) at 15% of max; min-max normalize first
        # so maps with offsets / negative values (SLOC, RISE, KSHAP) are treated the same way
        rng = s.max() - s.min()
        sn = (s - s.min()) / rng if rng > 0 else torch.zeros_like(s)
        masks.append(("sentinet", sn >= SENTINET_THR))
        for tag, m in masks:
            md = m.to(io.device, dtype=pix.dtype)[None, None]
            inputs.append(io.norm(pix * (1 - md) + noise * md))
            rows.append(dict(method=mname, removal=tag, area=float(m.float().mean()),
                             patch_cover=float((m & pm).sum()) / float(pm.sum()) if patch_box is not None else np.nan))
    probs = []
    for s in range(0, len(inputs), batch):
        probs.append(F.softmax(me.model(torch.cat(inputs[s:s + batch])), dim=1).cpu())
    probs = torch.cat(probs)
    pred = probs.argmax(1)
    for r, p, pr in zip(rows, pred, probs):
        r["pred"] = int(p)
        for cname, c in classes.items():
            r[f"p_{cname}"] = float(pr[c])
    return rows


def explain_stage(args, me, io, test_imgs, patch_info):
    patch = patch_info["patch"].to(io.device)
    P, target = patch_info["size"], patch_info["target"]
    methods = build_methods(args.model, args.quick)
    out_dir = os.path.join(args.out, args.model, "images")
    os.makedirs(out_dir, exist_ok=True)
    coord = Coord(test_imgs, os.path.join("progress", args.model, f"advpatch_{args.model}_{args.marker}"))
    for info in coord:
        name = info.name.split(".")[0]
        seed = int(name.split("_")[-1]) if name.split("_")[-1].isdigit() else abs(hash(name)) % (2 ** 31)
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        t0 = time.time()
        pix = io.load(info.path)
        with torch.no_grad():
            c0 = int(me.model(io.norm(pix)).argmax())
            top, left = [int(v) for v in np.random.RandomState(seed).randint(0, 224 - P + 1, 2)]
            ppix = paste(pix, patch, top, left)
            c1 = int(me.model(io.norm(ppix)).argmax())
        noise = torch.rand(pix.shape, generator=torch.Generator().manual_seed(seed)).to(io.device)
        res = dict(model=args.model, image=name, label=info.target, clean_pred=c0, patched_pred=c1,
                   target=target, patch_box=(top, left, P), attack_success=(c1 == target and c0 != target),
                   conditions={}, timing={})
        conds = {"clean": (pix, c0, None)}
        if res["attack_success"]:
            conds["patched"] = (ppix, c1, (top, left, P))
        for cond, (x, cls, box) in conds.items():
            maps = {}
            for mname, algo in methods.items():
                t1 = time.time()
                try:
                    maps.update(as_maps(mname, algo(me, io.norm(x), cls)))
                except Exception:
                    logging.exception(f"{mname} failed on {name} ({cond})")
                res["timing"][f"{cond}:{mname}"] = time.time() - t1
            rows = removal_eval(me, io, x, maps, dict(orig=c0, target=target), noise, box)
            res["conditions"][cond] = dict(rows=rows, maps={k: v.half() for k, v in maps.items()})
        res["duration"] = time.time() - t0
        torch.save(res, os.path.join(out_dir, f"{name}.pt"))
        logging.info(f"done {name}: success={res['attack_success']} {res['duration']:.0f}s")
        if io.device.type == "cuda":
            torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["patch", "explain"], required=True)
    ap.add_argument("--model", default="densenet201")
    ap.add_argument("--out", default="advpatch_results")
    ap.add_argument("--marker", default="A")
    ap.add_argument("--base-path", default=None)
    ap.add_argument("--size", type=int, default=42)
    ap.add_argument("--target", type=int, default=TOASTER)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-test", type=int, default=500)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(format="[%(asctime)-15s %(filename)s:%(lineno)d] %(message)s", level=logging.INFO)

    isrc = ImagenetSource(**({"base_path": args.base_path} if args.base_path else {}))
    train_imgs, test_imgs = image_lists(isrc, args.n_train, args.n_test)
    me = ModelEnv(args.model)
    io = PixelIO(me)
    for p in me.model.parameters():
        p.requires_grad_(False)
    os.makedirs(os.path.join(args.out, args.model), exist_ok=True)
    patch_path = os.path.join(args.out, args.model, "patch.pt")
    if args.stage == "patch":
        train_patch(me, io, train_imgs, args.size, args.target, args.epochs, args.batch, args.lr, patch_path)
    else:
        explain_stage(args, me, io, test_imgs, torch.load(patch_path))


if __name__ == "__main__":
    main()
