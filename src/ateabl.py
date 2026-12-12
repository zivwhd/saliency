#!/bin/python
"""
ATE approximation / bound experiments for the JMLR revision.

For each image this script generates (once) the forward passes needed for:
  family "ls"   : SLOC_ls (closed form) at L=42, p=0.5
                  - mask-count ablation  |M| in MASK_COUNTS          (TV=100, ridge=0)
                  - regularization ablation TV x ridge at |M|=1000
  family "sloc" : main SLOC configuration (gradient, L1+TV, L=32+56, tuned p),
                  plus SLOC_ls fitted on the same masks.

Per family it generates
  - a fit pool  (random grid offsets, nested subsets for the mask ablation),
  - a test pool (random offsets, held out) -> population L_c(a;D),
  - K evaluation partitions (fixed offsets, independent Bernoulli(p) per cell)
    -> reference ATE per cell and the partition-level bound terms.

All attribution maps are stored as full-resolution maps `a` in response units
(probability difference), so that  a . m  approximates  f(x^m) - f(b)  and the
SLOC ATE estimate of a cell F is  sum_{i in F} a[i].

Raw quantities (evaluation Z/Y, per-cell estimates, test-pool gaps) are saved per
image, so all statistics can be recomputed offline (notebooks/ateabl.ipynb).
"""

print("## ateabl.py")

import argparse, logging, os, random, time
import numpy as np
import torch
import torch.nn.functional as F

from dataset import ImagenetSource, Coord
from benchmark import ModelEnv
from cpe import SqMaskGen
from lcpe import CompExpCreator, AutoCompExpCreator, MaskedRespData, get_tv_XTX

H = W = 224
NUMEL = 3 * H * W

# main SLOC ("Auto" group of get_autoncomp_sal_creator in dispatch.py)
SLOC_KWARGS = dict(c_opt="Adam", lr=0.1, lr_step=45, lr_step_decay=0.9,
                   epochs=501, select_from=None, select_freq=3, select_del=1.0,
                   c_mask_completeness=1.0, c_magnitude=0.01, c_positive=0,
                   c_completeness=0, c_tv=0.1, c_model=0.0, c_norm=False, c_activation="")


def get_args():
    parser = argparse.ArgumentParser(description="ATE approximation experiments")
    parser.add_argument("--model", default="densenet201")
    parser.add_argument("--selection", default="rsample3")
    parser.add_argument("--base-path", default=None, help="imagenet base path (default: dataset.BASE_IMAGENET_PATH)")
    parser.add_argument("--image-dir", default="validation")
    parser.add_argument("--images", default=None, help="optional file with image names (one per line)")
    parser.add_argument("--families", default="ls,sloc")
    parser.add_argument("--out", default="ateabl_results")
    parser.add_argument("--marker", default="A")
    parser.add_argument("--limit", type=int, default=0, help="max images (0=all)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--solve-device", default=None, help="device for the dense solves (default: model device)")
    parser.add_argument("--quick", action="store_true", help="small sizes, for testing")
    return parser.parse_args()


def get_settings(quick):
    if not quick:
        return dict(
            ls=dict(L=42, p=0.5, nfit=4000, ntest=1000, K=4, neval=2000,
                    mask_counts=[125, 250, 500, 1000, 2000, 4000],
                    default_reg=(100.0, 0.0),            # (tv, ridge)
                    reg_count=1000,
                    reg_grid=[(tv, r) for tv in [0.0, 1.0, 10.0, 100.0, 1000.0]
                              for r in [0.0, 30.0, 300.0] if not (tv == 0 and r == 0)]),
            sloc=dict(Ls=[32, 56], nfit=[500, 500], ntest=[500, 500], K=4, neval=2000,
                      epochs=501, ls_regs=[(100.0, 0.0), (100.0, 30.0)]),
        )
    return dict(
        ls=dict(L=42, p=0.5, nfit=500, ntest=200, K=2, neval=300,
                mask_counts=[250, 500], default_reg=(100.0, 0.0), reg_count=500,
                reg_grid=[(0.0, 30.0), (1.0, 0.0), (100.0, 30.0)]),
        sloc=dict(Ls=[32, 56], nfit=[150, 150], ntest=[100, 100], K=1, neval=300,
                  epochs=51, ls_regs=[(100.0, 0.0)]),
    )


# ---------------------------------------------------------------------------
# masks

class Grid:
    """Random-offset grid partitions, identical to SqMaskGen (cpe.py)."""

    def __init__(self, L, device):
        self.L = L
        self.seg = SqMaskGen(L, (H, W)).segments.long().to(device)

    def random_offset(self):
        return (random.randrange(self.seg.shape[0] - H), random.randrange(self.seg.shape[1] - W))

    def partition(self, offset):
        h, w = offset
        crop = self.seg[h:h + H, w:w + W]
        _, labels = torch.unique(crop, return_inverse=True)
        sizes = torch.bincount(labels.flatten())
        return labels, sizes


def gen_random_masks(grid, p, n, device):
    """n non-empty masks, each with its own random grid offset."""
    masks = torch.zeros((n, H, W), dtype=torch.bool, device=device)
    idx = 0
    while idx < n:
        labels, sizes = grid.partition(grid.random_offset())
        z = torch.rand(sizes.numel(), device=device) < p
        if not z.any():
            continue
        masks[idx] = z[labels]
        idx += 1
    return masks


class Responder:
    def __init__(self, me, inp, catidx, batch_size):
        self.fmdl = me.narrow_model(catidx, with_softmax=True)
        self.inp = inp
        self.batch_size = batch_size
        with torch.no_grad():
            self.f_x = float(self.fmdl(inp).squeeze())
            self.f_b = float(self.fmdl(torch.zeros_like(inp)).squeeze())
        self.count = 0

    @torch.no_grad()
    def __call__(self, masks):
        out = []
        for s in range(0, masks.shape[0], self.batch_size):
            m = masks[s:s + self.batch_size].unsqueeze(1).float()
            out.append(self.fmdl(self.inp * m).flatten())  # zero baseline
        self.count += masks.shape[0]
        return torch.cat(out) - self.f_b


def eval_partition(grid, p, n, resp, device, batch=500):
    offset = grid.random_offset()
    labels, sizes = grid.partition(offset)
    Z = torch.rand((n, sizes.numel()), device=device) < p
    Y = []
    for s in range(0, n, batch):
        zb = Z[s:s + batch]
        Y.append(resp(zb[:, labels.flatten()].view(-1, H, W)))
    return dict(L=grid.L, p=p, offset=offset, labels=labels.short().cpu(),
                sizes=sizes.cpu(), Z=Z.cpu(), Y=torch.cat(Y).cpu())


# ---------------------------------------------------------------------------
# fitting

def map_dot(a, masks, chunk=500):
    af = a.flatten()
    return torch.cat([masks[s:s + chunk].flatten(1).float() @ af for s in range(0, masks.shape[0], chunk)])


class LSSolver:
    """Closed-form SLOC_ls, same objective as lcpe.optimize_ols (exact solve).

    Accumulates the weighted normal equations over masks in order, so nested subsets
    (first N masks) are solved without recomputation.
    """

    def __init__(self, solve_device):
        self.dev = solve_device
        self.dshape = (H // 2, W // 2)
        self.n = self.dshape[0] * self.dshape[1]
        self.tv = get_tv_XTX(self.dshape).to(self.dev, torch.float64)
        self.reset()

    def reset(self):
        self.Sxx = torch.zeros((self.n, self.n), dtype=torch.float64, device=self.dev)
        self.Sxy = torch.zeros(self.n, dtype=torch.float64, device=self.dev)
        self.N = 0

    def add(self, masks, dy, chunk=250):
        # Y as in optimize_ols: all_pred / (H*W) = dy * NUMEL / (H*W)
        for s in range(0, masks.shape[0], chunk):
            m = masks[s:s + chunk].unsqueeze(1).float()
            x = F.avg_pool2d(m, 2).flatten(1).to(self.dev, torch.float64)  # == bilinear 0.5 downsampling
            y = (dy[s:s + chunk] * (NUMEL / (H * W))).to(self.dev, torch.float64)
            w = 1.0 / x.sum(dim=1)
            self.Sxx += (x * w.unsqueeze(1)).T @ x
            self.Sxy += x.T @ (w * y)
            self.N += x.shape[0]

    def solve(self, tv, ridge):
        A = self.Sxx / (2 * self.N)
        A = A + self.tv * tv
        A.diagonal().add_(ridge / self.n)
        b = self.Sxy / (2 * self.N)
        L, info = torch.linalg.cholesky_ex(A)
        if int(info) == 0:
            a_low = torch.cholesky_solve(b.unsqueeze(1), L).squeeze(1)
        else:
            logging.warning(f"cholesky failed (tv={tv}, ridge={ridge}); using lstsq")
            a_low = torch.linalg.lstsq(A, b.unsqueeze(1)).solution.squeeze(1)
        del A, L
        a_low = a_low.view(self.dshape).float()
        # full-resolution map in response units: a . m == a_low . avgpool(m) / 3
        return a_low.repeat_interleave(2, 0).repeat_interleave(2, 1) / 12.0


def summarize_map(a, fit_masks, fit_dy, test_masks, test_dy, evals, stride=1):
    """stride=2 for SLOC_ls maps (constant on 2x2 blocks): stored as a[::2, ::2]."""
    dev = fit_masks.device
    a = a.to(dev)
    g_fit = fit_dy - map_dot(a, fit_masks)
    msz_fit = fit_masks.flatten(1).sum(dim=1).float()
    g_test = test_dy - map_dot(a, test_masks)
    tau = []
    for ev in evals:
        lab = ev["labels"].long().to(dev).flatten()
        tau.append(torch.bincount(lab, weights=a.flatten(), minlength=ev["sizes"].numel()).cpu())
    return dict(
        a=a[::stride, ::stride].float().cpu(),
        a_stride=stride,
        train_Lc=float(0.5 * (g_fit ** 2 / msz_fit).mean()),
        train_mse=float((g_fit ** 2).mean()),
        g_test=g_test.cpu(),
        tau=tau,
    )


# ---------------------------------------------------------------------------
# families

def run_ls(st, resp, device, solver):
    grid = Grid(st["L"], device)
    p = st["p"]
    t0 = time.time()
    fit_masks = gen_random_masks(grid, p, st["nfit"], device)
    fit_dy = resp(fit_masks)
    test_masks = gen_random_masks(grid, p, st["ntest"], device)
    test_dy = resp(test_masks)
    evals = [eval_partition(grid, p, st["neval"], resp, device) for _ in range(st["K"])]
    logging.info(f"ls: data generated in {time.time() - t0:.1f}s")

    configs = []
    solver.reset()
    prev = 0
    for N in sorted(set(st["mask_counts"] + [st["reg_count"]])):
        solver.add(fit_masks[prev:N], fit_dy[prev:N])
        prev = N
        regs = []
        if N in st["mask_counts"]:
            regs.append(st["default_reg"])
        if N == st["reg_count"]:
            regs += [r for r in st["reg_grid"] if r not in regs]
        for tv, ridge in regs:
            t1 = time.time()
            a = solver.solve(tv, ridge)
            res = summarize_map(a, fit_masks[:N], fit_dy[:N], test_masks, test_dy, evals, stride=2)
            res.update(method="SLOC_ls", nmasks=N, tv=tv, ridge=ridge)
            configs.append(res)
            logging.info(f"ls: N={N} tv={tv} ridge={ridge} train_Lc={res['train_Lc']:.3g} "
                         f"({time.time() - t1:.1f}s)")

    return dict(L=[st["L"]], p=[p], test_dy=test_dy.cpu(),
                test_msize=test_masks.flatten(1).sum(dim=1).cpu(),
                test_L=torch.full((st["ntest"],), st["L"]),
                evals=evals, configs=configs)


def run_sloc(st, me, inp, catidx, resp, device, solver):
    t0 = time.time()
    tuner = AutoCompExpCreator(nmasks=st["nfit"], segsize=st["Ls"])
    probs = [tuner.tune_pprob(L, me, inp, catidx) for L in st["Ls"]]
    logging.info(f"sloc: tuned probs {dict(zip(st['Ls'], probs))}")

    fit_masks, test_masks, test_L, evals = [], [], [], []
    for L, p, nf, nt in zip(st["Ls"], probs, st["nfit"], st["ntest"]):
        grid = Grid(L, device)
        fit_masks.append(gen_random_masks(grid, p, nf, device))
        test_masks.append(gen_random_masks(grid, p, nt, device))
        test_L.append(torch.full((nt,), L))
        evals += [eval_partition(grid, p, st["neval"], resp, device) for _ in range(st["K"])]
    fit_masks = torch.cat(fit_masks)
    test_masks = torch.cat(test_masks)
    fit_dy = resp(fit_masks)
    test_dy = resp(test_masks)
    logging.info(f"sloc: data generated in {time.time() - t0:.1f}s")

    configs = []
    # main SLOC (gradient)
    t1 = time.time()
    data = MaskedRespData(
        baseline_score=torch.tensor(resp.f_b, device=device),
        label_score=torch.tensor(resp.f_x, device=device),
        added_score=torch.tensor((resp.f_x - resp.f_b) * NUMEL, device=device),
        all_masks=fit_masks, all_pred=fit_dy * NUMEL,
        baseline=torch.zeros_like(inp))
    kwargs = dict(SLOC_KWARGS, epochs=st["epochs"])
    algo = CompExpCreator(nmasks=st["nfit"], segsize=st["Ls"], pprob=probs, **kwargs)
    sal = algo.explain(me, inp, catidx, data=data)
    a = sal.detach().float() / NUMEL
    res = summarize_map(a, fit_masks, fit_dy, test_masks, test_dy, evals)
    res.update(method="SLOC", nmasks=int(fit_masks.shape[0]), tv=SLOC_KWARGS["c_tv"], ridge=None,
               l1=SLOC_KWARGS["c_magnitude"])
    configs.append(res)
    logging.info(f"sloc: SLOC train_Lc={res['train_Lc']:.3g} ({time.time() - t1:.1f}s)")

    # SLOC_ls on the same masks
    solver.reset()
    solver.add(fit_masks, fit_dy)
    for tv, ridge in st["ls_regs"]:
        a = solver.solve(tv, ridge)
        res = summarize_map(a, fit_masks, fit_dy, test_masks, test_dy, evals, stride=2)
        res.update(method="SLOC_ls", nmasks=int(fit_masks.shape[0]), tv=tv, ridge=ridge)
        configs.append(res)

    return dict(L=st["Ls"], p=probs, test_dy=test_dy.cpu(),
                test_msize=test_masks.flatten(1).sum(dim=1).cpu(),
                test_L=torch.cat(test_L), evals=evals, configs=configs)


# ---------------------------------------------------------------------------

def main():
    logging.basicConfig(format='[%(asctime)-15s  %(filename)s:%(lineno)d - %(process)d] %(message)s',
                        level=logging.INFO)
    args = get_args()
    settings = get_settings(args.quick)
    families = args.families.split(",")

    src_kwargs = dict(selection_name=args.selection if not args.images else None,
                      image_dir_ptrn=args.image_dir)
    if args.base_path:
        src_kwargs["base_path"] = args.base_path
    isrc = ImagenetSource(**src_kwargs)
    images = isrc.get_all_images()
    if args.images:
        with open(args.images) as f:
            names = [x.strip() for x in f if x.strip()]
        images = {k: v for k, v in images.items() if k in names}
    all_images = sorted(images.values(), key=lambda x: x.name)
    if args.limit:
        all_images = all_images[:args.limit]
    logging.info(f"{len(all_images)} images")

    out_dir = os.path.join(args.out, args.model)
    os.makedirs(out_dir, exist_ok=True)
    coord = Coord(all_images, os.path.join("progress", args.model, f"ateabl_{args.model}_{args.marker}"))

    me = ModelEnv(args.model)
    device = me.device
    solver = LSSolver(torch.device(args.solve_device) if args.solve_device else device)

    for info in coord:
        name = info.name.split(".")[0]
        seed = int(name.split("_")[-1]) if name.split("_")[-1].isdigit() else abs(hash(name)) % (2 ** 31)
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

        t0 = time.time()
        img, inp = me.get_image_ext(info.path)
        with torch.no_grad():
            logits = me.model(inp)
        topidx = int(torch.argmax(logits))
        resp = Responder(me, inp, topidx, args.batch_size)
        logging.info(f"image {name} top={topidx} f_x={resp.f_x:.4f} f_b={resp.f_b:.4f}")

        result = dict(model=args.model, image=name, topidx=topidx, target=info.target,
                      f_x=resp.f_x, f_b=resp.f_b, quick=args.quick, settings=settings, families={})
        if "ls" in families:
            result["families"]["ls"] = run_ls(settings["ls"], resp, device, solver)
        if "sloc" in families:
            result["families"]["sloc"] = run_sloc(settings["sloc"], me, inp, topidx, resp, device, solver)
        result["forward_passes"] = resp.count
        result["duration"] = time.time() - t0

        torch.save(result, os.path.join(out_dir, f"{name}.pt"))
        logging.info(f"done {name}: {resp.count} forward passes, {result['duration']:.0f}s")
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
