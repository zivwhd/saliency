"""Check src/vmetrics.py against the implementation used for qscores/escores (Quantus 0.5.3 one call per
perturbation, saliency.metrics.pic). Run from a results root (e.g. ~/work/saliency.qnt), on a GPU node:

    python src/vmetrics_check.py --model densenet201 --n 10

For n images x a few variants with saved saliency maps it computes each metric both ways, with the same
numpy seed (FTC draws the same random subsets) and the same PIC random mask, and prints the per-image
differences and the time of each implementation. Reads only; writes nothing to results/.
"""
import argparse, glob, os, time, logging
import numpy as np
import torch
import quantus
from saliency.metrics import pic

from dataset import ImagenetSource
from benchmark import ModelEnv
from metrics import Metrics
import vmetrics as V

VARIANTS = ["AutoZrNone_500_56_501_msk1.0_tv0.1_mgn0.01_0_0", "RISE_4000_7_0.5_0_0", "pgc_GradCAM_0_0",
            "IG_100_0_0", "CapKernelShap50_1000_0_0"]


def quantus_ref(cls, me, inp, sal, topidx, softmax, **kw):
    return float(cls(**kw)(model=me.model, x_batch=inp.cpu().numpy(), y_batch=np.array([topidx]),
                           a_batch=sal - sal.min(), device=me.device, softmax=softmax)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="densenet201")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    me = ModelEnv(args.model)
    images = ImagenetSource(selection_name="rsample10K").get_all_images()
    pairs = []
    sdir = os.path.join("results", args.model, "saliency")
    present = sorted(d for d in os.listdir(sdir) if not d.startswith("_"))
    # map folders lack the score suffix ("_0") that VARIANTS carry; use the known ones if present, else all
    chosen = [d for d in present if any(v.startswith(d) for v in VARIANTS)] or present
    for v in chosen:
        files = sorted(glob.glob(os.path.join(sdir, v, "*")))
        pairs += [(v, f) for f in files[:args.n]]
    print(f"{len(pairs)} maps from {chosen}")
    if not pairs:
        return

    pb = quantus.perturb_func.baseline_replacement_by_indices
    specs = {
        "IROF": ((quantus.IROF, V.BIROF), False,
                 dict(segmentation_method="slic", perturb_baseline="mean", perturb_func=pb,
                      return_aggregate=False, disable_warnings=True)),
        "FTC": ((quantus.FaithfulnessCorrelation, V.BFaithfulnessCorrelation), True,
                dict(nr_runs=100, subset_size=224, perturb_baseline="black", perturb_func=pb,
                     similarity_func=quantus.similarity_func.correlation_pearson, abs=False,
                     return_aggregate=False, disable_warnings=True)),
        "FTE": ((quantus.FaithfulnessEstimate, V.BFaithfulnessEstimate), True,
                dict(perturb_func=pb, similarity_func=quantus.similarity_func.correlation_pearson,
                     features_in_step=224, perturb_baseline="black", disable_warnings=True)),
    }
    rows, t_old, t_new = [], {}, {}
    for v, f in pairs:
        name = os.path.basename(f)
        img, inp = me.get_image_ext(images[name].path)
        saliency = torch.load(f).float()
        sal = saliency.cpu().numpy()
        topidx = int(torch.argmax(me.model(inp)))
        row = dict(variant=v[:12], image=name)
        for k, ((old, new), softmax, kw) in specs.items():
            res = []
            for i, cls in enumerate([old, new]):
                np.random.seed(args.seed)
                t = time.time()
                res.append(quantus_ref(cls, me, inp, sal, topidx, softmax, **kw))
                (t_old, t_new)[i][k] = (t_old, t_new)[i].get(k, 0) + time.time() - t
            row[k] = res
        # PIC: same random mask for old and new
        nimg = np.array(img.resize((224, 224)))
        np.random.seed(args.seed)
        mask = pic.generate_random_mask(nimg.shape[0], nimg.shape[1], fraction=0.01)
        m = Metrics()
        t = time.time()
        old_pic = {}
        for key, getf in [("pred_sic", m.get_sic), ("pred_aic", m.get_aic)]:
            # get_pic_auc draws its own mask: call compute_pic_metric with ours, as get_pic_auc does
            orig = pic.generate_random_mask
            pic.generate_random_mask = lambda **_: mask
            try:
                old_pic[key] = getf(me, inp, img, saliency, topidx)
            finally:
                pic.generate_random_mask = orig
        t_old["PIC"] = t_old.get("PIC", 0) + time.time() - t
        t = time.time()
        new_pic = V.get_aic_sic(me, img, saliency, topidx, random_mask=mask)
        t_new["PIC"] = t_new.get("PIC", 0) + time.time() - t
        row["SIC"] = [old_pic["pred_sic"], new_pic["pred_sic"]]
        row["AIC"] = [old_pic["pred_aic"], new_pic["pred_aic"]]
        rows.append(row)
        print(row["variant"], name, {k: (round(a, 4), round(b, 4)) for k, (a, b) in row.items() if isinstance(row[k], list)}, flush=True)

    print("\nmax |old - new| per metric:")
    for k in ["IROF", "FTC", "FTE", "SIC", "AIC"]:
        d = np.array([abs(r[k][0] - r[k][1]) for r in rows])
        print(f"  {k:5s} max {d.max():.2e}  mean {d.mean():.2e}")
    print("\ntime (s, all maps): old vs new")
    for k in t_old:
        print(f"  {k:5s} {t_old[k]:8.1f} {t_new[k]:8.1f}  x{t_old[k] / max(t_new[k], 1e-9):.1f}")


if __name__ == "__main__":
    main()
