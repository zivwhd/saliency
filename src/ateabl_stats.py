"""
Statistics for the ATE approximation experiments (outputs of src/ateabl.py).

Notation follows Section 3.4.x / Appendix F of the JMLR revision:
  n          number of pixels (224*224)
  p, v       treatment probability of the partition and v = p(1-p)
  Z          feature-level assignments of the evaluation masks (N x k)
  Y          model response  f(x^m) - f(b)
  tau_j      SLOC ATE estimate of cell j = sum of attributions over the cell
  g          completeness gap  Y - sum_j Z_j tau_j
  Delta_j    ATE_j - tau_j
  L_c(P)     0.5 E[g^2 / |m|_1]  (population completeness loss on partition P)

Squared quantities (sum Delta^2, sum ATE^2) are estimated without Monte-Carlo
inflation by the split-half product  sum_j Delta_j^(A) Delta_j^(B).
"""

import glob, os
import numpy as np
import pandas as pd
import torch

N_PIX = 224 * 224


def load_results(path_glob):
    return [torch.load(f, weights_only=False) for f in sorted(glob.glob(path_glob))]


def _dm_ate(Z, Y):
    """difference-of-means ATE and its standard error, per feature."""
    Zf = Z.astype(float)
    n1 = Zf.sum(0)
    n0 = Z.shape[0] - n1
    s1 = Y @ Zf
    s0 = Y.sum() - s1
    m1, m0 = s1 / n1, s0 / n0
    q1 = (Y ** 2) @ Zf
    q0 = (Y ** 2).sum() - q1
    v1 = q1 / n1 - m1 ** 2
    v0 = q0 / n0 - m0 ** 2
    return m1 - m0, np.sqrt(v1 / (n1 - 1) + v0 / (n0 - 1))


def config_name(c):
    if c["method"] == "SLOC":
        return "SLOC"
    return f"SLOC_ls|M={c['nmasks']}|tv={c['tv']:g}|r={c['ridge']:g}"


def partition_stats(ev, tau):
    """All bound terms for one evaluation partition and one attribution map."""
    Z = ev["Z"].numpy()
    Y = ev["Y"].double().numpy()
    sizes = ev["sizes"].double().numpy()
    tau = tau.double().numpy()
    p = float(ev["p"])
    v = p * (1 - p)
    N, k = Z.shape

    msize = Z.astype(float) @ sizes
    g = Y - Z.astype(float) @ tau
    with np.errstate(divide="ignore", invalid="ignore"):
        lc_terms = np.where(msize > 0, g ** 2 / msize, 0.0)
    Lc = 0.5 * lc_terms.mean()

    ate, se = _dm_ate(Z, Y)
    delta = ate - tau
    h = N // 2
    ateA, _ = _dm_ate(Z[:h], Y[:h])
    ateB, _ = _dm_ate(Z[h:], Y[h:])
    dA, dB = ateA - tau, ateB - tau

    D2 = float(dA @ dB)                    # unbiased estimate of sum Delta^2
    ATE2 = float(ateA @ ateB)              # unbiased estimate of sum ATE^2
    varY = Y.var()
    varg = g.var()
    Eg2 = (g ** 2).mean()
    mg = g.mean()
    B = 2 * N_PIX * Lc                     # bound on v * sum Delta^2

    ind_bound = np.sqrt(2 * Lc * (N_PIX * p + (1 - 2 * p) * sizes) / v)

    part = dict(
        L=ev["L"], p=p, v=v, k=k, N=N,
        Lc=Lc, B=B, Eg2=Eg2, mean_g2=mg ** 2, var_g=varg, var_Y=varY,
        vD2=v * D2, vD2_naive=v * float(delta @ delta),
        vD2_secorr=v * float(delta @ delta - se @ se),
        I_Y=varY - v * ATE2,               # interaction energy from the model response (Lemma 2)
        I_g=varg - v * D2,                 # interaction energy from the gap decomposition
        slack_m=B - Eg2,                   # loss of replacing |m|_1 by n
        D2=D2, ATE2=ATE2,
        tightness=v * D2 / B,
        rel_err=D2 / ATE2 if ATE2 > 0 else np.nan,
    )
    cells = dict(ate=ate, se=se, tau=tau, delta=delta, size=sizes, ind_bound=ind_bound)
    return part, cells


def collect(results, family):
    """Returns (configs, partitions, cells, images) DataFrames for one family."""
    crows, prows, cellrows, irows = [], [], [], []
    for r in results:
        fam = r["families"].get(family)
        if fam is None:
            continue
        img = r["image"]
        irows.append(dict(image=img, model=r["model"], topidx=r["topidx"], f_x=r["f_x"], f_b=r["f_b"],
                          probs=tuple(fam["p"])))
        test_msize = fam["test_msize"].double().numpy()
        for c in fam["configs"]:
            name = config_name(c)
            g_test = c["g_test"].double().numpy()
            Lc_D = 0.5 * np.mean(g_test ** 2 / test_msize)
            parts = []
            for pi, (ev, tau) in enumerate(zip(fam["evals"], c["tau"])):
                part, cells = partition_stats(ev, tau)
                part.update(image=img, model=r["model"], config=name, partition=pi)
                prows.append(part)
                parts.append(part)
                cdf = pd.DataFrame(cells)
                cdf["image"], cdf["model"], cdf["config"], cdf["partition"] = img, r["model"], name, pi
                cdf["L"], cdf["p"] = ev["L"], ev["p"]
                cellrows.append(cdf)
            crows.append(dict(
                image=img, model=r["model"], config=name, method=c["method"],
                nmasks=c["nmasks"], tv=c["tv"], ridge=c["ridge"],
                train_Lc=c["train_Lc"], test_Lc=Lc_D,
                B_D=2 * N_PIX * Lc_D,                                     # Proposition 1 RHS (v kept inside)
                vD2_avg=np.mean([q["vD2"] for q in parts]),               # Proposition 1 LHS
                Lc_P_avg=np.mean([q["Lc"] for q in parts]),
                ATE2_avg=np.mean([q["ATE2"] for q in parts]),
                D2_avg=np.mean([q["D2"] for q in parts]),
                var_Y_avg=np.mean([q["var_Y"] for q in parts]),
            ))
    configs = pd.DataFrame(crows)
    if len(configs):
        configs["tightness_D"] = configs["vD2_avg"] / configs["B_D"]
        configs["rel_err"] = configs["D2_avg"] / configs["ATE2_avg"]
    return configs, pd.DataFrame(prows), pd.concat(cellrows, ignore_index=True), pd.DataFrame(irows)


def ate_agreement(cells):
    """Agreement between tau (SLOC) and the reference ATE, corrected for MC noise in the ATE."""
    ate, tau, se = cells["ate"].values, cells["tau"].values, cells["se"].values
    var_ate = ate.var() - np.mean(se ** 2)
    cov = np.mean((ate - ate.mean()) * (tau - tau.mean()))
    d = tau - ate
    return pd.Series(dict(
        n_cells=len(ate),
        r=np.corrcoef(ate, tau)[0, 1],
        r_corrected=cov / np.sqrt(max(var_ate, 1e-30) * tau.var()),
        slope=cov / ate.var(),
        slope_corrected=cov / var_ate,                       # errors-in-variables corrected
        bias=d.mean(),
        rmse_corrected=np.sqrt(max(np.mean(d ** 2) - np.mean(se ** 2), 0)),
        rel_rmse=np.sqrt(max(np.mean(d ** 2) - np.mean(se ** 2), 0) / max(np.mean(ate ** 2) - np.mean(se ** 2), 1e-30)),
        mean_abs_ate=np.abs(ate).mean(),
        mean_se=se.mean(),
    ))
