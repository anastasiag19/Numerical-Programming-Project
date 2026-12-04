"""
experiments.py -- all experiments, figures (results/*.png), CSVs and LaTeX tables.

E1  step-size study of finite differences (truncation vs round-off, float64 vs float32)
E2  reconstruction / differentiation error vs noise level  (against the exact solution)
E3  k-means classification quality vs noise level (adjusted Rand index, accuracy)
E4  sensitivity to the video frame rate
E5  floating-point precision: float32 vs float64 in the pipeline
E6  which features separate the lunge types (F-ratio)
"""
import csv
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from analysis import (EDGE, FEATURE_NAMES, adjusted_rand_index, dense_grid, error_norms,
                      features, kinematics, kmeans, matched_accuracy, standardize)
from generate_data import make_dataset
from lunge_model import trajectory
from numerics import METHOD_LABELS, METHODS, fd_at_point

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
os.makedirs(RES, exist_ok=True)
plt.rcParams.update({"figure.dpi": 120, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
SHORT = {"lagrange_equi": "Lagrange (all frames)", "lagrange_cheb": "Lagrange (Chebyshev frames)",
         "lagrange_pw3": "Piecewise cubic Lagrange", "spline": "Cubic spline",
         "lsq_cheb12": "Least-squares poly (deg 12)"}
SIGMAS = [0.0, 0.002, 0.005, 0.01, 0.02]
REPS = 5


def fmt(v):
    if not np.isfinite(v):
        return "diverged"
    if v == 0:
        return "0"
    if abs(v) >= 1e3 or abs(v) < 1e-2:
        m, e = f"{v:.1e}".split("e")
        return f"${m}\\times10^{{{int(e)}}}$"
    return f"{v:.3g}"


def _f(v):
    return v if np.isfinite(v) else np.nan


def write_csv(name, header, rows):
    with open(os.path.join(RES, name), "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def write_tex(name, text):
    with open(os.path.join(RES, name), "w") as f:
        f.write(text)


# ------------------------------------------------------------------ E1
def scurve(t, A=0.9, w=0.07, tc=0.35):
    """Smooth lunge-like S-curve with exact derivatives, used ONLY for the step-size study.
    (The piecewise-quintic lunge model would hide the truncation error of 4th-order stencils:
    they are exact on polynomials up to degree 4 and 5, so the curve would be unrepresentative.)"""
    u = (np.asarray(t, float) - tc) / w
    sech2 = 1.0 / np.cosh(u) ** 2
    return (A / 2 * (1 + np.tanh(u)), A / (2 * w) * sech2, -A / w ** 2 * sech2 * np.tanh(u))


def e1_step_size():
    t0 = 0.35 - 0.5 * 0.07
    exact_v = scurve(t0)[1]
    exact_a = scurve(t0)[2]
    hs = np.logspace(-9, -1, 60)
    rows, best = [], {}
    for dtype in (np.float64, np.float32):
        for order, scheme in [(1, "forward"), (1, "central2"), (1, "central4"),
                              (2, "central2"), (2, "central4")]:
            errs = []
            for h in hs:
                vals = scurve(t0 + np.arange(-2, 3) * h)[0].astype(dtype)
                est = float(fd_at_point(vals, h, order, scheme))
                err = abs(est - (exact_v if order == 1 else exact_a))
                errs.append(err)
                rows.append([np.dtype(dtype).name, order, scheme, h, err])
            errs = np.array(errs); j = int(np.argmin(errs))
            best[(np.dtype(dtype).name, order, scheme)] = (hs[j], errs[j])
    write_csv("e1_step_size.csv", ["dtype", "derivative_order", "scheme", "h", "abs_error"], rows)

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    sty = {"forward": "C0", "central2": "C1", "central4": "C2"}
    for k, order in enumerate((1, 2)):
        for (dt, o, s), _ in best.items():
            if o != order:
                continue
            sel = [r for r in rows if r[0] == dt and r[1] == o and r[2] == s]
            ax[k].loglog([r[3] for r in sel], [r[4] for r in sel], color=sty[s],
                         ls="-" if dt == "float64" else "--", label=f"{s}, {dt}")
        ax[k].set_xlabel("step size h [s]"); ax[k].set_ylabel("absolute error")
        ax[k].set_title(["first derivative (velocity)", "second derivative (acceleration)"][k])
        ax[k].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_step_size.png"), dpi=200); plt.close(fig)

    lines = ["\\begin{tabular}{llrrr}\\toprule",
             "Derivative & Scheme & Precision & best $h$ [s] & min.\\ error \\\\\\midrule"]
    for (dt, o, s), (h, e) in best.items():
        lines.append(f"{'$v$' if o == 1 else '$a$'} & {s.replace('central', 'central-')} & {dt} & {fmt(h)} & {fmt(e)} \\\\")
    lines.append("\\bottomrule\\end{tabular}")
    write_tex("table_step_size.tex", "\n".join(lines))
    return best


# ------------------------------------------------------------------ E2 + E3
def run_pipeline_on(lunges, method, scheme="central2", dtype=np.float64):
    """Per-lunge error norms (vs exact solution) and the feature matrix."""
    errs, F = [], []
    for L in lunges:
        o = L["observed"]
        with np.errstate(all="ignore"):   # divergent methods overflow on purpose; flagged below
            t, x, v, a = kinematics(method, L["t"][o], L["x_noisy"][o], scheme=scheme, dtype=dtype)
        xt, vt, at = trajectory(L["params"], t)
        e = [error_norms(x, xt)[0], error_norms(x, xt)[1], error_norms(v, vt)[0], error_norms(a, at)[0]]
        errs.append([np.inf if not np.isfinite(q) else q for q in e])  # NaN/overflow = diverged
        F.append(features(t, x.astype(float), v.astype(float), a.astype(float)))
    return np.array(errs), np.array(F)


def classify(F, y, seed):
    lab, _ = kmeans(standardize(F), 3, seed)
    return adjusted_rand_index(y, lab), matched_accuracy(y, lab), lab


def e2_e3_noise():
    rows = []
    store = {}
    for si, sigma in enumerate(SIGMAS):
        for m in METHODS:
            errs_all, ari, acc = [], [], []
            for r in range(REPS):
                D = make_dataset(config.N_PER_CLASS, config.FPS, sigma, config.DROPOUT,
                                 config.SEED + 100 * si + r)
                y = np.array([L["label"] for L in D])
                errs, F = run_pipeline_on(D, m)
                errs_all.append(errs)
                a_, c_, lab = classify(F, y, config.SEED + r)
                ari.append(a_); acc.append(c_)
                if r == 0:
                    store[(sigma, m)] = (F, y, lab)
            E = np.vstack(errs_all)
            rows.append([sigma, m, np.median(E[:, 0]), np.median(E[:, 1]), np.median(E[:, 2]),
                         np.median(E[:, 3]), np.mean(ari), np.std(ari), np.mean(acc), np.std(acc)])
    hdr = ["sigma", "method", "med_pos_rmse", "med_pos_maxerr", "med_vel_rmse", "med_acc_rmse",
           "ari_mean", "ari_sd", "acc_mean", "acc_sd"]
    write_csv("e2_e3_noise.csv", hdr, rows)
    return rows, store


def fig_data_and_recon():
    # (a) exact lunge types
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
    rng = np.random.default_rng(1)
    t = dense_grid()
    from lunge_model import sample_params
    for lab in config.CLASSES:
        p = dict(label=lab, onset=0.17, t_scale=1.0, a_scale=1.0)
        for k, q in enumerate(trajectory(p, t)):
            ax[k].plot(t, q, label=lab)
    for k, tt in enumerate(["position [m]", "velocity [m/s]", "acceleration [m/s$^2$]"]):
        ax[k].set_title(tt); ax[k].set_xlabel("t [s]")
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_model.png"), dpi=200); plt.close(fig)

    # (b) reconstructions of one noisy lunge
    D = make_dataset(config.N_PER_CLASS, config.FPS, config.SIGMA, config.DROPOUT, config.SEED)
    L = D[0]; o = L["observed"]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.8))
    xt, vt, at = trajectory(L["params"], t)
    ax[0].plot(t, xt, "k", lw=2, label="exact")
    ax[1].plot(t, vt, "k", lw=2); ax[2].plot(t, at, "k", lw=2)
    ax[0].plot(L["t"][o], L["x_noisy"][o], "k.", ms=4, label="observed frames")
    for m, c in zip(METHODS, ["C3", "C0", "C1", "C2", "C4"]):
        tt, x, v, a = kinematics(m, L["t"][o], L["x_noisy"][o])
        ax[0].plot(tt, x, c, lw=1, label=SHORT[m]); ax[1].plot(tt, v, c, lw=0.9); ax[2].plot(tt, a, c, lw=0.9)
    ax[0].set_ylim(-0.4, 1.4); ax[1].set_ylim(-3, 8); ax[2].set_ylim(-80, 80)
    for k, tt_ in enumerate(["position [m]", "velocity [m/s] (FD)", "acceleration [m/s$^2$] (FD)"]):
        ax[k].set_title(tt_); ax[k].set_xlabel("t [s]")
    ax[0].legend(fontsize=5.5, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_reconstruction.png"), dpi=200); plt.close(fig)


def fig_noise(rows):
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6))
    for m in METHODS:
        if m == "lagrange_equi":      # off the scale (errors >= 1e6): see Table 2
            continue
        R = [r for r in rows if r[1] == m and r[0] > 0]
        s = [r[0] for r in R]
        ax[0].loglog(s, [_f(r[2] * 1e3) for r in R], "o-", ms=3, label=SHORT[m])
        ax[1].loglog(s, [_f(r[4]) for r in R], "o-", ms=3); ax[2].loglog(s, [_f(r[5]) for r in R], "o-", ms=3)
    for k, tt in enumerate(["position RMSE [mm]", "velocity RMSE [m/s]", "acceleration RMSE [m/s$^2$]"]):
        ax[k].set_title(tt); ax[k].set_xlabel("noise $\\sigma$ [m]")
        ax[k].set_xticks([0.002, 0.005, 0.01, 0.02])
        ax[k].set_xticklabels(["0.002", "0.005", "0.01", "0.02"], fontsize=7)
        ax[k].minorticks_off()
    ax[0].legend(fontsize=5.5)
    fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_noise_error.png"), dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for m in METHODS:
        R = [r for r in rows if r[1] == m]
        ax.errorbar([r[0] for r in R], [r[6] for r in R], yerr=[r[7] for r in R], marker="o", ms=3,
                    capsize=2, label=SHORT[m])
    ax.set_xlabel("noise $\\sigma$ [m]"); ax.set_ylabel("adjusted Rand index"); ax.set_ylim(-0.1, 1.05)
    ax.legend(fontsize=5.5)
    fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_noise_ari.png"), dpi=200); plt.close(fig)


def fig_clusters(store):
    F, y, lab = store[(0.01, "lagrange_cheb")]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for k, (i, j) in enumerate([(0, 3), (0, 1)]):
        for c, name in enumerate(config.CLASSES):
            s = y == c
            ax[k].scatter(F[s, i], F[s, j], marker="o", s=14, label=f"true: {name}", alpha=0.7)
        ax[k].set_xlabel(FEATURE_NAMES[i]); ax[k].set_ylabel(FEATURE_NAMES[j])
    ax[0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_clusters.png"), dpi=200); plt.close(fig)


def tables_noise(rows):
    L = ["\\begin{tabular}{lrrrrrr}\\toprule",
         " & \\multicolumn{3}{c}{$\\sigma=0$} & \\multicolumn{3}{c}{$\\sigma=0.01$ m} \\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
         "Method & pos [mm] & $v$ [m/s] & $a$ [m/s$^2$] & pos [mm] & $v$ [m/s] & $a$ [m/s$^2$] \\\\\\midrule"]
    for m in METHODS:
        a = [r for r in rows if r[1] == m and r[0] == 0.0][0]
        b = [r for r in rows if r[1] == m and r[0] == 0.01][0]
        L.append(f"{SHORT[m]} & {fmt(a[2]*1e3)} & {fmt(a[4])} & {fmt(a[5])} & "
                 f"{fmt(b[2]*1e3)} & {fmt(b[4])} & {fmt(b[5])} \\\\")
    L.append("\\bottomrule\\end{tabular}")
    write_tex("table_errors.tex", "\n".join(L))

    L = ["\\begin{tabular}{l" + "r" * len(SIGMAS) + "}\\toprule",
         "Method & " + " & ".join(f"$\\sigma={s:g}$" for s in SIGMAS) + " \\\\\\midrule"]
    for m in METHODS:
        cells = []
        for s in SIGMAS:
            r = [q for q in rows if q[1] == m and q[0] == s][0]
            cells.append(f"{r[6]:.2f} ({r[7]:.2f})")
        L.append(f"{SHORT[m]} & " + " & ".join(cells) + " \\\\")
    L.append("\\bottomrule\\end{tabular}")
    write_tex("table_ari.tex", "\n".join(L))


# ------------------------------------------------------------------ E4
def e4_fps():
    rows = []
    for fi, fps in enumerate([15, 20, 30, 60, 120]):
        for m in METHODS:
            errs_all, ari = [], []
            for r in range(REPS):
                D = make_dataset(config.N_PER_CLASS, fps, 0.005, config.DROPOUT,
                                 config.SEED + 1000 + 100 * fi + r)
                y = np.array([L["label"] for L in D])
                errs, F = run_pipeline_on(D, m)
                errs_all.append(errs); ari.append(classify(F, y, config.SEED + r)[0])
            E = np.vstack(errs_all)
            rows.append([fps, m, np.median(E[:, 2]), np.median(E[:, 3]), np.mean(ari), np.std(ari)])
    write_csv("e4_fps.csv", ["fps", "method", "med_vel_rmse", "med_acc_rmse", "ari_mean", "ari_sd"], rows)
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6))
    for m in METHODS:
        R = [r for r in rows if r[1] == m]
        f = [r[0] for r in R]
        ax[0].loglog(f, [_f(r[2]) for r in R], "o-", ms=3, label=SHORT[m])
        ax[1].loglog(f, [_f(r[3]) for r in R], "o-", ms=3)
        ax[2].errorbar(f, [r[4] for r in R], yerr=[r[5] for r in R], marker="o", ms=3, capsize=2)
    for k, tt in enumerate(["velocity RMSE [m/s]", "acceleration RMSE [m/s$^2$]", "adjusted Rand index"]):
        ax[k].set_title(tt); ax[k].set_xlabel("frame rate [fps]")
        ax[k].set_xscale("log"); ax[k].set_xticks([15, 30, 60, 120])
        ax[k].set_xticklabels(["15", "30", "60", "120"]); ax[k].minorticks_off()
    ax[0].legend(fontsize=5.5)
    fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_fps.png"), dpi=200); plt.close(fig)
    return rows


# ------------------------------------------------------------------ E5
def e5_precision():
    rows = []
    for sigma in (0.0, 0.01):
        res = {}
        for dt in (np.float64, np.float32):
            E, ari = [], []
            for r in range(REPS):
                D = make_dataset(config.N_PER_CLASS, config.FPS, sigma, config.DROPOUT,
                                 config.SEED + 5000 + r)
                y = np.array([L["label"] for L in D])
                e, F = run_pipeline_on(D, "lagrange_pw3", dtype=dt)
                E.append(e); ari.append(classify(F, y, config.SEED + r)[0])
            E = np.vstack(E)
            res[np.dtype(dt).name] = (np.median(E[:, 0]), np.median(E[:, 2]), np.median(E[:, 3]), np.mean(ari))
            rows.append([sigma, np.dtype(dt).name, *res[np.dtype(dt).name]])
    write_csv("e5_precision.csv", ["sigma", "dtype", "med_pos_rmse", "med_vel_rmse", "med_acc_rmse", "ari_mean"], rows)
    L = ["\\begin{tabular}{llrrrr}\\toprule",
         "$\\sigma$ [m] & Precision & pos [mm] & $v$ [m/s] & $a$ [m/s$^2$] & ARI \\\\\\midrule"]
    for r in rows:
        L.append(f"{r[0]:g} & {r[1]} & {fmt(r[2]*1e3)} & {fmt(r[3])} & {fmt(r[4])} & {r[5]:.2f} \\\\")
    L.append("\\bottomrule\\end{tabular}")
    write_tex("table_precision.tex", "\n".join(L))
    return rows


# ------------------------------------------------------------------ E6
def e6_feature_fratio(store):
    F, y, _ = store[(0.01, "lagrange_cheb")]
    rows = []
    for j, name in enumerate(FEATURE_NAMES):
        g = [F[y == c, j] for c in range(3)]
        grand = F[:, j].mean()
        between = sum(len(x) * (x.mean() - grand) ** 2 for x in g) / 2
        within = sum(((x - x.mean()) ** 2).sum() for x in g) / (len(y) - 3)
        rows.append([name, between / within])
    write_csv("e6_feature_fratio.csv", ["feature", "F_ratio"], rows)
    L = ["\\begin{tabular}{lr}\\toprule Feature & F-ratio \\\\\\midrule"]
    for n, f in rows:
        L.append(f"{n.replace('^2', '$^2$')} & {fmt(f)} \\\\")
    L.append("\\bottomrule\\end{tabular}")
    write_tex("table_fratio.tex", "\n".join(L))
    return rows


def main():
    t0 = time.time()
    best = e1_step_size(); print(f"E1 done ({time.time()-t0:.0f}s)")
    fig_data_and_recon()
    rows, store = e2_e3_noise(); print(f"E2/E3 done ({time.time()-t0:.0f}s)")
    fig_noise(rows); tables_noise(rows); fig_clusters(store)
    e4_fps(); print(f"E4 done ({time.time()-t0:.0f}s)")
    e5_precision(); print(f"E5 done ({time.time()-t0:.0f}s)")
    e6_feature_fratio(store)
    print(f"experiments finished in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
