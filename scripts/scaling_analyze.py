"""Fit and plot the IsoFLOP study, and (with --predict) choose the extrapolation run.

    python scripts/scaling_analyze.py                    # fits + plots from runs/scaling/iso
    python scripts/scaling_analyze.py --predict 3e15     # also predict N_opt and loss at 3e15

Writes scaling/results/isoflop_runs.csv, scaling/results/fits.json and docs/scaling_*.png.
If runs/scaling/extrapolation/*/result.json exists it is added to the plots as the
held-out check (never to the fits).
"""
import argparse
import csv
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scaling.fit import bootstrap_isoflop, bootstrap_parametric, fit_parabola, fit_parametric, fit_power_law, isoflop_fit
from scaling.shapes import LADDER, shape_name

ap = argparse.ArgumentParser()
ap.add_argument("--predict", type=float, default=None)
ap.add_argument("--boot-iso", type=int, default=2000)
ap.add_argument("--boot-param", type=int, default=200)
a = ap.parse_args()

# ordinal one-hue ramp (light -> dark = small -> large budget), plus an accent for the check run
RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
ACCENT = "#eb6834"
INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#e4e3dd"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "figure.dpi": 130})


def load(pattern):
    rows = []
    for f in sorted(glob.glob(pattern)):
        r = json.load(open(f))
        r["budget"] = float(os.path.basename(os.path.dirname(f)).split("_")[0][1:])
        rows.append(r)
    return rows


runs = load("runs/scaling/iso/*/result.json")
extra = load("runs/scaling/extrapolation/*/result.json")
os.makedirs("scaling/results", exist_ok=True)
cols = ["budget", "shape", "d_model", "layers", "n", "n_body", "n_head", "D", "steps", "val_loss",
        "flops_6nd", "flops_attn", "train_seconds", "tokens_per_second", "peak_mps_driver_gb", "grad_accum"]
with open("scaling/results/isoflop_runs.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(cols)
    for r in runs + [dict(x, budget=x["budget"]) for x in extra]:
        w.writerow([r.get(c, 1 if c == "grad_accum" else None) for c in cols])

C = np.array([r["budget"] for r in runs])
N = np.array([r["n"] for r in runs], float)
NB = np.array([r["n_body"] for r in runs], float)
D = np.array([r["D"] for r in runs], float)
L = np.array([r["val_loss"] for r in runs])

# ---- approach 2
iso = isoflop_fit(C, N, L)
boot = bootstrap_isoflop(C, N, L, reps=a.boot_iso)
pct = lambda x: [float(v) for v in np.percentile(x, [5, 95])]
# leave-one-budget-out is only meaningful with >= 3 budgets (2 points still define a line)
lobo = []
for c in np.unique(C):
    m = C != c
    if len(np.unique(C[m])) >= 2:
        lobo.append({"left_out": float(c), "a": isoflop_fit(C[m], N[m], L[m])["a"]})
# same profiles, N counted Kaplan-style (blocks only, no output head) - C is unchanged, so
# this only changes which N each run is labelled with
iso_body = isoflop_fit(C, NB, L)
# loss at the optimum as a pure power law in C (2 params; not enough budgets for an E term)
kl, gl = fit_power_law(iso["budgets"], iso["loss_opt"])

# ---- approach 3
par = fit_parametric(N, D, L)
pboot = bootstrap_parametric(N, D, L, par, reps=a.boot_param)
par_body = fit_parametric(NB, D, L)
resid = np.log(par.loss(N, D)) - np.log(L)

fits = {
    "runs": len(runs),
    "budgets": [float(c) for c in iso["budgets"]],
    "approach2": {
        "n_opt": [float(x) for x in iso["n_opt"]], "d_opt": [float(x) for x in iso["d_opt"]],
        "loss_at_vertex": [float(x) for x in iso["loss_opt"]],
        "tokens_per_param_at_opt": [float(x) for x in iso["d_opt"] / iso["n_opt"]],
        "a": iso["a"], "b": iso["b"], "k_n": iso["k_n"], "k_d": iso["k_d"],
        "a_bootstrap_5_95": pct(boot["a"]), "b_bootstrap_5_95": pct(boot["b"]),
        "bootstrap_reps": a.boot_iso, "bootstrap_concave_failures": boot["failed"],
        "leave_one_budget_out": lobo,
        "loss_opt_power_law": {"k": kl, "gamma": gl},
        "kaplan_n_body": {"a": iso_body["a"], "n_opt": [float(x) for x in iso_body["n_opt"]]},
    },
    "approach3": {
        "E": par.E, "A": par.A, "B": par.B, "alpha": par.alpha, "beta": par.beta, "huber_objective": par.objective,
        "a": par.a, "b": par.b,
        "rms_log_residual": float(np.sqrt(np.mean(resid**2))), "max_abs_log_residual": float(np.max(np.abs(resid))),
        "bootstrap_reps": a.boot_param,
        "alpha_5_95": pct([p.alpha for p in pboot]), "beta_5_95": pct([p.beta for p in pboot]),
        "E_5_95": pct([p.E for p in pboot]), "a_5_95": pct([p.a for p in pboot]),
        "kaplan_n_body": {"alpha": par_body.alpha, "beta": par_body.beta, "E": par_body.E, "a": par_body.a},
    },
}

if a.predict:
    cx = a.predict
    n2 = iso["k_n"] * cx ** iso["a"]
    n3 = float(par.n_opt(cx))
    # the run uses the ladder shape closest (in log N) to the approach-2 prediction
    best = min(LADDER, key=lambda s: abs(np.log(s.n) - np.log(n2)))
    dx = cx / (6 * best.n)
    lp = [float(p.loss(best.n, dx)) for p in pboot]
    fits["prediction"] = {
        "budget": cx, "n_opt_approach2": n2, "n_opt_approach3": n3,
        "shape": shape_name(best), "n": best.n, "D": dx,
        "loss_approach3": float(par.loss(best.n, dx)), "loss_approach3_5_95": pct(lp),
        "loss_approach3_at_its_own_opt": float(par.loss(n3, cx / (6 * n3))),
        "loss_opt_power_law": kl * cx**gl,
    }
    # bootstrap interval of the approach-2 N_opt prediction
    nb = []
    rng = np.random.default_rng(1)
    cs = np.unique(C)
    for _ in range(500):
        take = []
        for c in cs:
            idx = np.flatnonzero(C == c)
            while True:
                s = rng.choice(idx, size=len(idx))
                if len(np.unique(N[s])) >= 3:
                    break
            take.append(s)
        t = np.concatenate(take)
        try:
            f = isoflop_fit(C[t], N[t], L[t])
            nb.append(f["k_n"] * cx ** f["a"])
        except ValueError:
            pass
    fits["prediction"]["n_opt_approach2_5_95"] = pct(nb)
if extra:
    fits["extrapolation_actual"] = [{"shape": r["shape"], "budget": r["budget"], "n": r["n"], "D": r["D"],
                                     "val_loss": r["val_loss"], "train_minutes": r["train_seconds"] / 60,
                                     "loss_approach3": float(par.loss(r["n"], r["D"]))} for r in extra]
json.dump(fits, open("scaling/results/fits.json", "w"), indent=2)
print(json.dumps(fits, indent=1))

# ---- plots
cs = list(iso["budgets"])
pred_c = a.predict or (extra[0]["budget"] if extra else None)
all_c = cs + ([pred_c] if pred_c and pred_c not in cs else [])
color = {c: RAMP[i % len(RAMP)] for i, c in enumerate(all_c)}

fig, ax = plt.subplots(figsize=(6.4, 4.2))
for c in cs:
    m = C == c
    p = fit_parabola(N[m], L[m])
    xs = np.logspace(np.log10(N[m].min()) - 0.05, np.log10(N[m].max()) + 0.05, 100)
    ax.plot(xs, np.polyval(p.coef, np.log10(xs)), color=color[c], lw=2)
    ax.scatter(N[m], L[m], s=28, color=color[c], edgecolor="white", linewidth=1.5, zorder=3, label=f"C = {c:.0e}")
    ax.scatter([p.n_opt], [p.loss_opt], marker="*", s=110, color=color[c], edgecolor=INK, linewidth=0.6, zorder=4)
for r in extra:
    ax.scatter([r["n"]], [r["val_loss"]], marker="D", s=40, color=ACCENT, edgecolor="white", linewidth=1.5, zorder=5,
               label=f"check run, C = {r['budget']:.0e}")
ax.set_xscale("log")
ax.set_xlabel("parameters N (excluding input embedding)")
ax.set_ylabel("final validation loss (nats/token)")
ax.set_title("IsoFLOP profiles (star = parabola vertex)", color=INK, fontsize=11, loc="left")
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig("docs/scaling_isoflop.png")

fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
cgrid = np.logspace(np.log10(min(cs)) - 0.2, np.log10(max(all_c)) + 0.2, 50)
for ax, key, k, e, f3, lab in ((axes[0], "n_opt", iso["k_n"], iso["a"], par.n_opt, "N_opt"),
                               (axes[1], "d_opt", iso["k_d"], iso["b"], par.d_opt, "D_opt")):
    ax.plot(cgrid, k * cgrid**e, color=RAMP[2], lw=2, label=f"approach 2: {lab} ∝ C^{e:.2f}")
    ax.plot(cgrid, f3(cgrid), color=MUTED, lw=1.5, ls="--", label=f"approach 3: exponent {par.a if key == 'n_opt' else par.b:.2f}")
    ax.scatter(iso["budgets"], iso[key], s=40, color=RAMP[2], edgecolor="white", linewidth=1.5, zorder=3)
    for r in extra:
        ax.scatter([r["budget"]], [r["n"] if key == "n_opt" else r["D"]], marker="D", s=40, color=ACCENT,
                   edgecolor="white", linewidth=1.5, zorder=4, label="check run (chosen size)")
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlabel("compute C = 6ND (FLOPs)")
    ax.set_ylabel(f"{lab} ({'parameters' if key == 'n_opt' else 'tokens'})")
    ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig("docs/scaling_opt.png")

if extra or a.predict:
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(cgrid, par.loss(par.n_opt(cgrid), par.d_opt(cgrid)), color=MUTED, lw=1.5, ls="--",
            label="approach 3: L(N_opt(C), D_opt(C))")
    ax.scatter(iso["budgets"], iso["loss_opt"], s=40, color=RAMP[2], edgecolor="white", linewidth=1.5, zorder=3,
               label="fitted budgets: parabola minimum")
    pr = fits.get("prediction")
    if pr:
        lo, hi = pr["loss_approach3_5_95"]
        ax.errorbar([pr["budget"]], [pr["loss_approach3"]], yerr=[[pr["loss_approach3"] - lo], [hi - pr["loss_approach3"]]],
                    fmt="o", color=INK, ms=5, capsize=4, label=f"predicted for {pr['shape']} (5-95% bootstrap)")
    for r in extra:
        ax.scatter([r["budget"]], [r["val_loss"]], marker="D", s=50, color=ACCENT, edgecolor="white", linewidth=1.5,
                   zorder=5, label=f"actual {r['shape']}: {r['val_loss']:.3f}")
    ax.set_xscale("log")
    ax.set_xlabel("compute C = 6ND (FLOPs)")
    ax.set_ylabel("validation loss (nats/token)")
    ax.set_title("Extrapolation: predicted vs. actual", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig("docs/scaling_prediction.png")
