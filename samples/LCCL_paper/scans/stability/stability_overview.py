#!/usr/bin/env python3
"""
Overview map of analysed stability runs: dx/lambda_De against omega_pe*dt, both
log-scaled. Stable runs are green; unstable runs are coloured by their growth
rate gamma/omega_pe. The region above the translation-CFL limit is hatched.

  python3 stability_overview.py [JSON ...] [--out map.png] [--mark X,W ...] [--labels]

JSON files are stability_analyze.py results (default: stability_runs/*/run.json).
--mark adds a star at (dx/lambda_De, omega_pe dt), e.g. a production grid.
--labels writes gamma (unstable) or the upper limit (stable) next to each point.
"""
import argparse
import glob
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm


def parse():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("json", nargs="*")
    p.add_argument("--out", default="stability_overview.png")
    p.add_argument("--mark", action="append", default=[], help="X,W: star at dx/lambda_De = X, omega_pe dt = W")
    p.add_argument("--labels", action="store_true")
    p.add_argument("--max-cfl", type=float, default=0.95)
    p.add_argument("--rerun-list", default=None, help="write the inconclusive points here (POINTS format for place_runs.sh)")
    return p.parse_args()


def main():
    a = parse()
    files = a.json or sorted(glob.glob("stability_runs/*/run.json"))
    if not files:
        raise SystemExit("no result files")
    res = [json.load(open(f)) for f in files]
    xs = np.array([r["dx_lde"] for r in res]); ws = np.array([r["wpe_dt"] for r in res])

    # CFL is proportional to omega_pe dt / (dx/lambda_De) at fixed velocity grids
    coef = np.median([r["cfl"] * r["dx_lde"] / r["wpe_dt"] for r in res])
    keys = ("c_va", "mr", "beta_e", "drift_va", "theta", "gauss", "filter")
    setups = {tuple(r.get(k) for k in keys) for r in res}

    marks = [tuple(float(v) for v in m.split(",")) for m in a.mark]
    allx = np.concatenate([xs, [m[0] for m in marks]]); allw = np.concatenate([ws, [m[1] for m in marks]])
    fig, ax = plt.subplots(figsize=(8.6, 6.0))
    xlo, xhi = allx.min() / 1.6, allx.max() * 1.6
    ylo, yhi = allw.min() / 1.5, allw.max() * 1.5
    xx = np.geomspace(xlo, xhi, 100)
    wcfl = a.max_cfl * xx / coef
    ax.fill_between(xx, wcfl, yhi * 10, color="0.9", hatch="///", edgecolor="0.7", lw=0)
    ax.plot(xx, wcfl, "b--", lw=1)

    gam = [r["gamma"] for r in res if r["verdict"] == "unstable" and r["gamma"]]
    norm = LogNorm(vmin=min(gam + [0.02]), vmax=max(gam + [0.3]))
    cmap = plt.get_cmap("plasma_r")
    n_u = n_s = n_i = 0
    rerun = []
    for r in res:
        x, w = r["dx_lde"], r["wpe_dt"]
        if r["verdict"] == "inconclusive":
            n_i += 1
            rerun.append(f"{x:g} {w:g}")
            ax.scatter(x, w, s=75, marker="o", facecolors="none", edgecolors="0.4", lw=1.2, zorder=3)
            lab = f"?<{r['gamma_upper']:.3f}"
        elif r["verdict"] == "unstable":
            n_u += 1
            g = r["gamma"] or r["gamma_last"]
            ax.scatter(x, w, s=75, marker="s", c=[cmap(norm(max(g, norm.vmin)))], edgecolors="k", lw=0.6, zorder=3)
            lab = f"{g:.3f}"
        else:
            n_s += 1
            ax.scatter(x, w, s=75, marker="o", c="mediumseagreen", edgecolors="k", lw=0.6, zorder=3)
            lab = f"<{r['gamma_upper']:.3f}"
        if a.labels:
            ax.annotate(lab, (x, w), xytext=(5, -9), textcoords="offset points", fontsize=5.5)
    for x, w in marks:
        ax.scatter(x, w, s=260, marker="*", c="gold", edgecolors="k", lw=0.8, zorder=4)

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(xlo, xhi); ax.set_ylim(ylo, yhi)
    ax.set_xlabel(r"dx / $\lambda_{De}$"); ax.set_ylabel(r"$\omega_{pe}\,\Delta t$")
    r0 = res[0]
    title = (f"{n_u} unstable, {n_s} stable, {n_i} inconclusive runs; c/v$_A$ = {r0.get('c_va'):g}, m$_i$/m$_e$ = {r0.get('mr'):g}, "
             f"$\\beta_e$ = {r0.get('beta_e'):g}, drift {r0.get('drift_va'):g} v$_A$, $\\theta$ = {r0.get('theta'):g}, "
             f"Gauss {int(r0.get('gauss'))}, filter {int(r0.get('filter'))}")
    if len(setups) > 1:
        title += "\nWARNING: the results mix different setups"
    ax.set_title(title, fontsize=8.5)
    h = [plt.Line2D([], [], ls="--", color="b", label=f"CFL = {a.max_cfl:g}; hatched: cannot run"),
         plt.Line2D([], [], ls="", marker="o", mfc="mediumseagreen", mec="k", label="stable"),
         plt.Line2D([], [], ls="", marker="s", mfc=cmap(0.6), mec="k", label="unstable (colour: growth rate)"),
         plt.Line2D([], [], ls="", marker="o", mfc="none", mec="0.4", mew=1.2, label="inconclusive (velocity-box bailout)")]
    if a.mark:
        h.append(plt.Line2D([], [], ls="", marker="*", mfc="gold", mec="k", ms=12, label="marked point"))
    ax.legend(handles=h, fontsize=7, loc="upper left")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
    fig.colorbar(sm, ax=ax, pad=0.02).set_label(r"$\gamma/\omega_{pe}$ of unstable runs")
    fig.tight_layout()
    fig.savefig(a.out, dpi=160)
    if a.rerun_list:
        open(a.rerun_list, "w").write("".join(f"{p}\n" for p in rerun))
    print(f"{a.out}: {n_u} unstable, {n_s} stable, {n_i} inconclusive" + (f"; rerun list in {a.rerun_list}" if a.rerun_list else ""))


if __name__ == "__main__":
    main()
