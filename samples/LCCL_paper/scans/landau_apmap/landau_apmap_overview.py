#!/usr/bin/env python3
"""
Overview map of analysed Landau-damping AP-map runs: dx/lambda_De against omega_pe*dt,
both log-scaled, in two panels: the error of the damping rate, gamma - gamma_ref
(in omega_pe), and the relative error of the frequency, omega/omega_ref - 1. The
reference is the continuous kinetic root (default) or, with --vs mapped, that root
mapped by the theta scheme. The region above the translation-CFL limit is hatched;
the top axis gives k lambda_De.

  python3 landau_apmap_overview.py [JSON ...] [--out map.png] [--vs landau|mapped] [--labels]
"""
import argparse
import glob
import json
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm


def parse():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("json", nargs="*")
    p.add_argument("--out", default="landau_apmap.png")
    p.add_argument("--vs", choices=("landau", "mapped"), default="landau")
    p.add_argument("--labels", action="store_true")
    p.add_argument("--max-cfl", type=float, default=0.95)
    return p.parse_args()


def main():
    a = parse()
    files = a.json or sorted(glob.glob("landau_runs/*/run.json"))
    if not files:
        raise SystemExit("no result files")
    res, bad = [], []
    for f in files:
        try:
            r = json.load(open(f))
        except (OSError, ValueError) as e:
            bad.append((f, str(e).splitlines()[0]))
            continue
        if not all(k in r for k in ("dx_lde", "wpe_dt", "theta", "cells_per_wavelength", "vmax_vth")):
            bad.append((f, "missing set-up keys"))
            continue
        res.append(r)
    for f, why in bad:
        print(f"skipped {f}: {why} (rerun landau_apmap_analyze.py on its run directory)")
    if not res:
        raise SystemExit("no usable result files")
    setups = {(r.get("theta"), r.get("gauss"), r.get("cells_per_wavelength"), r.get("vmax_vth")) for r in res}
    r0 = res[0]
    theta, cpw, vmax = r0["theta"], r0["cells_per_wavelength"], r0["vmax_vth"]
    suffix = "" if a.vs == "landau" else "_mapped"
    xs = np.array([r["dx_lde"] for r in res]); ws = np.array([r["wpe_dt"] for r in res])
    xlo, xhi = xs.min() / 1.5, xs.max() * 1.5
    ylo, yhi = ws.min() / 1.5, ws.max() * 1.5
    xx = np.geomspace(xlo, xhi, 100)
    wcfl = a.max_cfl * xx / (vmax * max(theta, 1 - theta))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))
    panels = (("d_gamma" + suffix, r"$\gamma-\gamma_{\mathrm{ref}}$ ($\omega_{pe}$)", 1e-4),
              ("d_omega_rel" + suffix, r"$\omega/\omega_{\mathrm{ref}}-1$", 1e-4))
    for ax, (key, label, lin) in zip(axes, panels):
        ax.fill_between(xx, wcfl, yhi * 10, color="0.9", hatch="///", edgecolor="0.7", lw=0)
        ax.plot(xx, wcfl, "b--", lw=1)
        ok = lambda r: r.get("verdict") == "ok" and isinstance(r.get(key), (int, float)) and math.isfinite(r[key])
        vals = [r[key] for r in res if ok(r)]
        vmax_abs = max([abs(v) for v in vals] + [10 * lin])
        norm = SymLogNorm(linthresh=lin, vmin=-vmax_abs, vmax=vmax_abs, base=10)
        cmap = plt.get_cmap("RdBu_r")
        for r in res:
            x, w = r["dx_lde"], r["wpe_dt"]
            if not ok(r):
                ax.scatter(x, w, s=70, marker="x", c="k", zorder=3)
                if a.labels:
                    ax.annotate(r.get("verdict", "?"), (x, w), xytext=(5, -9), textcoords="offset points", fontsize=5.5)
                continue
            ax.scatter(x, w, s=75, marker="s", c=[cmap(norm(r[key]))], edgecolors="k", lw=0.5, zorder=3)
            if a.labels:
                ax.annotate(f"{r[key]:.1e}", (x, w), xytext=(5, -9), textcoords="offset points", fontsize=5.5)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(xlo, xhi); ax.set_ylim(ylo, yhi)
        ax.set_xlabel(r"$\Delta x/\lambda_{De}$"); ax.set_ylabel(r"$\omega_{pe}\Delta t$")
        inv = lambda v: 2 * np.pi / (cpw * np.maximum(np.asarray(v, float), 1e-300))
        top = ax.secondary_xaxis("top", functions=(inv, inv))
        top.set_xlabel(r"$k\lambda_{De}$")
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
        fig.colorbar(sm, ax=ax, pad=0.02).set_label(label)
    ref = "continuous kinetic root" if a.vs == "landau" else "kinetic root mapped by the theta scheme"
    title = (f"Landau-damping AP map, {len(res)} runs; theta = {theta:g}, Gauss {int(r0.get('gauss', 1))}, "
             f"{int(cpw)} cells per wavelength; reference: {ref}; x: no fit / growing")
    if len(setups) > 1:
        title += "\nWARNING: the results mix different setups"
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(a.out, dpi=160)
    print(f"{a.out}: {len(res)} runs")


if __name__ == "__main__":
    main()
