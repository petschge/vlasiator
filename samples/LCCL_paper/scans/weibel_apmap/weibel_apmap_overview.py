#!/usr/bin/env python3
"""
Overview map of analysed Weibel AP-map runs: dx/lambda_De against omega_pe*dt, both log-scaled, coloured
by the relative error of the growth rate, gamma/gamma_ref - 1. The reference is the kinetic root
(default), the kinetic root with the centred curl (--vs K) or that root mapped by the theta scheme
(--vs mapped), or with the compact second difference (--vs Kc). The region above the translation-CFL limit is hatched; the top axis gives v_th,x/c.

  python3 weibel_apmap_overview.py [JSON ...] [--out map.png] [--vs ref|K|mapped] [--labels]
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


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("json", nargs="*")
    p.add_argument("--out", default="weibel_apmap.png")
    p.add_argument("--vs", choices=("ref", "K", "Kc", "grid", "mapped"), default="ref")
    p.add_argument("--labels", action="store_true")
    p.add_argument("--max-cfl", type=float, default=0.95)
    a = p.parse_args()
    files = a.json or sorted(glob.glob("weibel_runs/*/run.json"))
    res, bad = [], []
    for f in files:
        try:
            r = json.load(open(f))
        except (OSError, ValueError) as e:
            bad.append((f, str(e).splitlines()[0])); continue
        if not all(k in r for k in ("dx_lde", "wpe_dt", "theta", "dx_de", "vmax_vth")):
            bad.append((f, "missing set-up keys")); continue
        res.append(r)
    for f, why in bad:
        print(f"skipped {f}: {why} (rerun weibel_apmap_analyze.py on its run directory)")
    if not res:
        raise SystemExit("no usable result files")
    key = {"ref": "d_gamma_rel", "K": "d_gamma_rel_K", "Kc": "d_gamma_rel_Kc", "grid": "d_gamma_rel_grid", "mapped": "d_gamma_rel_mapped"}[a.vs]
    r0 = res[0]
    theta, dxde, vmax = r0["theta"], r0["dx_de"], r0["vmax_vth"]
    xs = np.array([r["dx_lde"] for r in res]); ws = np.array([r["wpe_dt"] for r in res])
    xlo, xhi = xs.min() / 1.5, xs.max() * 1.5
    ylo, yhi = ws.min() / 1.5, ws.max() * 1.5
    xx = np.geomspace(xlo, xhi, 100)
    fig, ax = plt.subplots(figsize=(8.0, 5.8))
    ax.fill_between(xx, a.max_cfl * xx / (vmax * max(theta, 1 - theta)), yhi * 10, color="0.9", hatch="///", edgecolor="0.7", lw=0)
    ax.plot(xx, a.max_cfl * xx / (vmax * max(theta, 1 - theta)), "b--", lw=1)
    ok = lambda r: r.get("verdict") == "ok" and isinstance(r.get(key), (int, float)) and math.isfinite(r[key])
    vals = [r[key] for r in res if ok(r)]
    vmax_abs = max([abs(v) for v in vals] + [1e-3])
    norm = SymLogNorm(linthresh=1e-4, vmin=-vmax_abs, vmax=vmax_abs, base=10)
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
            ax.annotate(f"{r[key]:+.1e}", (x, w), xytext=(5, -9), textcoords="offset points", fontsize=5.5)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(xlo, xhi); ax.set_ylim(ylo, yhi)
    ax.set_xlabel(r"$\Delta x/\lambda_{De}$"); ax.set_ylabel(r"$\omega_{pe}\Delta t$")
    inv = lambda v: dxde / np.maximum(np.asarray(v, float), 1e-300)
    ax.secondary_xaxis("top", functions=(inv, inv)).set_xlabel(r"$v_{th,x}/c$")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
    ref = {"ref": "kinetic root", "K": "kinetic root with the centred curl", "Kc": "kinetic root with the compact second difference", "grid": "kinetic root with the implemented grid operators", "mapped": "theta-mapped root"}[a.vs]
    fig.colorbar(sm, ax=ax, pad=0.02).set_label(r"$\gamma/\gamma_{\mathrm{ref}}-1$")
    ax.set_title(f"Weibel AP map, {len(res)} runs; theta = {theta:g}, k d_e = {r0['kde']:g}, T_y/T_x = {r0['tr']:g}, "
                 f"{int(r0['cells_per_wavelength'])} cells per wavelength;\nreference: {ref}; x: no fit", fontsize=9)
    fig.tight_layout()
    fig.savefig(a.out, dpi=160)
    print(f"{a.out}: {len(res)} runs")


if __name__ == "__main__":
    main()
