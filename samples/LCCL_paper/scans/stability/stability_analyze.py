#!/usr/bin/env python3
"""
Analyse one stability run made from a stability_cfg.py cfg.

  python3 stability_analyze.py RUN.log RUN.cfg [--out-prefix PREFIX]

Reads the per-rank 'apGaussLawCorrection: rank N: max|rho/eps0|=...' lines of the
Vlasiator log (max over ranks per step; max|Ex| of the raw solve if the Gauss
correction was off) and the '# stability:' header of the cfg. Writes
PREFIX.png (time series and windowed growth rate) and PREFIX.json (verdict and
numbers, read by stability_overview.py); PREFIX defaults to the log name
without extension.

Verdict
  unstable  the run bailed out, or the growth rate over the last window is at
            least --gamma-thr omega_pe. Reported gamma: the clean exponential
            phase (1e-9 < max|rho/eps0| < 1e-5) if the run got there, else the
            last window.
  stable    otherwise. Every run shows a slow 'creep' that depends on the time
            step only; it is not counted as an instability. Reported upper limit
            on gamma: the larger of (a) the fastest windowed growth in the second
            half of the run (creep included) and (b) the detection limit
            --floor-efolds / (omega_pe t_run), i.e. the rate an instability needs
            to rise from round-off above the creep within the run.
"""
import argparse
import json
import math
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("log")
    p.add_argument("cfg")
    p.add_argument("--out-prefix", default=None)
    p.add_argument("--gamma-thr", type=float, default=0.02, help="unstable if the last window grows at least this fast (omega_pe)")
    p.add_argument("--window", type=int, default=0, help="window length in steps (default: max(100, steps/8))")
    p.add_argument("--floor-efolds", type=float, default=14.0,
                   help="e-folds from round-off (~1e-15) to the creep level (~1e-9) for the detection limit")
    return p.parse_args()


def read_cfg_info(cfg):
    info = {}
    for line in open(cfg):
        m = re.match(r"# stability: (\w+) = (\S+)", line)
        if m:
            try:
                info[m.group(1)] = float(m.group(2))
            except ValueError:
                info[m.group(1)] = m.group(2)
    if "wpe_dt" not in info:
        raise SystemExit(f"{cfg}: no '# stability:' header (not made by stability_cfg.py?)")
    return info


def read_log(log):
    rho, ex, seen_rho, bail = [], [], False, False
    for line in open(log, errors="replace"):
        if "after raw solve" in line:
            rho.append(0.0)
            m = re.search(r"max\|Ex\|=(\S+)", line)
            ex.append(abs(float(m.group(1))) if m else 0.0)
            continue
        m = re.search(r"rank \d+: max\|rho/eps0\|=(\S+)", line)
        if m and rho:
            seen_rho = True
            rho[-1] = max(rho[-1], abs(float(m.group(1))))
        if "bailing out" in line:
            bail = True
    vals, label = (rho, r"max$|\rho/\epsilon_0|$ (V/m$^2$)") if seen_rho else (ex, r"max$|E_x|$ (V/m)")
    return np.array(vals, float), label, bail


def slope(k, y):
    return np.polyfit(k, y, 1)[0] if len(k) >= 10 else float("nan")


def main():
    a = parse()
    info = read_cfg_info(a.cfg)
    w = info["wpe_dt"]
    v, label, bail = read_log(a.log)
    n = len(v)
    if n < 20:
        raise SystemExit(f"{a.log}: only {n} steps")
    k = np.arange(n)
    good = v > 0
    y = np.where(good, np.log(np.where(good, v, 1.0)), np.nan)
    L = a.window or max(100, n // 8)
    L = min(L, n // 2)

    # windowed growth rate, omega_pe units
    starts = list(range(0, n - L + 1, max(1, L // 2)))
    wg = []
    for s0 in starts:
        m = good[s0:s0 + L]
        wg.append(slope(k[s0:s0 + L][m], y[s0:s0 + L][m]) / w)
    wg = np.array(wg)
    wc = np.array([(s0 + L / 2) * w for s0 in starts])

    m_last = good[n - L:]
    g_last = slope(k[n - L:][m_last], y[n - L:][m_last]) / w
    m_exp = good & (v > 1e-9) & (v < 1e-5)
    g_exp = slope(k[m_exp], y[m_exp]) / w if v.max() > 1e-6 and m_exp.sum() >= 10 else float("nan")

    unstable = bail or (g_last >= a.gamma_thr)
    wpe_t = n * w
    g_detect = a.floor_efolds / wpe_t
    second = wc >= wpe_t / 2
    g_meas_max = np.nanmax(wg[second]) if second.any() else np.nanmax(wg)
    res = dict(info)
    res.update(log=os.path.abspath(a.log), steps=n, wpe_t_run=wpe_t, bail=bail, quantity="rho" if "rho" in label else "Ex",
               verdict="unstable" if unstable else "stable", gamma_thr=a.gamma_thr, window=L,
               gamma_last=g_last, gamma_exp=None if math.isnan(g_exp) else g_exp, gamma_detect=g_detect)
    if unstable:
        res["gamma"] = g_exp if not math.isnan(g_exp) else g_last
        res["gamma_upper"] = None
        msg = f"UNSTABLE: gamma = {res['gamma']:.4f} omega_pe (e-folding {1/(res['gamma']*w):.0f} steps)" + (", bailed out" if bail else "")
    else:
        res["gamma"] = None
        res["gamma_upper"] = max(g_meas_max, g_detect)
        msg = (f"stable: gamma < {res['gamma_upper']:.4f} omega_pe (fastest windowed growth in the second half "
               f"{g_meas_max:.4f}, detection limit {g_detect:.4f})")

    prefix = a.out_prefix or os.path.splitext(a.log)[0]
    json.dump(res, open(prefix + ".json", "w"), indent=1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 6.5), sharex=True)
    t = k * w
    ax1.semilogy(t[good], v[good], "k-", lw=1)
    if unstable and not math.isnan(g_exp):
        kk = k[m_exp]
        ax1.semilogy(kk * w, np.exp(np.polyval(np.polyfit(kk, y[m_exp], 1), kk)), "r--", lw=1.5, label=f"exp. phase: {g_exp:.3f} $\\omega_{{pe}}$")
    kk = k[n - L:][m_last]
    ax1.semilogy(kk * w, np.exp(np.polyval(np.polyfit(kk, y[n - L:][m_last], 1), kk)), "b--", lw=1.5,
                 label=f"last window: {g_last:.4f} $\\omega_{{pe}}$")
    ax1.set_ylabel(label)
    ax1.legend(fontsize=8)
    ax2.plot(wc, wg, "ko-", ms=3)
    ax2.axhline(a.gamma_thr, color="r", ls=":", label=f"threshold {a.gamma_thr:g}")
    if not unstable:
        ax2.axhline(res["gamma_upper"], color="g", ls="--", label=f"upper limit {res['gamma_upper']:.4f}")
    ax2.axhline(0, color="0.6", lw=0.5)
    ax2.set_ylabel(r"windowed $\gamma/\omega_{pe}$")
    ax2.set_xlabel(r"$\omega_{pe} t$")
    ax2.legend(fontsize=8)
    fig.suptitle(f"dx/$\\lambda_{{De}}$ = {info['dx_lde']:g}, $\\omega_{{pe}}\\Delta t$ = {w:g}, c/v$_A$ = {info.get('c_va', float('nan')):g}, "
                 f"{int(info.get('nx', 0))} cells, {n} steps\n{msg}", fontsize=9)
    fig.tight_layout()
    fig.savefig(prefix + ".png", dpi=130)
    print(f"{os.path.basename(prefix)}: {msg}")


if __name__ == "__main__":
    main()
