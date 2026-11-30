#!/usr/bin/env python3
"""
Analyse one Weibel AP-map run made from a weibel_apmap_cfg.py cfg.

  python3 weibel_apmap_analyze.py RUN_DIR [--cfg RUN_DIR/run.cfg] [--out-prefix PREFIX]

Reads the bulk*.vlsv files (analysator), forms the Fourier coefficient b(t) = (2/N) sum_j B_z(x_j)
exp(-i k x_j) of the seeded mode from vg_b_vol, and fits its growth rate as the slope of ln|b| over
the linear phase: from the first time |b| exceeds --start-factor times its initial value (the seed
first splits into growing, decaying and oscillating parts) to the first time it exceeds
--end-fraction of its maximum, that is, about three e-folds below saturation. If the run stops while
the mode still grows at the rate of the window (the default set-up stops well below saturation), the
window extends to the end of the run.

References written to PREFIX.json and shown in PREFIX.png (all in omega_pe):
  gamma_ref     purely growing root of the kinetic dispersion relation
  gamma_ref_K   the same with the centred curl, K = sin(k dx)/dx, in the field equation
  gamma_ref_Kc  the same with the compact second difference, 4 sin^2(k dx/2)/dx^2 in place of k^2
  gamma_ref_grid the implemented coupling: centred curl in Faraday and the RME (K = sin(k dx)/dx),
                node fields handed to the push unaveraged, free streaming with the exact k:
                omega^2 - c^2 K^2 = -omega_pe^2 [zeta Z + (K/k)(Tr - 1)(1 + zeta Z)]
                (the measured rates follow this one to within about 0.03 %)
  gamma_mapped  gamma_ref_K mapped by the theta scheme, g = (1 + (1-theta) gamma dt) / (1 - theta gamma dt)
Verdict: ok, nogrowth (|b| never exceeds the start factor), or short (fewer than 5 samples or less than
two e-folds in the window).
"""
import argparse
import glob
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
    p.add_argument("run_dir")
    p.add_argument("--cfg", default=None)
    p.add_argument("--out-prefix", default=None)
    p.add_argument("--start-factor", type=float, default=5.0)
    p.add_argument("--end-fraction", type=float, default=0.05)
    return p.parse_args()


def read_info(cfg):
    info = {}
    for line in open(cfg):
        m = re.match(r"# apmap: (\w+) = (\S+)", line)
        if m:
            try:
                info[m.group(1)] = float(m.group(2))
            except ValueError:
                info[m.group(1)] = m.group(2)
    if "gamma_ref" not in info:
        raise SystemExit(f"{cfg}: no '# apmap:' header (not made by weibel_apmap_cfg.py?)")
    return info


def load_series(run_dir):
    try:
        import analysator as pt
    except ImportError:
        import pytools as pt
    files = sorted(glob.glob(os.path.join(run_dir, "bulk*.vlsv")))
    if not files:
        raise SystemExit(f"{run_dir}: no bulk*.vlsv")
    t, bz = [], []
    for fn in files:
        f = pt.vlsvfile.VlsvReader(fn)
        cid = f.read_variable("cellid")
        b = f.read_variable("vg_b_vol")[cid.argsort()]
        t.append(f.read_parameter("time"))
        bz.append(np.asarray(b)[:, 2])
    order = np.argsort(t)
    return np.asarray(t)[order], np.asarray(bz)[order]


def weibel_gamma(kde, vtx_c, tr, K_over_k=1.0):
    """Purely growing root (omega_pe) of omega^2 - c^2 K^2 - omega_pe^2 + omega_pe^2 Tr [1 + zeta Z(zeta)] = 0."""
    from scipy.optimize import brentq
    from scipy.special import wofz
    def D(g):
        w = 1j * g
        zeta = w / (math.sqrt(2) * kde * vtx_c)
        return (w**2 - (kde * K_over_k)**2 - 1 + tr * (1 + zeta * 1j * math.sqrt(math.pi) * wofz(zeta))).real
    return brentq(D, 1e-12, 2.0)


def weibel_gamma_grid(kde, vtx_c, tr, kdx):
    """Growth rate (omega_pe) with the operators of the implementation (see gamma_ref_grid above)."""
    from scipy.optimize import brentq
    from scipy.special import wofz
    KoK = math.sin(kdx) / kdx
    def D(g):
        w = 1j * g
        zeta = w / (math.sqrt(2) * kde * vtx_c)
        Z = 1j * math.sqrt(math.pi) * wofz(zeta)
        return (w**2 - (kde * KoK)**2 + zeta * Z + KoK * (tr - 1) * (1 + zeta * Z)).real
    return brentq(D, 1e-12, 2.0)


def fit_growth(t_wpe, amp, args):
    """Growth rate (omega_pe) from the slope of ln|b| over the linear phase."""
    a0 = amp[0]
    above = np.where(amp > args.start_factor * a0)[0]
    res = dict(verdict="nogrowth", i0=0, i1=0)
    if not len(above):
        return res
    i0 = int(above[0])
    imax = int(np.argmax(amp))
    # end of the linear phase: the first time |b| exceeds end_fraction of its maximum, i.e. about
    # ln(1/end_fraction) e-folds below saturation (or below the final value, if the run ends earlier)
    cand = np.where(amp[i0:] > args.end_fraction * amp[imax])[0]
    i1 = i0 + int(cand[0]) if len(cand) else imax
    i1 = int(max(i1, i0))
    # runs that stop in the linear phase (the default) still grow at the end: then the whole rest
    # of the run belongs to the linear phase
    n_end = max(5, (len(amp) - i0) // 6)
    if imax == len(amp) - 1 and i1 - i0 >= 5 and len(amp) - i0 >= 2 * n_end:
        s_end = np.polyfit(t_wpe[-n_end:], np.log(amp[-n_end:]), 1)[0]
        s_win = np.polyfit(t_wpe[i0:i1 + 1], np.log(amp[i0:i1 + 1]), 1)[0]
        if s_win > 0 and s_end >= 0.7 * s_win:
            i1 = len(amp) - 1
    res.update(i0=i0, i1=i1, t_fit=[float(t_wpe[i0]), float(t_wpe[i1])], amp_max_over_seed=float(amp[imax] / a0))
    n = i1 - i0 + 1
    if n < 5:
        res.update(verdict="short")
        return res
    p = np.polyfit(t_wpe[i0:i1 + 1], np.log(amp[i0:i1 + 1]), 1)
    efolds = p[0] * (t_wpe[i1] - t_wpe[i0])
    # spread of the local slope across the window: thirds of the window
    thirds = np.array_split(np.arange(i0, i1 + 1), 3)
    local = [np.polyfit(t_wpe[s], np.log(amp[s]), 1)[0] for s in thirds if len(s) >= 3]
    res.update(gamma=float(p[0]), efolds=float(efolds), gamma_local=[float(x) for x in local],
               verdict="ok" if efolds >= 2 else "short")
    return res


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_json_default)
    os.replace(tmp, path)


def main():
    args = parse()
    cfg = args.cfg or os.path.join(args.run_dir, "run.cfg")
    info = read_info(cfg)
    t, bz = load_series(args.run_dir)
    t_wpe = t * info["wpe"]
    nx = bz.shape[1]
    x = (np.arange(nx) + 0.5) * info["dx"]
    b = 2.0 / nx * bz @ np.exp(-1j * info["k"] * x)
    amp = np.abs(b)
    res = fit_growth(t_wpe, amp, args)
    th, gdt = info["theta"], info["gamma_ref_K"] * info["wpe_dt"]
    g = (1 + (1 - th) * gdt) / (1 - th * gdt)
    out = dict(info)
    out.update(res)
    kdx = 2 * math.pi / info["cells_per_wavelength"]
    gamma_Kc = weibel_gamma(info["kde"], info["vth_c"], info["tr"], math.sin(kdx / 2) / (kdx / 2))
    gamma_grid = weibel_gamma_grid(info["kde"], info["vth_c"], info["tr"], kdx)
    out.update(gamma_mapped=math.log(g) / info["wpe_dt"] if g > 0 else float("nan"), gamma_ref_Kc=gamma_Kc,
               gamma_ref_grid=gamma_grid,
               run_dir=os.path.abspath(args.run_dir))
    if res.get("gamma") is not None:
        out.update(d_gamma_rel=res["gamma"] / info["gamma_ref"] - 1, d_gamma_rel_K=res["gamma"] / info["gamma_ref_K"] - 1,
                   d_gamma_rel_Kc=res["gamma"] / gamma_Kc - 1, d_gamma_rel_grid=res["gamma"] / gamma_grid - 1,
                   d_gamma_rel_mapped=res["gamma"] / out["gamma_mapped"] - 1)
    prefix = args.out_prefix or os.path.join(args.run_dir, "run")
    write_json(prefix + ".json", out)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.semilogy(t_wpe, amp, "k-", lw=1, label="|b(t)|")
    if res.get("gamma") is not None:
        i0, i1 = res["i0"], res["i1"]
        tt = t_wpe[i0:i1 + 1]
        c = np.polyfit(tt, np.log(amp[i0:i1 + 1]), 1)
        ax.semilogy(tt, np.exp(np.polyval(c, tt)), "r--", lw=1.5, label=f"fit: {res['gamma']:.4f}")
        ax.semilogy(tt, np.exp(np.polyval([info['gamma_ref'], c[1] + (c[0] - info['gamma_ref']) * tt[0]], tt)), "b:",
                    lw=1, label=f"kinetic: {info['gamma_ref']:.4f}")
    ax.set_xlabel(r"$\omega_{pe} t$"); ax.set_ylabel(r"$|b|$ (T)")
    ax.legend(fontsize=8)
    ax.set_title(f"$v_{{th,x}}/c$ = {info['vth_c']:g} ($\\Delta x/\\lambda_{{De}}$ = {info['dx_lde']:.3g}), "
                 f"$\\omega_{{pe}}\\Delta t$ = {info['wpe_dt']:g}, $\\theta$ = {th:g}: {res['verdict']}", fontsize=9)
    fig.tight_layout()
    fig.savefig(prefix + ".png", dpi=130)
    print(f"{os.path.basename(os.path.abspath(args.run_dir))}: {res['verdict']}, gamma = {res.get('gamma', float('nan')):.5f} "
          f"(kinetic {info['gamma_ref']:.5f}, with K {info['gamma_ref_K']:.5f}, mapped {out['gamma_mapped']:.5f})")


if __name__ == "__main__":
    main()
