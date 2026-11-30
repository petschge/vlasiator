#!/usr/bin/env python3
"""
Analyse one Landau-damping AP-map run made from a landau_apmap_cfg.py cfg.

  python3 landau_apmap_analyze.py RUN_DIR [--cfg RUN_DIR/run.cfg] [--out-prefix PREFIX]

Reads the bulk*.vlsv files (analysator), forms the complex Fourier coefficient
a(t) = (2/N) sum_j E_x(x_j) exp(-i k x_j) of the box mode from vg_e_vol, and
extracts its complex frequency with the matrix-pencil method: the sampled mode is a
sum of terms z^n, and the dominant pair of poles z gives the frequency
omega = |arg z| / dt_out and the damping rate gamma = ln|z| / dt_out. Because the
time-discrete scheme multiplies the mode by a fixed factor per step, this measures
the scheme's own eigenvalue directly, also when omega_pe dt > 1.

The fit window starts at --t-start (in 1/omega_pe) and ends where the envelope of
|a| has fallen to --floor of its value at the start (above the noise floor of the
velocity-space remap), at the recurrence time, or at the end of the run.

References written to PREFIX.json and shown in PREFIX.png:
  landau    least-damped root of the continuous kinetic dispersion relation
  mapped    that root mapped by the theta scheme, g = (1 - i(1-theta) w dt) / (1 + i theta w dt),
            the discrete relation of Section 3.8 of the white paper applied to the kinetic root
Verdict: ok, growing (the envelope grows by more than --grow over the window),
or nofit (too few samples).
"""
import argparse
import glob
import json
import math
import os
import re

import numpy as np
from scipy.optimize import root
from scipy.special import wofz
from scipy.ndimage import maximum_filter1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir")
    p.add_argument("--cfg", default=None, help="cfg with '# apmap:' header (default: RUN_DIR/run.cfg)")
    p.add_argument("--out-prefix", default=None, help="default: RUN_DIR/run")
    p.add_argument("--t-start", type=float, default=1.0,
                   help="start of the fit window, 1/omega_pe (at least the second sample)")
    p.add_argument("--floor", type=float, default=3e-3, help="end the window where the envelope falls below this fraction")
    p.add_argument("--order", type=int, default=4, help="matrix-pencil model order")
    p.add_argument("--grow", type=float, default=3.0, help="envelope growth over the window that counts as growing")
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
    if "wpe_dt" not in info:
        raise SystemExit(f"{cfg}: no '# apmap:' header (not made by landau_apmap_cfg.py?)")
    return info


def landau_root(klde):
    """Least-damped root (omega/omega_pe, complex) of 1 + [1 + zeta Z(zeta)]/(k lambda_De)^2 = 0.
    Several starting guesses; a root counts only if |eps| < 1e-9. For very small k lambda_De,
    where the damping underflows, the weak-damping estimate is returned."""
    def eps(w):
        zeta = w / (klde * math.sqrt(2))
        with np.errstate(all="ignore"):
            return 1 + (1 + zeta * 1j * math.sqrt(math.pi) * wofz(zeta)) / klde**2

    def eqs(v):
        e = eps(complex(v[0], v[1]))
        return [e.real, e.imag]

    wr = math.sqrt(1 + 3 * klde**2)
    zr = wr / (klde * math.sqrt(2))
    gi = -math.sqrt(math.pi / 8) / klde**3 * math.exp(-zr**2 - 1.5)
    found = []
    for guess in ((wr, gi), (wr, -0.01), (wr, -0.1), (1.42, -0.15), (1.5, -0.5), (2.05, -0.85)):
        sol = root(eqs, guess, tol=1e-14)
        w = complex(sol.x[0], sol.x[1])
        if w.real > 0 and abs(eps(w)) < 1e-9:
            found.append(w)
    if found:
        w = max(found, key=lambda w: w.imag)
        return complex(w.real, min(w.imag, 0.0))  # round-off can leave +1e-16
    return complex(wr, gi)


def theta_map(w, wdt, theta):
    """Complex omega/omega_pe after the theta-scheme map of the continuous root w (omega_pe = 1)."""
    g = (1 - 1j * (1 - theta) * w * wdt) / (1 + 1j * theta * w * wdt)
    return 1j * np.log(g) / wdt


def matrix_pencil(y, order):
    """Poles z and amplitudes c of y[n] ~ sum_m c_m z_m^n."""
    n = len(y)
    L = n // 2
    Y = np.array([y[i:i + L + 1] for i in range(n - L)])
    _, s, vh = np.linalg.svd(Y, full_matrices=False)
    order = min(order, len(s))
    V = vh[:order].conj().T
    z = np.linalg.eigvals(np.linalg.pinv(V[:-1]) @ V[1:])
    vander = np.vander(z, n, increasing=True).T
    c = np.linalg.lstsq(vander, y, rcond=None)[0]
    return z, c, vander @ c


def load_series(run_dir):
    try:
        import analysator as pt
    except ImportError:
        import pytools as pt
    files = sorted(glob.glob(os.path.join(run_dir, "bulk*.vlsv")))
    if not files:
        raise SystemExit(f"{run_dir}: no bulk*.vlsv")
    t, ex = [], []
    for fn in files:
        f = pt.vlsvfile.VlsvReader(fn)
        cid = f.read_variable("cellid")
        e = f.read_variable("vg_e_vol")[cid.argsort()]
        t.append(f.read_parameter("time"))
        ex.append(np.asarray(e)[:, 0])
    order = np.argsort(t)
    return np.asarray(t)[order], np.asarray(ex)[order]


def analyse(t_wpe, a, info, args):
    dto = t_wpe[1] - t_wpe[0]
    env = maximum_filter1d(np.abs(a), size=max(3, int(round(2 * math.pi / dto / 1.0))), mode="nearest")
    i0 = max(1, int(np.searchsorted(t_wpe, args.t_start)))
    i0 = min(i0, len(a) - 1)
    t_rec = info.get("wpe_t_recurrence", np.inf)
    floor = args.floor
    while True:
        # strongly damped modes (theta = 1 in the AP regime) fall below the floor within a few
        # samples; lower it, down to 1e-9, until the window holds at least 6 samples
        stop = len(a)
        below = np.where(env[i0:] < floor * env[i0])[0]
        if len(below):
            stop = i0 + below[0]
        stop = int(min(stop, np.searchsorted(t_wpe, 0.9 * t_rec)))
        if stop - i0 >= 6 or floor < 1e-9:
            break
        floor *= 0.1
    res = dict(i0=i0, i1=stop, floor=floor, t_fit=[float(t_wpe[i0]), float(t_wpe[max(i0, stop - 1)])])
    order = args.order if stop - i0 >= 3 * args.order else 2
    if stop - i0 < 6:
        res.update(verdict="nofit")
        return res, None
    y = a[i0:stop]
    z, c, yfit = matrix_pencil(y, order)
    # dominant oscillating pole: largest amplitude among poles with arg != 0, folded to omega > 0
    osc = np.abs(np.angle(z)) > 1e-6
    k = np.argmax(np.where(osc, np.abs(c), -1.0)) if osc.any() else np.argmax(np.abs(c))
    zk = z[k]
    omega = abs(np.angle(zk)) / dto
    gamma = math.log(abs(zk)) / dto
    rel_res = float(np.linalg.norm(y - yfit) / np.linalg.norm(y))
    grow = env[stop - 1] / env[i0]
    res.update(omega=omega, gamma=gamma, rel_residual=rel_res, envelope_ratio=float(grow),
               verdict="growing" if grow > args.grow else "ok")
    return res, (i0, stop, yfit)


def _json_default(o):
    """numpy scalars and arrays, which json cannot write by itself."""
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, complex):
        return [o.real, o.imag]
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def write_json(path, obj):
    """Write to a temporary file and rename, so a failure never leaves a half-written file."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_json_default)
    os.replace(tmp, path)


def main():
    args = parse()
    cfg = args.cfg or os.path.join(args.run_dir, "run.cfg")
    info = read_info(cfg)
    t, ex = load_series(args.run_dir)
    t_wpe = t * info["wpe"]
    nx = ex.shape[1]
    x = (np.arange(nx) + 0.5) * info["dx"]
    a = 2.0 / nx * ex @ np.exp(-1j * info["k"] * x)
    res, fit = analyse(t_wpe, a, info, args)
    wl = landau_root(info["klde"])
    wm = theta_map(wl, info["wpe_dt"], info["theta"])
    out = dict(info)
    out.update(res)
    out.update(omega_landau=wl.real, gamma_landau=wl.imag, omega_mapped=float(wm.real), gamma_mapped=float(wm.imag),
               run_dir=os.path.abspath(args.run_dir))
    if "omega" in res:
        out.update(d_omega_rel=res["omega"] / wl.real - 1, d_gamma=res["gamma"] - wl.imag,
                   d_omega_rel_mapped=res["omega"] / wm.real - 1, d_gamma_mapped=res["gamma"] - wm.imag)
    prefix = args.out_prefix or os.path.join(args.run_dir, "run")
    write_json(prefix + ".json", out)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 6.5), sharex=True)
    ax1.semilogy(t_wpe, np.abs(a), "k-", lw=1, label="|a(t)|")
    if fit:
        i0, i1, yfit = fit
        ax1.semilogy(t_wpe[i0:i1], np.abs(yfit), "r--", lw=1.2, label="matrix-pencil fit")
    tt = np.linspace(0, t_wpe[-1], 400)
    a0 = np.abs(a[min(res["i0"], len(a) - 1)]) * np.exp(-wl.imag * t_wpe[min(res["i0"], len(a) - 1)])
    ax1.semilogy(tt, a0 * np.exp(wl.imag * tt), "b:", lw=1, label=f"Landau: $\\gamma$ = {wl.imag:.4f}")
    ax1.set_ylabel(r"$|a|$ (V/m)")
    ax1.legend(fontsize=8)
    ax2.plot(t_wpe, a.real, "k-", lw=0.8, label="Re a")
    ax2.plot(t_wpe, a.imag, "0.6", lw=0.8, label="Im a")
    ax2.set_xlabel(r"$\omega_{pe} t$")
    ax2.legend(fontsize=8)
    msg = (f"fit: omega = {res.get('omega', float('nan')):.4f}, gamma = {res.get('gamma', float('nan')):.4f}; "
           f"Landau {wl.real:.4f}, {wl.imag:.4f}; mapped {wm.real:.4f}, {wm.imag:.4f} ({res['verdict']})")
    fig.suptitle(f"dx/$\\lambda_{{De}}$ = {info['dx_lde']:g}, $\\omega_{{pe}}\\Delta t$ = {info['wpe_dt']:g}, "
                 f"$k\\lambda_{{De}}$ = {info['klde']:.3g}, $\\theta$ = {info['theta']:g}\n{msg}", fontsize=9)
    fig.tight_layout()
    fig.savefig(prefix + ".png", dpi=130)
    print(f"{os.path.basename(os.path.abspath(args.run_dir))}: {msg}")


if __name__ == "__main__":
    main()
