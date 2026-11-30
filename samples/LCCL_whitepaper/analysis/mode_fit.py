#!/usr/bin/env python3
"""
Frequency and growth rate of the Fourier modes of a 1D Vlasiator run, mode by mode.

  python3 mode_fit.py RUN_DIR [--var vg_rhoq] [--klde 0.15 0.27] [--tmin 0] [--tmax inf] [--order 6] [--every 1]

Reads RUN_DIR/bulk.*.vlsv (analysator), forms the spatial Fourier coefficients a_m(t) of the chosen
cell-centred quantity (vg_rhoq, or a component of vg_e_vol / vg_b_vol as vg_e_vol:0 etc.), and for every
mode m whose k lambda_De lies in --klde fits a_m(t) = sum_j c_j exp(-i omega_j t) with the matrix-pencil
method over --tmin..--tmax (in 1/omega_pe). Positive Re(omega) with k > 0 propagates in +x. Prints, per
mode, the strongest poles (omega and gamma in omega_pe and in Omega_ci) and their share of the signal,
followed by the power-weighted band average of the strongest pole. The plasma parameters come from the
cfg stored in the files (electron density and temperature, proton mass, B0 from the mean of vg_b_vol).

Use it to tell an ion-acoustic-like band (|omega| of order k c_s), a Langmuir-like one (|omega| near
omega_pe) and a purely growing one (omega near 0) apart, independent of plot ranges and resolution.
"""
import argparse
import sys
import glob
import math
import os
import re

import numpy as np

E, ME, EPS0, KB, MP = 1.602176634e-19, 9.1093837e-31, 8.8541878128e-12, 1.380649e-23, 1.67262192e-27


def parse():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir")
    p.add_argument("--var", default="vg_rhoq", help="cell-centred variable; vectors as name:component, e.g. vg_e_vol:0")
    p.add_argument("--klde", type=float, nargs=2, default=[0.15, 0.27], help="k lambda_De range of the modes to fit")
    p.add_argument("--tmin", type=float, default=0.0, help="start of the fit window, omega_pe t")
    p.add_argument("--tmax", type=float, default=math.inf, help="end of the fit window, omega_pe t")
    p.add_argument("--order", type=int, default=6, help="largest number of poles per mode")
    p.add_argument("--every", type=int, default=1, help="read every N-th file")
    p.add_argument("--show", type=int, default=3, help="poles printed per mode")
    return p.parse_args()


def matrix_pencil(y, dt, order):
    """Poles z_j and amplitudes of y_n = sum_j c_j z_j^n; omega_j = i ln(z_j)/dt."""
    n = len(y)
    L = max(order, n // 3)
    Y = np.array([y[i:i + L + 1] for i in range(n - L)])
    U, s, Vh = np.linalg.svd(Y, full_matrices=False)
    keep = max(1, min(order, int(np.sum(s > s[0] * 1e-6))))
    V = Vh.conj().T[:, :keep]
    V1, V2 = V[:-1, :], V[1:, :]
    z = np.linalg.eigvals(np.linalg.pinv(V1) @ V2)
    Z = np.vander(z, n, increasing=True).T
    c, *_ = np.linalg.lstsq(Z, y, rcond=None)
    omega = 1j * np.log(z) / dt
    resid = np.linalg.norm(Z @ c - y) / max(np.linalg.norm(y), 1e-300)
    return omega, c, resid


def main():
    sys.stdout.reconfigure(line_buffering=True)   # lines reach a redirected log at once, even if the job is killed
    a = parse()
    try:
        import analysator as pt
    except ImportError:
        import pytools as pt
    files = sorted(glob.glob(os.path.join(a.run_dir, "bulk.*.vlsv")))[::a.every]
    if len(files) < 10:
        raise SystemExit(f"{a.run_dir}: only {len(files)} bulk files")
    name, comp = (a.var.split(":") + [None])[:2]
    f0 = pt.vlsvfile.VlsvReader(files[0])
    cfg = f0.get_config()
    get = lambda sec, key: float(cfg[sec][key][0])
    ne = get("electron_Dispersion", "rho"); Te = get("electron_Dispersion", "Temperature")
    mi = get("proton_properties", "mass") * (ME if cfg["proton_properties"].get("mass_units", ["PROTON"])[0].upper() == "ELECTRON" else MP)
    wpe = math.sqrt(ne * E**2 / (EPS0 * ME)); lde = math.sqrt(EPS0 * KB * Te / (ne * E**2))
    xmin, xmax = f0.read_parameter("xmin"), f0.read_parameter("xmax")
    cid = f0.read_variable("cellid"); order = cid.argsort(); nx = len(cid)
    dx = (xmax - xmin) / nx
    B0 = np.linalg.norm(np.mean(f0.read_variable("vg_b_vol"), axis=0)) if f0.check_variable("vg_b_vol") else 0.0
    wci = E * B0 / mi
    print(f"{len(files)} files, {nx} cells, dx = {dx/lde:.3g} lambda_De; omega_pe = {wpe:.4g} rad/s, Omega_ci = {wci/wpe:.4g} omega_pe, "
          f"m_i/m_e = {mi/ME:.4g}")
    t, rows = [], []
    for fn in files:
        f = pt.vlsvfile.VlsvReader(fn)
        tt = f.read_parameter("time") * wpe
        if tt < a.tmin or tt > a.tmax:
            continue
        v = np.asarray(f.read_variable(name))[f.read_variable("cellid").argsort()]
        if comp is not None:
            v = v[:, int(comp)]
        t.append(tt); rows.append(np.fft.fft(v - v.mean()) / nx)
    t = np.array(t); A = np.array(rows)
    dts = np.diff(t)
    if len(t) < 10 or np.ptp(dts) > 1e-6 * dts.mean():
        raise SystemExit("fewer than 10 samples in the window, or uneven output times (remove stale files)")
    dt = dts.mean()
    kk = 2 * math.pi * np.fft.fftfreq(nx, d=dx)            # 1/m
    sel = [m for m in range(nx) if a.klde[0] <= abs(kk[m]) * lde <= a.klde[1]]
    print(f"window omega_pe t = {t[0]:.1f}..{t[-1]:.1f} ({len(t)} samples, dt = {dt:.3g}/omega_pe); "
          f"{len(sel)} modes with {a.klde[0]} <= |k| lambda_De <= {a.klde[1]}")
    print("   m  k lD   |  strongest poles: omega, gamma in omega_pe [omega in Omega_ci] (share)   | resid")
    best = []
    for m in sel:
        om, c, res = matrix_pencil(A[:, m], dt, a.order)
        share = np.abs(c) * np.abs(np.exp(-1j * om * (t[-1] - t[0]))) ** 0  # amplitude at the window start
        idx = np.argsort(-np.abs(c))[:a.show]
        tot = np.sum(np.abs(c))
        txt = "  ".join(f"{om[i].real:+.4f}{om[i].imag:+.4f}i [{om[i].real*wpe/wci if wci else float('nan'):+.2f}] ({np.abs(c[i])/tot:.2f})" for i in idx)
        print(f"{m:5d} {kk[m]*lde:+.3f} | {txt} | {res:.1e}")
        j = idx[0]
        best.append((np.mean(np.abs(A[:, m])**2), abs(om[j].real), om[j].imag))
    if best:
        w = np.array([b[0] for b in best]); wr = np.array([b[1] for b in best]); gi = np.array([b[2] for b in best])
        print(f"band average (power-weighted, strongest pole): |omega| = {np.sum(w*wr)/np.sum(w):.4f} omega_pe"
              + (f" = {np.sum(w*wr)/np.sum(w)*wpe/wci:.2f} Omega_ci" if wci else "")
              + f", gamma = {np.sum(w*gi)/np.sum(w):+.4f} omega_pe")


if __name__ == "__main__":
    main()
