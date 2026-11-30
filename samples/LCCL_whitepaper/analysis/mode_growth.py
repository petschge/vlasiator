#!/usr/bin/env python3
"""
Which spatial Fourier modes of E grow in a 1D run, and how fast.

Reads RUN_DIR/bulk.*.vlsv (analysator), takes the cell-centred field vg_e_vol, and for every component
and every wavenumber m (k = 2 pi m / L, m = 0 is the uniform part) forms the amplitude |E_m(t)|. To be
independent of the frequency (and of aliasing by the output cadence), the growth is measured on the
running rms of |E_m| over --window outputs: a straight-line fit of its logarithm over --tmin..--tmax.
Prints the fastest-growing modes of each component, the uniform (m = 0) part separately, and which modes
carry the field at the end.

  python3 mode_growth.py RUN_DIR [--tmin T0] [--tmax T1] [--window 50] [--every 1] [--wpe W] [--wci W]

--wpe and --wci (rad/s) only add the rates in those units. For the K7 run: --wpe 1.0e9 --wci 1.1675e5.
"""
import argparse
import sys
import glob
import os
import numpy as np


def load(run_dir, every):
    import analysator
    files = sorted(glob.glob(os.path.join(run_dir, "bulk.*.vlsv")))[::every]
    if not files:
        raise SystemExit(f"no bulk files in {run_dir}")
    t, E = [], []
    for fn in files:
        f = analysator.vlsvfile.VlsvReader(fn)
        cid = f.read_variable("cellid")
        e = np.asarray(f.read_variable("vg_e_vol"))[np.argsort(cid)]
        t.append(float(f.read_parameter("time")))
        E.append(e.reshape(-1, 3))
    return np.array(t), np.array(E)          # E[time, x, component]


def analyse(t, E, tmin, tmax, window):
    """Growth rate (1/s) of the running rms of |E_m| for every component and mode, and final amplitudes."""
    nt, nx, _ = E.shape
    A = np.abs(np.fft.rfft(E, axis=1))/nx     # [time, m, component]
    w = max(1, min(window, nt))
    kern = np.ones(w)/w
    sel = (t >= tmin) & (t <= tmax)
    rates = np.zeros(A.shape[1:])
    for m in range(A.shape[1]):
        for c in range(3):
            rms = np.sqrt(np.convolve(A[:, m, c]**2, kern, mode="same"))
            ok = sel & (rms > 0)
            ok[:w//2] = False
            ok[nt - w//2:] = False
            if ok.sum() >= 3:
                rates[m, c] = np.polyfit(t[ok], np.log(rms[ok]), 1)[0]
    return A, rates


def main():
    sys.stdout.reconfigure(line_buffering=True)   # lines reach a redirected log at once, even if the job is killed
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir")
    p.add_argument("--tmin", type=float, default=0.0, help="start of the fit window [s]")
    p.add_argument("--tmax", type=float, default=np.inf, help="end of the fit window [s]")
    p.add_argument("--window", type=int, default=50, help="outputs in the running rms")
    p.add_argument("--every", type=int, default=1, help="read every N-th file")
    p.add_argument("--wpe", type=float, help="omega_pe [rad/s], to print rates in omega_pe")
    p.add_argument("--wci", type=float, help="Omega_ci [rad/s], to print rates in Omega_ci")
    p.add_argument("--show", type=int, default=8, help="modes listed per component")
    a = p.parse_args()
    t, E = load(a.run_dir, a.every)
    report(t, E, a)


def report(t, E, a):
    A, rates = analyse(t, E, a.tmin, a.tmax, a.window)
    nx = E.shape[1]
    def unit(r):
        s = f"{r:+.3e} /s"
        if a.wpe: s += f"  {r/a.wpe:+.2e} w_pe"
        if a.wci: s += f"  {r/a.wci:+.3f} W_ci"
        return s
    print(f"{len(t)} outputs, t = {t[0]:.4e} .. {t[-1]:.4e} s, {nx} cells; fit window "
          f"{max(a.tmin, t[0]):.4e} .. {min(a.tmax, t[-1]):.4e} s")
    for c, name in enumerate("xyz"):
        end = A[-1, :, c]
        share = end**2/np.sum(end**2) if np.sum(end**2) > 0 else end*0
        print(f"\nE_{name}: max|E_{name}| at the end {np.max(np.abs(E[-1, :, c])):.3e} V/m; "
              f"uniform part (m = 0): {A[-1, 0, c]:.3e} V/m, growth {unit(rates[0, c])}")
        order = np.argsort(rates[1:, c])[::-1][:a.show] + 1
        print(f"  fastest-growing modes:  m   k dx/pi   growth                          share of the final power")
        for m in order:
            print(f"                      {m:5d}  {2*m/nx:7.4f}   {unit(rates[m, c]):34s}  {share[m]:.3f}")
        top = np.argsort(share)[::-1][:3]
        print("  modes carrying the final field: " + ", ".join(f"m={m} (k dx/pi {2*m/nx:.3f}, {share[m]:.2f})" for m in top))


if __name__ == "__main__":
    main()
