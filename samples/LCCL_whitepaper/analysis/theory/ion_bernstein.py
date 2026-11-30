#!/usr/bin/env python3
"""
Ion Bernstein modes for propagation exactly perpendicular to B0, electrostatic, both species kinetic (Maxwellian):

    eps(k, w) = 1 + sum_s 2/(k lambda_Ds)^2 sum_{n>=1} n^2 W_s^2 Gamma_n(b_s) / (n^2 W_s^2 - w^2) = 0,
    Gamma_n(b) = exp(-b) I_n(b),  b_s = (k r_s)^2,  r_s = v_th,s / W_s,  v_th,s^2 = k_B T_s / m_s.

For w << W_ce the electron sum reduces to their polarisation, ~ w_pe^2/W_ce^2, but it is kept in full. Between two
ion harmonics, n W_ci < w < (n+1) W_ci, eps runs from -inf to +inf, so every interval holds exactly one root, which is
found by bisection. Prints the roots for the K7 parameters (or the ones given) on a grid of k r_i, and with --out
writes them as CSV (columns k r_i, then one column per band, in units of W_ci) for overlaying on a k-omega plot.

  python3 ion_bernstein.py [--bands 8] [--kmax 10.5] [--nk 200] [--out ibw_k7.csv]
"""
import argparse
import math
import numpy as np
from scipy.special import ive

KB, QE, ME, MP, EPS0 = 1.380649e-23, 1.602176634e-19, 9.1093837015e-31, 1.67262192369e-27, 8.8541878128e-12


def eps(w, k, sp, nmax):
    total = 1.0
    for (n0, T, m, q, B) in sp:
        W = abs(q)*B/m
        lD2 = EPS0*KB*T/(n0*q*q)
        r2 = KB*T/m/W**2
        b = k*k*r2
        n = np.arange(1, nmax + 1)
        total += 2.0/(k*k*lD2)*np.sum(n**2*W**2*ive(n, b)/(n**2*W**2 - w*w))
    return total


def band_root(k, band, sp, Wci, nmax, tol=1e-12):
    lo, hi = band*Wci*(1 + 1e-12), (band + 1)*Wci*(1 - 1e-12)
    flo, fhi = eps(lo, k, sp, nmax), eps(hi, k, sp, nmax)
    if not (flo < 0 < fhi):
        return math.nan
    for _ in range(200):
        mid = 0.5*(lo + hi)
        if eps(mid, k, sp, nmax) < 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol*Wci:
            break
    return 0.5*(lo + hi)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=float, default=3.142078e14, help="density of both species [m^-3]")
    p.add_argument("--T", type=float, default=2.715655e6, help="temperature of both species [K]")
    p.add_argument("--B", type=float, default=1.218999e-3, help="B0 [T]")
    p.add_argument("--mime", type=float, default=1836.15267343, help="m_i/m_e")
    p.add_argument("--bands", type=int, default=8)
    p.add_argument("--kmax", type=float, default=10.5, help="largest k r_i")
    p.add_argument("--nk", type=int, default=100)
    p.add_argument("--out")
    a = p.parse_args()
    mi = a.mime*ME
    sp = [(a.n, a.T, mi, QE, a.B), (a.n, a.T, ME, -QE, a.B)]
    Wci = QE*a.B/mi
    ri = math.sqrt(KB*a.T/mi)/Wci
    nmax = int(max(40, 4*a.kmax**2 + 20))
    ks = np.linspace(a.kmax/a.nk, a.kmax, a.nk)
    roots = np.array([[band_root(kr/ri, n, sp, Wci, nmax)/Wci for n in range(1, a.bands + 1)] for kr in ks])
    wpe = math.sqrt(a.n*QE**2/(EPS0*ME)); wpi = math.sqrt(a.n*QE**2/(EPS0*mi)); Wce = QE*a.B/ME
    print(f"W_ci = {Wci:.4e} rad/s, r_i = {ri:.4f} m, w_pi/W_ci = {wpi/Wci:.1f}, w_pe^2/W_ce^2 = {(wpe/Wce)**2:.2f}")
    show = [i for i in range(len(ks)) if abs(ks[i] - round(ks[i])) < 0.5*(ks[1] - ks[0]) or i == 0]
    print("  k r_i  " + "  ".join(f"band {n}" for n in range(1, a.bands + 1)))
    for i in show:
        print(f"  {ks[i]:5.2f}  " + "  ".join(f"{x:6.4f}" for x in roots[i]))
    if a.out:
        np.savetxt(a.out, np.column_stack([ks, roots]), delimiter=",",
                   header="k r_i," + ",".join(f"band{n} [W_ci]" for n in range(1, a.bands + 1)))
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
