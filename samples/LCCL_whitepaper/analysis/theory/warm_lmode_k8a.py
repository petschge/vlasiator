#!/usr/bin/env python3
"""
Kinetic (warm) dispersion relation of the parallel L mode for K8a (Kilian et al. 2017, test 8 with
m_i/m_e = 18.36): omega_pe = 1, c = 1, Omega_ce = 0.5, v_th,e = 0.05 c, T_i = T_e. Solves
    omega^2 - c^2 k^2 + sum_s omega_ps^2 omega Z(zeta_s) / (sqrt2 k v_s) = 0,
    zeta_s = (omega - Omega_s) / (sqrt2 k v_s),  Omega_s signed (negative for electrons),
for complex omega at real k by Newton iteration from the cold root, and prints cold and warm roots
in units of Omega_ci against k d_i / pi.

  python3 warm_lmode_k8a.py
"""
import math
import numpy as np
from scipy.special import wofz
from scipy.optimize import brentq

MR, WCE, VE = 18.36, 0.5, 0.05
WPI2 = 1.0/MR
WCI = WCE/MR
VI = VE/math.sqrt(MR)
DI = 1.0/math.sqrt(WPI2)
SPECIES = [(1.0, -WCE, VE), (WPI2, WCI, VI)]   # (omega_ps^2, signed Omega_s, v_th = sqrt(kT/m))


def Z(z):
    return 1j*math.sqrt(math.pi)*wofz(z)


def D(w, k):
    s = w*w - k*k
    for wp2, om, v in SPECIES:
        a = math.sqrt(2.0)*k*v
        s += wp2*w*Z((w - om)/a)/a
    return s


def cold_root(k):
    f = lambda w: w*w - k*k - sum(wp2*w/(w - om) for wp2, om, v in SPECIES)
    return brentq(f, 1e-9, WCI*(1 - 1e-12))


def warm_root(k, w0):
    w = complex(w0, -1e-6)
    for _ in range(100):
        h = 1e-7*max(abs(w), 1e-6)
        dw = -D(w, k)/((D(w + h, k) - D(w - h, k))/(2*h))
        w += dw
        if abs(dw) < 1e-13:
            break
    return w


if __name__ == "__main__":
    print(" k d_i/pi | cold L / W_ci | warm L: Re, Im / W_ci")
    for kv in np.arange(0.1, 0.75, 0.1):
        k = kv*math.pi/DI
        wc = cold_root(k)
        ww = warm_root(k, wc)
        print(f"   {kv:3.1f}    |    {wc/WCI:.3f}      |   {ww.real/WCI:.3f}  {ww.imag/WCI:+.4f}")
