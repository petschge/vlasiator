#!/usr/bin/env python3
"""
Discrete dispersion relation of the longitudinal (Langmuir) mode for one step of the LCCL cycle
(Algorithm 1 of the white paper) with the Gauss's-law correction, cold unmagnetised plasma, one
Fourier mode. State (rho, J, E); omega_p = 1, Delta x = 1, eps0 = 1.

  translate theta dt:     rho*    = rho - i k theta dt J
  RME (longitudinal):     E^theta = (E - theta dt J) / (1 + theta^2 b^2),   b = omega_p dt
                          E^{k+1} = E + (E^theta - E) / theta
  Gauss correction:       phi = (rho - i K E) / ((1 + b^2) Kc^2),  E^{k+1} <- E^{k+1} - i K phi
  accelerate dt:          J'      = J + dt E^theta
  translate (1-theta) dt: rho'    = rho* - i k (1 - theta) dt J'

k: exact wavenumber (the semi-Lagrangian translation), K = sin(k dx)/dx (centred divergence and
gradient), Kc^2 = 4 sin^2(k dx/2)/dx^2 (compact Laplacian of the correction).

  python3 longitudinal_gauss_dispersion.py [--theta 0.5 1] [--b 0.005 ... 4] [--cells-per-wavelength 32]
                                           [--symbolic] [--compare results_theta05.csv results_theta1.csv]

Prints the eigenvalues g of the one-step update as omega + i gamma (g = exp(-i (omega + i gamma) dt)).
--symbolic prints the characteristic polynomial for exact derivatives (needs sympy).
--compare prints measured against predicted values for the AP-map tables (k lambda_De <= 0.1,
where the cold model applies; the thermal shift of the kinetic root is applied as a factor).
"""
import argparse
import cmath
import csv
import math

import numpy as np


def step_matrix(b, theta, kdx, gauss=True):
    dt, k = b, kdx
    K = math.sin(kdx)
    Kc2 = 4 * math.sin(kdx / 2) ** 2
    M = np.zeros((3, 3), complex)
    for j in range(3):
        rho, J, E = np.eye(3, dtype=complex)[j]
        rho_s = rho - 1j * k * theta * dt * J
        Eth = (E - theta * dt * J) / (1 + theta**2 * b**2)
        E1 = E + (Eth - E) / theta
        if gauss:
            E1 = E1 - 1j * K * (rho - 1j * K * E) / ((1 + b**2) * Kc2)
        J1 = J + dt * Eth
        rho1 = rho_s - 1j * k * (1 - theta) * dt * J1
        M[:, j] = [rho1, J1, E1]
    return M


def modes(b, theta, kdx, gauss=True):
    """omega + i gamma (units of omega_p) of the three eigenvalues, oscillating pair first."""
    ev = np.linalg.eigvals(step_matrix(b, theta, kdx, gauss))
    w = [1j * cmath.log(z) / b for z in ev]
    return sorted(w, key=lambda x: (-abs(x.real), -x.imag))


def oscillating(b, theta, kdx, gauss=True):
    """The least-damped mode with omega >= 0 (the Langmuir mode, or the slowest real mode)."""
    w = [x for x in modes(b, theta, kdx, gauss) if x.real >= -1e-12]
    return max(w, key=lambda x: x.imag)


def symbolic():
    import sympy as sp
    b, th, g = sp.symbols("b theta g")
    def step(r, J, E):  # r = rho/(i k); exact derivatives
        rs = r - th * b * J
        Eth = (E - th * b * J) / (1 + th**2 * b**2)
        E1 = E + (Eth - E) / th + (r - E) / (1 + b**2)
        J1 = J + b * Eth
        return [rs - (1 - th) * b * J1, J1, E1]
    M = sp.Matrix([[step(*[int(i == j) for i in range(3)])[r] for j in range(3)] for r in range(3)])
    P = sp.simplify((M - g * sp.eye(3)).det() * (1 + b**2) * (1 + th**2 * b**2))
    for tv in (sp.Rational(1, 2), 1):
        print(f"theta = {tv}: {sp.factor(sp.expand(P.subs(th, tv)))} = 0")


def compare(files, kdx):
    for fn in files:
        rows = [r for r in csv.DictReader(open(fn)) if r.get("verdict") == "ok" and float(r["klde"]) <= 0.1]
        print(f"== {fn}: measured / predicted (cold model x thermal factor omega_landau)")
        for r in sorted(rows, key=lambda r: (float(r["wpe_dt"]), float(r["dx_lde"]))):
            b, th = float(r["wpe_dt"]), float(r["theta"])
            p = oscillating(b, th, kdx)
            f = float(r["omega_landau"])
            print(f"  dx {float(r['dx_lde']):7.4f} b {b:5.3f}: omega {float(r['omega']):.5f} / {p.real * f:.5f}   "
                  f"gamma {float(r['gamma']):+.5f} / {p.imag:+.5f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--theta", type=float, nargs="+", default=[0.5, 1.0])
    ap.add_argument("--b", type=float, nargs="+", default=[0.005, 0.05, 0.2, 0.5, 1.0, 2.0, 4.0])
    ap.add_argument("--cells-per-wavelength", type=float, default=32)
    ap.add_argument("--symbolic", action="store_true")
    ap.add_argument("--compare", nargs="*", default=[])
    a = ap.parse_args()
    kdx = 2 * math.pi / a.cells_per_wavelength
    print(f"k dx = {kdx:.5f}, k/K = {kdx / math.sin(kdx):.6f}, cos^2(k dx/2) = {math.cos(kdx / 2)**2:.6f}")
    for th in a.theta:
        print(f"theta = {th}")
        for b in a.b:
            txt = "   ".join(f"{w.real:+.4f}{w.imag:+.4f}i" for w in modes(b, th, kdx))
            nog = oscillating(b, th, kdx, gauss=False)
            print(f"  b = {b:6.3f}: {txt}    (without correction: {nog.real:.4f}{nog.imag:+.4f}i)")
    if a.symbolic:
        symbolic()
    if a.compare:
        compare(a.compare, kdx)


if __name__ == "__main__":
    main()
