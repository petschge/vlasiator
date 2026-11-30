#!/usr/bin/env python3
"""
Cold, magnetised plasma with mobile electrons and ions, one Fourier mode k along x, Vlasiator's exact gyration in
the acceleration and the split translation (charge moves with theta J* + (1 - theta) J^{k+1}). Compares two
predictions of the current J^{k+theta} in the RME:
  matched   the trapezoid (1 - theta) J* + theta J^{k+1} of the exact push        (fieldsolver.matchedCurrent = 1)
  averaged  the time average (1/dt) int J dt over the exact push, whose work dt J.E is the work the push does
and reports, for theta = 1/2 and the parameters of K7:
  - the largest growth per step without and with the Gauss's law correction (Eq. 45 form, weight 1 + dt^2 mu_xx),
  - the energy change of one step relative to the electron work (0 means the field solve accounts for the work),
  - the Gauss's law residual after one step from a consistent state (0 means Ampere's law moves E with the charge).
The trapezoid keeps Gauss's law and leaks energy; the time average keeps energy and breaks Gauss's law, so that
the correction then drives a fast instability at k -> 0. With exact gyration and the split translation the field
solver cannot have both. State: rho, u_e, u_i, E, B; omega_pe = 1, dx = 1, eps0 = 1, n = 1.
"""
import math
import numpy as np
from scipy.linalg import expm


def cross_mat(b):
    bx, by, bz = b
    return np.array([[0, bz, -by], [-bz, 0, bx], [by, -bx, 0]], float)   # M @ a = a x b


def push_ops(qm, B0, dt):
    A = qm * cross_mat(B0)
    N = np.zeros((9, 9)); N[:3, :3] = A * dt; N[:3, 3:6] = np.eye(3) * dt; N[3:6, 6:9] = np.eye(3) * dt
    X = expm(N)
    return X[:3, :3], X[:3, 3:6], X[:3, 6:9]        # u(dt) = R u + Phi a;  int_0^dt u = Phi u + Psi a


def step(wdt, kdx, pred, gauss, theta=0.5, wce=0.2144, mr=1836.0, cdt_dx=5.48):
    dt = wdt; cdx = cdt_dx / wdt
    B0 = wce * np.array([0.0, 1.0, 0.0])            # B0 perpendicular to k
    k = kdx; K = math.sin(kdx); Kc2 = 4 * math.sin(kdx / 2) ** 2
    curl = np.array([[0, 0, 0], [0, 0, -1j * K], [0, 1j * K, 0]]); I3 = np.eye(3)
    sp = [(-1.0, 1.0, -1.0), (1.0 / mr, 1.0 / mr, 1.0)]   # q/m, q^2 n/m, q
    ops = [push_ops(qm, B0, dt) for qm, _, _ in sp]
    M = np.zeros((13, 13), complex)
    for j in range(13):
        s = np.zeros(13, complex); s[j] = 1
        rho, ue, ui, E, Bv = s[0], s[1:4], s[4:7], s[7:10], s[10:13]
        us = [ue, ui]
        Jhat = np.zeros(3, complex); Mm = np.zeros((3, 3))
        for (qm, w, q), (R, Phi, Psi), u in zip(sp, ops, us):
            if pred == "matched":
                Jhat += q * ((1 - theta) * I3 + theta * R) @ u; Mm = Mm + w * theta * Phi
            else:
                Jhat += q * (Phi / dt) @ u;                     Mm = Mm + w * Psi / dt
        lhs = I3 + theta * dt * Mm + cdx**2 * theta**2 * dt**2 * (curl @ curl)
        rhs = E + cdx**2 * theta * dt * (curl @ Bv) - theta * dt * Jhat
        Eth = np.linalg.solve(lhs, rhs); E1 = E + (Eth - E) / theta
        if gauss:
            mu_xx = (Mm / (theta * dt))[0, 0]
            phi = (rho - 1j * K * E[0]) / ((1 + dt**2 * mu_xx) * Kc2)
            E1 = E1 - np.array([1j * K * phi, 0, 0])
        B1 = Bv - dt * (curl @ Eth)
        u1 = [R @ u + Phi @ (qm * Eth) for (qm, _, _), (R, Phi, _), u in zip(sp, ops, us)]
        Jx, Jx1 = -ue[0] + ui[0], -u1[0][0] + u1[1][0]
        rho1 = rho - 1j * k * dt * (theta * Jx + (1 - theta) * Jx1)
        M[:, j] = np.concatenate([[rho1], u1[0], u1[1], E1, B1])
    return M


def report(wdt, pred):
    gmax = {}
    for gauss in (False, True):
        gmax[gauss] = max(max(abs(np.linalg.eigvals(step(wdt, kd, pred, gauss)))) for kd in np.linspace(1e-3, math.pi - 1e-3, 40))
    rng = np.random.default_rng(1)
    s = rng.normal(size=13) + 1j * rng.normal(size=13)
    s1 = step(wdt, 0.3 * math.pi, pred, False) @ s
    en = lambda x, mr=1836.0, cdx=5.48 / wdt: 0.5 * (np.vdot(x[7:10], x[7:10]) + cdx**2 * np.vdot(x[10:13], x[10:13])
                                                      + np.vdot(x[1:4], x[1:4]) + mr * np.vdot(x[4:7], x[4:7])).real
    work = 0.5 * abs((np.vdot(s1[1:4], s1[1:4]) - np.vdot(s[1:4], s[1:4])).real)
    s[0] = 1j * 0.3 * math.pi * s[7]
    s2 = step(wdt, 0.3 * math.pi, pred, False) @ s
    gres = abs(s2[0] - 1j * 0.3 * math.pi * s2[7]) / abs(s2[0])
    print(f"  {pred:9s}: ln|g| per step {math.log(gmax[False]):+.1e} without, {math.log(gmax[True]):+.1e} with the correction;"
          f" energy change / work {(en(s1) - en(s)) / work:+.1e}; Gauss residual after one step {gres:.1e}")


if __name__ == "__main__":
    for wdt in (7.0, 11.6):
        print(f"K7 parameters, theta = 1/2, omega_pe dt = {wdt} (Omega_ce dt = {0.2144 * wdt:.2f}):")
        for pred in ("matched", "averaged"):
            report(wdt, pred)
