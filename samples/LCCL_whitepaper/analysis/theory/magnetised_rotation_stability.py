#!/usr/bin/env python3
"""
Amplification factors of one step of the LCCL cycle (Algorithm 1 of the white paper) for a cold,
magnetised electron plasma with static ions and one Fourier mode k along x. State: electron velocity u,
E and B (9 components); omega_pe = 1, dx = 1, eps0 = 1, q/m = -1.

The RME predicts the current at t^{k+theta} with the implicit push of Eq. (alpha),
u^{k+theta} = alpha (u^k + theta dt q/m E^{k+theta}). Vlasiator's acceleration, however, solves the
Lorentz force over dt exactly (rotation by Omega_ce dt about B in the E x B frame). The script compares
  exact     Vlasiator: RME with alpha, exact push                      (default)
  implicit  RME with alpha, theta-implicit push consistent with alpha (Liu et al.'s assumption)
  matched   RME with the current the exact push actually produces, J^{k+theta} = (1-theta) J^k + theta J^{k+1}
and prints the largest ln|g| per step over 0 < k dx < pi.

  python3 magnetised_rotation_stability.py [--theta 0.5 1] [--wce 0.5] [--cdx 0.75] [--angle 0 90]
                                            [--wdt 0.25 0.5 1 2 4 8] [--push exact implicit matched]

--cdx is c/(dx omega_pe) = (c dt/dx)/(omega_pe dt); the growth found here sits at k -> 0, where it does not matter.
"""
import argparse
import math

import numpy as np
from scipy.linalg import expm


def cross_mat(b):
    bx, by, bz = b
    return np.array([[0, bz, -by], [-bz, 0, bx], [by, -bx, 0]], float)   # M @ a = a x b


def step_matrix(wdt, theta, cdx, wce, kdx, angle_deg, push):
    dt, qm = wdt, -1.0
    a = math.radians(angle_deg)
    B0 = wce * np.array([math.cos(a), math.sin(a), 0.0])
    K = math.sin(kdx)
    curl = np.array([[0, 0, 0], [0, 0, -1j * K], [0, 1j * K, 0]])
    I3 = np.eye(3)
    eps = qm * theta * dt
    alpha = (I3 + eps * cross_mat(B0) + eps**2 * np.outer(B0, B0)) / (1 + eps**2 * B0 @ B0)
    A = qm * cross_mat(B0)
    aug = np.zeros((6, 6)); aug[:3, :3] = A * dt; aug[:3, 3:] = I3 * dt
    Ea = expm(aug)
    R, Phi = Ea[:3, :3], Ea[:3, 3:]                 # exact: u(dt) = R u + Phi (q/m) E
    M = np.zeros((9, 9), complex)
    for j in range(9):
        s = np.zeros(9, complex); s[j] = 1
        u, E, Bv = s[0:3], s[3:6], s[6:9]
        if push == "matched":
            Jhat = -((1 - theta) * I3 + theta * R) @ u
            Mu = -theta * qm * Phi
            lhs = I3 + theta * dt * Mu + cdx**2 * theta**2 * dt**2 * (curl @ curl)
            rhs = E + cdx**2 * theta * dt * (curl @ Bv) - theta * dt * Jhat
        else:                                         # J = -u, mu = alpha (Eq. jhat-mu)
            lhs = I3 + theta**2 * dt**2 * alpha + cdx**2 * theta**2 * dt**2 * (curl @ curl)
            rhs = E + cdx**2 * theta * dt * (curl @ Bv) - theta * dt * (alpha @ (-u))
        Eth = np.linalg.solve(lhs, rhs)
        E1 = E + (Eth - E) / theta
        B1 = Bv - dt * (curl @ Eth)
        if push == "implicit":
            uth = alpha @ (u + theta * dt * qm * Eth)
            u1 = u + (uth - u) / theta
        else:
            u1 = R @ u + Phi @ (qm * Eth)
        M[:, j] = np.concatenate([u1, E1, B1])
    return M


def max_growth(wdt, theta, cdx, wce, angle, push, nk=60):
    best = (-1.0, 0.0)
    for kdx in np.linspace(1e-3, math.pi - 1e-3, nk):
        g = max(abs(np.linalg.eigvals(step_matrix(wdt, theta, cdx, wce, kdx, angle, push))))
        if g > best[0]:
            best = (g, kdx)
    return math.log(best[0]), best[1]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--theta", type=float, nargs="+", default=[0.5, 1.0])
    p.add_argument("--wce", type=float, default=0.5, help="Omega_ce / omega_pe")
    p.add_argument("--cdx", type=float, default=0.75)
    p.add_argument("--angle", type=float, nargs="+", default=[0.0, 90.0], help="angle of B0 to k, degrees")
    p.add_argument("--wdt", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
    p.add_argument("--push", nargs="+", default=["exact", "implicit", "matched"])
    a = p.parse_args()
    for push in a.push:
        for th in a.theta:
            for ang in a.angle:
                for w in a.wdt:
                    g, k = max_growth(w, th, a.cdx, a.wce, ang, push)
                    print(f"{push:8s} theta {th:4} B0 at {ang:3.0f} deg  w_pe dt {w:5}  W_ce dt {a.wce * w:5.2f}: "
                          f"max ln|g| = {g:+.2e} per step at k dx/pi = {k / math.pi:.3f}")


if __name__ == "__main__":
    main()
