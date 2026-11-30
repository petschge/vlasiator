#!/usr/bin/env python3
"""
Modes of one step of the LCCL cycle (Algorithm 1) for a cold, magnetised plasma with mobile electrons
and ions (m_i/m_e = 1836), the Gauss's-law correction, centred derivatives and Vlasiator's exact
gyration, for one Fourier mode k along x. State: rho, u_e, u_i, E, B (13 components); omega_pe = 1,
dx = 1, eps0 = 1.  Used in the white paper to check the lower-hybrid branch of the tier-U K3 run.

  python3 magnetised_modes_ions.py        # theta = 1, B0 perpendicular to k, tier-U parameters
"""
import math
import numpy as np
from scipy.linalg import expm

def cross_mat(b):
    bx, by, bz = b
    return np.array([[0, bz, -by], [-bz, 0, bx], [by, -bx, 0]], float)

def species_ops(qm, B0, theta, dt):
    I3 = np.eye(3)
    eps = qm * theta * dt
    alpha = (I3 + eps * cross_mat(B0) + eps**2 * np.outer(B0, B0)) / (1 + eps**2 * B0 @ B0)
    A = qm * cross_mat(B0)
    aug = np.zeros((6, 6)); aug[:3, :3] = A * dt; aug[:3, 3:] = I3 * dt
    Ea = expm(aug)
    return alpha, Ea[:3, :3], Ea[:3, 3:]

def step_matrix(wdt, theta, cdx, wce, kdx, angle_deg, mr=1836.0, gauss=True, push="exact", ions=True):
    """Cold electrons and (optionally mobile) cold ions, n = 1 each, omega_pe = 1, eps0 = 1, dx = 1.
    State: rho, u_e (3), u_i (3), E (3), B (3)."""
    dt = wdt
    a = math.radians(angle_deg)
    B0 = wce * np.array([math.cos(a), math.sin(a), 0.0])
    k = kdx; K = math.sin(kdx); Kc2 = 4 * math.sin(kdx / 2) ** 2
    curl = np.array([[0, 0, 0], [0, 0, -1j * K], [0, 1j * K, 0]])
    I3 = np.eye(3)
    qe, qi = -1.0, 1.0 / mr                        # q/m; charges -1, +1; mass 1 and mr
    ae, Re, Pe = species_ops(qe, B0, theta, dt)
    ai, Ri, Pi = species_ops(qi, B0, theta, dt)
    wi = 1.0 / mr if ions else 0.0                 # omega_pi^2 weight in mu
    mu = ae + wi * ai
    M = np.zeros((13, 13), complex)
    for j in range(13):
        s = np.zeros(13, complex); s[j] = 1
        rho, ue, ui, E, Bv = s[0], s[1:4], s[4:7], s[7:10], s[10:13]
        if not ions: ui = 0 * ui
        Je, Ji = -ue, ui
        Jx = Je[0] + Ji[0]
        rho_s = rho - 1j * k * theta * dt * Jx
        Jhat = ae @ Je + ai @ Ji
        lhs = I3 + theta**2 * dt**2 * mu + cdx**2 * theta**2 * dt**2 * (curl @ curl)
        rhs = E + cdx**2 * theta * dt * (curl @ Bv) - theta * dt * Jhat
        Eth = np.linalg.solve(lhs, rhs)
        E1 = E + (Eth - E) / theta
        if gauss:
            phi = (rho - 1j * K * E[0]) / ((1 + dt**2 * mu[0, 0].real) * Kc2)
            E1 = E1 - np.array([1j * K * phi, 0, 0])
        B1 = Bv - dt * (curl @ Eth)
        if push == "exact":
            ue1 = Re @ ue + Pe @ (qe * Eth)
            ui1 = Ri @ ui + Pi @ (qi * Eth)
        else:
            uth = ae @ (ue + theta * dt * qe * Eth); ue1 = ue + (uth - ue) / theta
            uth = ai @ (ui + theta * dt * qi * Eth); ui1 = ui + (uth - ui) / theta
        if not ions: ui1 = 0 * ui1
        rho1 = rho_s - 1j * k * (1 - theta) * dt * (-ue1[0] + ui1[0])
        M[:, j] = np.concatenate([[rho1], ue1, ui1, E1, B1])
    return M

def modes_at(wdt, theta, cdx, wce, kdx, angle, **kw):
    ev = np.linalg.eigvals(step_matrix(wdt, theta, cdx, wce, kdx, angle, **kw))
    with np.errstate(all="ignore"):
        w = 1j * np.log(ev) / wdt
    w = w[np.isfinite(w)]
    return sorted(w, key=lambda x: -x.imag)

if __name__ == "__main__":
    lam_dx = 1 / 26.7
    print("tier U K3: theta = 1, B0 perpendicular to k, W_ce = 0.5 w_pe, mobile ions (m_i/m_e = 1836), Gauss on")
    for f in (0.1, 0.2, 0.3, 0.4, 0.5, 0.53, 0.6, 0.7, 0.8, 0.9):
        w = modes_at(4.0, 1.0, 0.75, 0.5, f * math.pi, 90.0)
        top = w[0]
        print(f"  k dx/pi {f:4.2f} (k lD/pi {f*lam_dx:.4f}): most unstable omega {top.real:+.5f} gamma {top.imag:+.2e} w_pe (ln|g| per step {top.imag*4:+.4f})")
    for label, kw in (("static ions", dict(ions=False)), ("implicit push", dict(push="implicit")), ("no Gauss correction", dict(gauss=False))):
        w = modes_at(4.0, 1.0, 0.75, 0.5, 0.53 * math.pi, 90.0, **kw)[0]
        print(f"  k dx/pi 0.53 with {label}: omega {w.real:+.5f} gamma {w.imag:+.2e}")
    wlh = math.sqrt((1/1836) / (1 + 1/0.25) + (0.5/1836)**2 + 0)
    print(f"  cold lower-hybrid estimate: {wlh:.5f} w_pe (period of |E|^2: {math.pi/wlh:.0f} / w_pe)")
