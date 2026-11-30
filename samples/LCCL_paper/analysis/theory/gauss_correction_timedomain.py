#!/usr/bin/env python3
"""
Time-domain check of Gauss's-law corrections for the LCCL cycle on a periodic 1D cold plasma
(omega_pe = 1, dx = 1, eps0 = 1; static ions). The translation moves charge with the exact
wavenumber (as Vlasiator's finite-volume remap does for well-resolved modes), the field operators
are those of the solver. Compares
  none        no correction
  eq45        Eq. 45 as written: centred divergence and gradient, compact Laplacian
  consistent  fieldsolver.gaussLawConsistent (patches 0002 + 0003): divergence K Q(delta^2) with n = 7
              series terms, residual filtered with m = 12 binomial passes, centred gradient and compact
              Laplacian as in Eq. 45
and prints the growth rate of the field-plus-current energy from noise, and the Gauss residual left
by a charge error that is added every step (as from losses at the sparsity threshold).

  python3 gauss_correction_timedomain.py
"""
import math
import numpy as np
C = [1.0, 2/3, 8/15, 16/35, 128/315, 256/693, 1024/3003, 2048/6435]
def d2(f): return np.roll(f, -1) - 2*f + np.roll(f, 1)
def centred(f): return (np.roll(f, -1) - np.roll(f, 1))/2
def series_D(f, n):
    q = f.copy(); t = f.copy()
    for j in range(1, n):
        t = -0.25*d2(t); q = q + C[j]*t
    return centred(q)
def binom(f, m):
    for _ in range(m): f = 0.25*(np.roll(f, 1) + 2*f + np.roll(f, -1))
    return f
def run(mode, b, th, N=64, steps=4000, n=7, m=12, seed=1):
    rng = np.random.default_rng(seed)
    k = 2*np.pi*np.fft.fftfreq(N)                       # dx = 1
    Kc2 = 4*np.sin(k/2)**2; Kc2[0] = 1.0
    rho = 1e-6*rng.normal(size=N); rho -= rho.mean()
    J = np.zeros(N); E = np.real(np.fft.ifft(np.where(k != 0, np.fft.fft(rho)/(1j*np.where(k != 0, k, 1)), 0)))  # consistent start
    dt = b
    def div_trans(J): return np.real(np.fft.ifft(1j*k*np.fft.fft(J)))   # translation: exact k
    def solve(r):                                                          # compact Laplacian with the AP factor
        rh = np.fft.fft(r); rh[0] = 0
        return np.real(np.fft.ifft(rh/((1 + b*b)*Kc2)))
    W0 = None
    for s in range(steps):
        rho_s = rho - th*dt*div_trans(J)
        Eth = (E - th*dt*J)/(1 + th*th*b*b)
        E1 = E + (Eth - E)/th
        if mode == "eq45":
            phi = solve(rho - centred(E)); E1 = E1 - centred(phi)
        elif mode == "consistent":
            phi = solve(binom(rho - series_D(E, n), m)); E1 = E1 - centred(phi)
        J1 = J + dt*Eth
        rho1 = rho_s - (1 - th)*dt*div_trans(J1)
        rho, J, E = rho1, J1, E1
        W = np.sum(E**2) + np.sum(J**2)
        if W0 is None: W0 = W
    return math.log(max(W, 1e-300)/W0)/(2*steps*dt) if np.isfinite(W) else float("inf")


def source_test(mode, b=0.25, th=0.5, N=64, steps=4000, n=7, m=12):
    k = 2*np.pi*np.fft.fftfreq(N); Kc2 = 4*np.sin(k/2)**2; Kc2[0] = 1.0
    x = np.arange(N)
    src = 1e-6*np.cos(2*np.pi*x/N)
    rho = np.zeros(N); J = np.zeros(N); E = np.zeros(N); dt = b
    def div_trans(J): return np.real(np.fft.ifft(1j*k*np.fft.fft(J)))
    def solve(r):
        rh = np.fft.fft(r); rh[0] = 0
        return np.real(np.fft.ifft(rh/((1 + b*b)*Kc2)))
    for s in range(steps):
        rho_s = rho - th*dt*div_trans(J)
        Eth = (E - th*dt*J)/(1 + th*th*b*b); E1 = E + (Eth - E)/th
        if mode == "consistent":
            phi = solve(binom(rho - series_D(E, n), m)); E1 = E1 - centred(phi)
        J1 = J + dt*Eth
        rho1 = rho_s - (1 - th)*dt*div_trans(J1) + src
        rho, J, E = rho1, J1, E1
    r = rho - np.real(np.fft.ifft(1j*k*np.fft.fft(E)))
    return abs(np.fft.fft(r)[1])/N, steps*1e-6/2


if __name__ == "__main__":
    np.seterr(over="ignore", invalid="ignore")
    for b, th, name in ((0.25, 0.5, "K8a-like"), (0.32, 1.0, "POS medium fine"), (0.5, 0.5, "Landau map"), (0.05, 0.5, "short step"), (2.0, 0.5, "AP"), (0.8, 1.0, "POS high dt/8")):
        r = {m: run(m, b, th) for m in ("none", "eq45", "consistent")}
        print(f"{name:16s} (w_pe dt {b}, theta {th}): growth (omega_pe) no correction {r['none']:+.2e}, Eq. 45 {r['eq45']:+.2e}, consistent {r['consistent']:+.2e}")
    for mode in ("none", "consistent"):
        r, injected = source_test(mode)
        print(f"charge source, {mode:10s}: residual at the source wavelength {r:.2e} (injected {injected:.1e})")
