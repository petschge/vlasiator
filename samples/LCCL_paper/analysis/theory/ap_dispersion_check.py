"""Check Eq. (ampfactor) of the white paper against the AP update applied step by step.

Model: cold, uniform, unmagnetised plasma; one transverse Fourier mode (E_y, B_z, J_y).
Units with c = eps0 = 1. K = sin(k dx)/dx is the symbol of the centred collocated curl.
"""
import numpy as np


def update_matrix(theta, dt, wp, K):
    """One AP step (Algorithm 1) as a linear map on (E_y, B_z, J_y)."""
    M = np.zeros((3, 3), complex)
    for col, (E, B, J) in enumerate(np.eye(3, dtype=complex)):
        # Eq. (rme) divided by dt^2, as assembled in ap_SolveElectricField.
        # alpha = I without B; translation leaves J unchanged without thermal motion.
        lhs = 1/dt**2 + theta**2*wp**2 + theta**2*K**2
        rhs = E/dt**2 + theta/dt*(-1j*K*B) - theta/dt*J
        Etheta = rhs/lhs
        M[:, col] = [
            (Etheta - E)/theta + E,       # Eq. (ekp1)
            B - dt*1j*K*Etheta,           # Eq. (faraday-theta)
            J + dt*wp**2*Etheta,          # exact cold acceleration over dt with E^{k+theta}
        ]
    return M


def numerical_omega(k, dx, dt, wp, theta=0.5, c=299792458.0):
    """Frequency and damping rate of the AP scheme, Eq. (ampfactor), for overlay on k-omega plots.

    Returns (omega, gamma) in rad/s: omega = |arg g|/dt, gamma = ln|g|/dt <= 0.
    """
    K = np.sin(np.asarray(k)*dx)/dx
    b = dt*np.sqrt(wp**2 + c**2*K**2)
    g = (1 + 1j*b*(1 - theta))/(1 - 1j*b*theta)
    return np.abs(np.angle(g))/dt, np.log(np.abs(g))/dt


def predicted(theta, dt, wp, K):
    b = dt*np.sqrt(wp**2 + K**2)
    return [(1 + 1j*b*(1 - theta))/(1 - 1j*b*theta),
            (1 - 1j*b*(1 - theta))/(1 + 1j*b*theta),
            1.0]


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(2000):
        theta = rng.uniform(0.5, 1.0)
        dt, wp, K = 10**rng.uniform(-2, 2), 10**rng.uniform(-1, 1), 10**rng.uniform(-2, 1)
        g = np.linalg.eigvals(update_matrix(theta, dt, wp, K))
        worst = max(worst, max(min(abs(gi - p) for gi in g) for p in predicted(theta, dt, wp, K)))
    print(f"max |eigenvalue - prediction| over 2000 random cases: {worst:.1e}")

    # K1 run (hydrogen_test1_EMmode.cfg): peak of the branch at k dx = pi/2.
    dx, dt = 0.01, 1.923077e-11
    w, _ = numerical_omega(np.pi/2/dx, dx, dt, 1e9)
    print(f"K1: omega*dt/pi at k*dx = pi/2: {w*dt/np.pi:.4f}")

    for b in (0.1, 1.0, 10.0, 100.0):
        g = predicted(0.5, b, 1.0, 0.0)[0]
        print(f"theta=1/2 b={b:6.1f}: |g|={abs(g):.12f}, omega*dt={np.angle(g):.6f}, 2*atan(b/2)={2*np.arctan(b/2):.6f}")
