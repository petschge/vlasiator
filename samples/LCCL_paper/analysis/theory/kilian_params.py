"""SI parameters and coarse-run estimates for the Kilian et al. (2017) wave tests.

Defining parameters follow Kilian et al., J. Plasma Phys. 83, 707830101 (2017), Tables 1 and 3-6.
"""
import math
from scipy import constants as k

C, E, ME, EPS0, MU0 = k.c, k.e, k.m_e, k.epsilon_0, k.mu_0

# Assumed electron velocity-mesh extent; sets the Vlasiator translation limit.
VMAX_OVER_VTH = 5.0
# Rotation limit per acceleration substep: default of vlasovsolver.maxSlAccelerationRotation
# (parameters.cpp); the magnetosphere configurations set 22.
MAX_ROT_DEG = 25.0


def derived(w_pe, W_ce, vth_frac, mass_ratio):
    vth = vth_frac * C
    n = w_pe**2 * EPS0 * ME / E**2
    B0 = W_ce * ME / E
    mi = mass_ratio * ME
    return dict(
        n=n, B0=B0, vth=vth,
        T_eV=ME * vth**2 / E,
        lam_D=vth / w_pe,
        d_e=C / w_pe,
        r_e=vth / W_ce,
        d_i=C / w_pe * math.sqrt(mass_ratio),
        # T_i = T_e, so the ion gyroradius scales with sqrt(mass ratio).
        r_i=vth / W_ce * math.sqrt(mass_ratio),
        W_ci=W_ce / mass_ratio,
        vA_over_c=B0 / math.sqrt(MU0 * n * mi) / C,
    )


def coarse_run(p, w_pe, W_ce, dx_over_lamD, T_wpe, L):
    """Cell count, steps and acceleration substeps at the translation limit."""
    dx = dx_over_lamD * p["lam_D"]
    dt_wpe = dx_over_lamD / VMAX_OVER_VTH
    rot_deg = math.degrees(dt_wpe * W_ce / w_pe)
    return dict(dx=dx, cells=L / dx, dt_wpe=dt_wpe, steps=T_wpe / dt_wpe,
                rot_deg=rot_deg, substeps=math.ceil(rot_deg / MAX_ROT_DEG))


def explicit_run(dx, T_wpe, w_pe, L):
    """Lower bound on steps for an explicit 1D Yee solver (Courant c*dt <= dx)."""
    dt_wpe = dx / C * w_pe
    return dict(cells=L / dx, dt_wpe=dt_wpe, steps=T_wpe / dt_wpe)


def show(title, d):
    print(f"\n{title}")
    for key, val in d.items():
        print(f"  {key:10s} {val:.4g}")


if __name__ == "__main__":
    base = derived(1e9, 5e8, 0.05, 1836)
    show("Base set (Tables 1-2)", base)

    # Table 5 lists vth = 0.021c but lambda_D = 0.641 cm; show both readings.
    t7_listed = derived(1e9, 2.144e8, 0.021, 1836)
    show("Test 7, vth = 0.021c as listed", t7_listed)
    vth_from_lamD = 0.641e-2 * 1e9 / C
    print(f"  vth implied by lambda_D = 0.641 cm: {vth_from_lamD:.4f} c")
    t7 = derived(1e9, 2.144e8, vth_from_lamD, 1836)

    t8 = derived(1e9, 5e8, 0.05, 18.36)
    show("Test 8 (Table 6, m_i/m_e = 18.36)", t8)

    # Test 7: Kilian grid 0.454 cm, L = 16384 dx, T = 150 / W_ci.
    L7 = 16384 * 0.454e-2
    T7_wpe = 150 / t7["W_ci"] * 1e9
    show("Test 7 coarse, dx = 20 lambda_D", coarse_run(t7, 1e9, 2.144e8, 20, T7_wpe, L7))
    show("Test 7 explicit at Kilian dx", explicit_run(0.454e-2, T7_wpe, 1e9, L7))

    # Test 8 at the physical mass ratio: keep Kilian's L/d_i and W_ci*T.
    L8_over_di = 16384e-2 / t8["d_i"]
    WciT = 4000 * t8["W_ci"] / 1e9
    full = derived(1e9, 5e8, 0.05, 1836)
    L8 = L8_over_di * full["d_i"]
    T8_wpe = WciT / full["W_ci"] * 1e9
    print(f"\nTest 8 at 1836: L = {L8_over_di:.1f} d_i = {L8:.4g} m, W_ci*T = {WciT:.1f}")
    show("Test 8 @1836 coarse, dx = 20 lambda_D", coarse_run(full, 1e9, 5e8, 20, T8_wpe, L8))
    show("Test 8 @1836 explicit at dx = 1 cm", explicit_run(1e-2, T8_wpe, 1e9, L8))
