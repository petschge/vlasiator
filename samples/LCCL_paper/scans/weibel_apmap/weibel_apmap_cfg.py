#!/usr/bin/env python3
"""
cfg for one point of the Weibel AP map: the Weibel instability of Liu et al. (2025, Sec. 5.2) with
k d_e = 1.25 and T_y/T_x = 12, one wavelength in a periodic 1D box, kinetic electrons, a heavy
background ion population, 1D3V, run with Vlasiator's LCCL field solver.

  python3 weibel_apmap_cfg.py --vth-c 0.0354 --wpe-dt 0.5 [--out run.cfg] [options]

The point is given by the electron thermal speed along x, v_th,x/c, and omega_pe*dt. The wavelength
always spans --cells-per-wavelength cells, so dx = 2 pi d_e / (1.25 * cells) is fixed in units of d_e,
and the cooler the plasma, the larger dx/lambda_De = (dx/d_e) (c/v_th,x). The growth rate scales with
v_th,y/c (0.272 omega_pe for Liu et al.'s v_th,x = 0.141 c), and so does the largest time step the
translation allows, so the growth stays resolved in time even when omega_pe dt >> 1.

The seed of B_z is --seed and the run stops when the mode should have reached --end-amplitude
(both in units of m_e omega_pe v_th,y / (e c), which scales with the saturation level, about 0.12 in
these units): it lasts (--transient + ln(end/seed)) / gamma, gamma from the kinetic dispersion
relation, and at least --min-steps steps. Stopping well below saturation keeps the magnetic rotation
of the hot v_y population into v_x negligible, so the velocity mesh only needs to hold the initial
Maxwellian: each direction reaches the sparse edge (where f = --minrel of the peak) plus
--margin-blocks blocks (neighbour layer, wall margin, one spare).
Points that would need more than --max-steps steps; points that would need more than --max-steps steps, whose translation Courant
number per sub-step exceeds --max-cfl, or that need more than 256 velocity blocks per dimension
are refused (exit code 2). The parameters are repeated in '# apmap: key = value' header lines for
weibel_apmap_analyze.py.
"""
import argparse
import math
import sys

from scipy.optimize import brentq
from scipy.special import wofz

# Vlasiator's constants (common.h)
Q_E = 1.60217653e-19
M_E = 9.10938188e-31
K_B = 1.3806503e-23
EPS_0 = 8.85418782e-12
C = 299792458.0
WID = 4


def weibel_gamma(kde, vtx_c, tr, K_over_k=1.0):
    """Purely growing root (units of omega_pe) of omega^2 - c^2 K^2 - omega_pe^2 + omega_pe^2 Tr [1 + zeta Z(zeta)] = 0,
    zeta = omega / (sqrt2 k v_th,x): bi-Maxwellian electrons, k along x (cold direction), E along y."""
    def D(g):
        w = 1j * g
        zeta = w / (math.sqrt(2) * kde * vtx_c)
        return (w**2 - (kde * K_over_k)**2 - 1 + tr * (1 + zeta * 1j * math.sqrt(math.pi) * wofz(zeta))).real
    return brentq(D, 1e-12, 2.0)


def parse():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vth-c", type=float, required=True, help="electron thermal speed along x, v_th,x / c")
    p.add_argument("--wpe-dt", type=float, required=True, help="omega_pe * dt")
    p.add_argument("--out", default=None)
    p.add_argument("--kde", type=float, default=1.25, help="k d_e of the seeded mode")
    p.add_argument("--tr", type=float, default=12.0, help="T_y / T_x")
    p.add_argument("--theta", type=float, default=0.5)
    p.add_argument("--gauss", type=int, default=1)
    p.add_argument("--gauss-consistent", type=int, default=0,
                   help="fieldsolver.gaussLawConsistent: 0 = Eq. 45 as written, as for the maps in the white paper; "
                        "1 = the consistent form (the default of builds with patch 0008); -1 = omit the key "
                        "(builds without patches 0002-0008)")
    p.add_argument("--omit-pushcorr-key", action="store_true",
                   help="do not write gaussLawCorrectsPushField = 0 (needed for builds without the push-field patch)")
    p.add_argument("--cells-per-wavelength", type=int, default=32)
    p.add_argument("--dv", type=float, default=0.2, help="velocity cell size in v_th,x (all three directions)")
    p.add_argument("--margin-blocks", type=int, default=3,
                   help="velocity blocks beyond the sparse edge of the Maxwellian in each direction")
    p.add_argument("--minrel", type=float, default=1e-8, help="sparsity threshold relative to the Maxwellian peak")
    p.add_argument("--seed", type=float, default=3e-7,
                   help="seed amplitude of B_z in units of m_e omega_pe v_th,y / (e c) (saturation: about 0.12)")
    p.add_argument("--end-amplitude", type=float, default=3e-3, help="amplitude at which the run stops, same units")
    p.add_argument("--transient", type=float, default=4.0, help="allowance for the initial transient, in 1/gamma")
    p.add_argument("--min-steps", type=int, default=150)
    p.add_argument("--max-steps", type=int, default=20000)
    p.add_argument("--samples-per-efold", type=float, default=10.0)
    p.add_argument("--max-cfl", type=float, default=0.95)
    p.add_argument("--n0", type=float, default=1.0e6)
    return p.parse_args()


def build(a):
    n0 = a.n0
    wpe = math.sqrt(n0 * Q_E**2 / (EPS_0 * M_E))
    de = C / wpe
    vtx = a.vth_c * C
    vty = math.sqrt(a.tr) * vtx
    Tx = M_E * vtx**2 / K_B
    Ty = a.tr * Tx
    lde = vtx / wpe
    k = a.kde / de
    nx = a.cells_per_wavelength
    L = 2 * math.pi / k
    dx = L / nx
    dt = a.wpe_dt / wpe
    gam = weibel_gamma(a.kde, a.vth_c, a.tr)
    gam_K = weibel_gamma(a.kde, a.vth_c, a.tr, K_over_k=math.sin(k * dx) / (k * dx))
    dv = a.dv * vtx
    edge = math.sqrt(2.0 * math.log(1.0 / a.minrel))  # sparse edge of a Maxwellian, in thermal speeds
    nb = lambda vt, d: 2 * math.ceil((edge * vt + a.margin_blocks * WID * d) / (WID * d))
    nbx = nb(vtx, dv)
    nby = nb(vty, dv)
    nbz = nbx
    vxm, vym = nbx * WID * dv / 2, nby * WID * dv / 2
    cfl = max(a.theta, 1 - a.theta) * vxm * dt / dx
    growth_times = a.transient + math.log(a.end_amplitude / a.seed)
    steps = max(a.min_steps, math.ceil(growth_times / (gam * a.wpe_dt)))
    out_every = max(1, int(1.0 / (a.samples_per_efold * gam * a.wpe_dt)))
    steps = out_every * math.ceil(steps / out_every)
    fpeak = n0 * (M_E / (2 * math.pi * K_B)) ** 1.5 / math.sqrt(Tx * Ty * Tx)
    sx = edge * vtx / (WID * dv) + 1
    sy = edge * vty / (WID * dv) + 1
    blocks_est = 4.0 / 3.0 * math.pi * sx * sy * sx
    mem_est_gib = blocks_est * (WID**3 * 8 + 128) * (nx + 6) / 2**30
    # at "set initial state" Vlasiator fills the whole velocity mesh before it applies the sparsity
    # threshold, so the peak is the full mesh of every cell, ghost cells included
    mem_init_gib = (nbx * nby * nbz) * (WID**3 * 8 + 128) * (nx + 6) / 2**30
    b_unit = M_E * wpe * vty / (Q_E * C)
    info = dict(vth_c=a.vth_c, wpe_dt=a.wpe_dt, dx_lde=dx / lde, dx_de=dx / de, kde=a.kde, tr=a.tr, theta=a.theta,
                gauss=a.gauss, cells_per_wavelength=nx, gamma_ref=gam, gamma_ref_K=gam_K, gamma_dt=gam * a.wpe_dt,
                steps=steps, out_every=out_every, wpe_tmax=steps * a.wpe_dt, cfl=cfl, vmax_vth=vxm / vtx,
                growth_times=growth_times, end_amplitude=a.end_amplitude, blocks_per_cell_est=blocks_est,
                mesh_mem_gib_est=mem_est_gib, init_mem_gib_est=mem_init_gib,
                nbx=nbx, nby=nby, nbz=nbz, dv_vth=a.dv, seed=a.seed, wpe=wpe, de=de, lde=lde, dx=dx, dt=dt, k=k,
                b_unit=b_unit)
    header = "# Weibel AP map point (generated by weibel_apmap_cfg.py).\n"
    header += "".join(f"# apmap: {key} = {val}\n" for key, val in info.items())
    pushcorr = "" if a.omit_pushcorr_key else (
        "# Explicitly off: builds with the push-field patch would otherwise turn it on.\n"
        "gaussLawCorrectsPushField = 0\n")
    vti = vtx / math.sqrt(1e5)
    nbi = nb(vti, 0.4 * vti)
    vim = nbi * WID * 0.4 * vti / 2
    consistent = "" if a.gauss_consistent < 0 else f"gaussLawConsistent = {a.gauss_consistent}\n"
    cfg = header + f"""
dynamic_timestep = 0
project = MultiPeak
ParticlePopulations = electron
ParticlePopulations = ion
propagate_field = 1
propagate_vlasov_translation = 1
propagate_vlasov_acceleration = 1

[io]
diagnostic_write_interval = {max(50, steps // 40)}
write_initial_state = 1
system_write_t_interval = {out_every * dt:.12e}
system_write_file_name = bulk
system_write_distribution_stride = 0
system_write_distribution_xline_stride = 0
system_write_distribution_yline_stride = 0
system_write_distribution_zline_stride = 0

[gridbuilder]
x_length = {nx}
y_length = 1
z_length = 1
x_min = 0.0
x_max = {L:.12e}
y_min = 0.0
y_max = {dx:.12e}
z_min = 0.0
z_max = {dx:.12e}
dt = {dt:.12e}
t_max = {steps * dt * (1 + 1e-9):.12e}

[bailout]
min_dt = {dt / 10:.6e}
velocity_space_wall_block_margin = 1

[boundaries]
periodic_x = yes
periodic_y = yes
periodic_z = yes

[variables]
output = fg_b
output = fg_e
output = vg_b_vol
output = vg_e_vol
output = populations_vg_rho
diagnostic = populations_vg_blocks

[fieldsolver]
method = LCCL
theta = {a.theta}
enforceGaussLaw = {a.gauss}
{consistent}{pushcorr}
[MultiPeak]
Bx = 0.0
By = 0.0
Bz = 0.0
dBx = 0.0
dBy = 0.0
dBz = {a.seed * b_unit:.12e}
lambda = {L:.12e}
magXPertAbsAmp = 0.0
magYPertAbsAmp = 0.0
magZPertAbsAmp = 0.0
densityModel = uniform

[electron_properties]
mass = 1
mass_units = ELECTRON
charge = -1

[electron_vspace]
vx_min = {-vxm:.12e}
vx_max = {vxm:.12e}
vy_min = {-vym:.12e}
vy_max = {vym:.12e}
vz_min = {-vxm:.12e}
vz_max = {vxm:.12e}
vx_length = {nbx}
vy_length = {nby}
vz_length = {nbz}

[electron_sparse]
minValue = {a.minrel * fpeak:.6e}

[electron_MultiPeak]
n = 1
Vx = 0.0
Vy = 0.0
Vz = 0.0
Tx = {Tx:.9e}
Ty = {Ty:.9e}
Tz = {Tx:.9e}
rho = {n0:.6e}
rhoPertAbsAmp = 0.0

[ion_properties]
mass = 1.0e5
mass_units = ELECTRON
charge = 1

[ion_vspace]
vx_min = {-vim:.12e}
vx_max = {vim:.12e}
vy_min = {-vim:.12e}
vy_max = {vim:.12e}
vz_min = {-vim:.12e}
vz_max = {vim:.12e}
vx_length = {nbi}
vy_length = {nbi}
vz_length = {nbi}

[ion_sparse]
minValue = {a.minrel * n0 * (1e5 * M_E / (2 * math.pi * K_B * Tx)) ** 1.5:.6e}

[ion_MultiPeak]
n = 1
Vx = 0.0
Vy = 0.0
Vz = 0.0
Tx = {Tx:.9e}
Ty = {Tx:.9e}
Tz = {Tx:.9e}
rho = {n0:.6e}
rhoPertAbsAmp = 0.0
"""
    return cfg, info


def main():
    a = parse()
    cfg, info = build(a)
    print(f"vth_x/c = {a.vth_c:g}, omega_pe dt = {a.wpe_dt:g}: dx = {info['dx_lde']:.3g} lambda_De = {info['dx_de']:.3g} d_e, "
          f"gamma = {info['gamma_ref']:.4g} omega_pe (gamma dt = {info['gamma_dt']:.3g}), {info['steps']} steps "
          f"(omega_pe t = {info['wpe_tmax']:.4g}), output every {info['out_every']}, CFL {info['cfl']:.2f}, "
          f"blocks {info['nbx']} x {info['nby']} x {info['nbz']} (about {info['blocks_per_cell_est']:.0f} populated per cell, "
          f"{info['mesh_mem_gib_est']:.2f} GiB for the electron mesh; about {info['init_mem_gib_est']:.2f} GiB while the "
          f"initial state is set up, so request at least {max(2, math.ceil(2 * info['init_mem_gib_est'] + 1))} GiB)")
    why = []
    if info["cfl"] > a.max_cfl:
        why.append(f"translation CFL {info['cfl']:.2f} > {a.max_cfl}")
    if info["steps"] > a.max_steps:
        why.append(f"{info['steps']} steps > {a.max_steps}")
    if max(info["nbx"], info["nby"]) > 256:
        why.append("more than 256 velocity blocks per dimension")
    if why:
        print("refused: " + "; ".join(why), file=sys.stderr)
        sys.exit(2)
    out = a.out or f"weibel_v{a.vth_c:g}_w{a.wpe_dt:g}.cfg"
    open(out, "w").write(cfg)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
