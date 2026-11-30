#!/usr/bin/env python3
"""
cfg for one point of the AP/Gauss-correction stability map: a uniform, periodic
1D plasma (kinetic ions and electrons) drifting along B, run with Vlasiator's
AP field solver (petschge/vlasiator LCCL with method = LCCL, or ES_FS with --method AP;
DISTRIBUTION_FP_PRECISION=DPF; with ipshock_common_velocity.patch: the plasma is set up
through IPShock with identical up- and downstream states).

  python3 stability_cfg.py --dx-lde 32 --wpe-dt 1.0 [--out run.cfg] [options]

The point is given by dx/lambda_De and omega_pe*dt (upstream values). The box is
at least --min-cells cells and at least --min-length-de electron inertial
lengths long; the run lasts long enough that a growth rate of --gamma-min
omega_pe would show --n-efold e-folds, and at least --min-steps steps.
Points whose translation CFL per AP sub-step exceeds --max-cfl are refused
(exit code 2), because Vlasiator's translation moves mass by at most one cell.

The parameters are repeated in '# stability: key = value' header lines, which
stability_analyze.py reads.
"""
import argparse
import math
import sys

C = 299792458.0
EPS0 = 8.85418782e-12
MU0 = 1.25663706e-6
KB = 1.3806503e-23
QE = 1.60217653e-19
MP = 1.67262158e-27
WID = 4  # velocity block width


def parse():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dx-lde", type=float, required=True, help="cell size in upstream electron Debye lengths")
    p.add_argument("--wpe-dt", type=float, required=True, help="omega_pe * dt")
    p.add_argument("--out", default=None, help="cfg file (default: stab_x<dx>_w<wdt>.cfg)")
    p.add_argument("--c-va", type=float, default=360.0, help="c / v_A")
    p.add_argument("--mr", type=float, default=25.0, help="m_i / m_e")
    p.add_argument("--beta-e", type=float, default=0.5)
    p.add_argument("--beta-i", type=float, default=0.5)
    p.add_argument("--theta-bn", type=float, default=30.0, help="angle of B to x, deg (0 < theta < 90)")
    p.add_argument("--drift-va", type=float, default=6.93, help="drift along B in v_A (6.93: HT-frame upstream of the MA=6 shock)")
    p.add_argument("--theta", type=float, default=0.55, help="AP implicitness")
    p.add_argument("--gauss", type=int, default=1, help="fieldsolver.enforceGaussLaw")
    p.add_argument("--gauss-consistent", type=int, default=0,
                   help="fieldsolver.gaussLawConsistent: 0 = Eq. 45 as written, as for the maps in the white paper; "
                        "1 = the consistent form (the default of builds with patch 0008); -1 = omit the key "
                        "(builds without patches 0002-0008)")
    p.add_argument("--method", default="LCCL", choices=["LCCL", "AP"],
                   help="fieldsolver.method: LCCL on the LCCL branch, AP on ES_FS")
    p.add_argument("--pushcorr", type=int, default=0,
                   help="1: write fieldsolver.gaussLawCorrectsPushField = 1 (needs the uncommitted push-field patch); "
                        "0: omit the key, so the push field is not corrected")
    p.add_argument("--filter", type=int, default=0, help="Shapiro filter order (0: off)")
    p.add_argument("--min-cells", type=int, default=64)
    p.add_argument("--min-length-de", type=float, default=1.0)
    p.add_argument("--gamma-min", type=float, default=0.01, help="smallest growth rate (omega_pe) to resolve")
    p.add_argument("--n-efold", type=float, default=8.0, help="e-folds that rate must show")
    p.add_argument("--min-steps", type=int, default=1000)
    p.add_argument("--dve", type=float, default=0.4, help="electron dv in upstream v_te")
    p.add_argument("--dvi", type=float, default=1.0, help="ion dv in upstream v_ti")
    p.add_argument("--heat", type=float, default=1.5,
                   help="temperature increase the velocity boxes must absorb before the sparse edge reaches the wall margin")
    p.add_argument("--margin-blocks", type=int, default=3,
                   help="blocks per side beyond that edge (neighbour layer, wall margin, one spare)")
    p.add_argument("--minrel", type=float, default=1e-5, help="sparsity minValue relative to each Maxwellian's peak")
    p.add_argument("--max-cfl", type=float, default=0.95)
    p.add_argument("--n0", type=float, default=1e6, help="density, m^-3 (drops out of all ratios)")
    return p.parse_args()


def build(a):
    n0 = a.n0
    va = C / a.c_va
    B0 = va * math.sqrt(MU0 * n0 * MP)
    wci = QE * B0 / MP
    di = va / wci
    me = MP / a.mr
    wpe = math.sqrt(n0 * QE**2 / (EPS0 * me))
    de = C / wpe
    kTe = a.beta_e * B0**2 / (2 * MU0 * n0)
    kTi = a.beta_i * B0**2 / (2 * MU0 * n0)
    vte, vti = math.sqrt(kTe / me), math.sqrt(kTi / MP)
    lde = vte / wpe
    th = math.radians(a.theta_bn)
    drift = a.drift_va * va
    vx, vy = -drift * math.cos(th), -drift * math.sin(th)  # V || B: E = 0 initially

    dx = a.dx_lde * lde
    dt = a.wpe_dt / wpe
    nx = max(a.min_cells, math.ceil(a.min_length_de * de / dx))
    nx += nx % 2
    steps = max(a.min_steps, math.ceil(a.n_efold / (a.gamma_min * a.wpe_dt)))

    # The sparse distribution ends where f = minrel * f_peak; heating moves that edge out by
    # sqrt(heat). Sizing from the edge (not from the drift) keeps the same room at any drift.
    edge = math.sqrt(2.0 * math.log(1.0 / a.minrel))

    def box(vt, dvrel):
        dv = dvrel * vt
        nb = 2 * math.ceil((drift + math.sqrt(a.heat) * edge * vt + a.margin_blocks * WID * dv) / (WID * dv))
        return nb, nb * WID * dv / 2

    nbe, vbe = box(vte, a.dve)
    nbi, vbi = box(vti, a.dvi)
    cfl = max(a.theta, 1 - a.theta) * max(vbe, vbi) * dt / dx
    fpk = lambda kT, m: n0 * (m / (2 * math.pi * kT)) ** 1.5
    info = dict(dx_lde=a.dx_lde, wpe_dt=a.wpe_dt, c_va=a.c_va, mr=a.mr, beta_e=a.beta_e, beta_i=a.beta_i,
                theta_bn=a.theta_bn, drift_va=a.drift_va, drift_vte=drift / vte, theta=a.theta, gauss=a.gauss,
                pushcorr=a.pushcorr, filter=a.filter, nx=nx, length_de=nx * dx / de, length_di=nx * dx / di,
                dx_de=dx / de, dx_di=dx / di, steps=steps, wpe_tmax=steps * a.wpe_dt, wce_dt=QE * B0 / me * dt,
                dt_tci=dt * wci, cfl=cfl, vbe_c=vbe / C, gamma_min=a.gamma_min, n_efold=a.n_efold,
                dve=a.dve, dvi=a.dvi, nbe=nbe, nbi=nbi, heat=a.heat, vbe_vte=vbe / vte)

    def species(name, mass, charge, kT, vb, nb, fmin):
        return f"""[{name}_properties]
mass = {mass:.12e}
mass_units = PROTON
charge = {charge}

[{name}_IPShock]
VX0u = {vx:.9e}
VY0u = {vy:.9e}
VZ0u = 0.0
rhou = {n0:.9e}
Temperatureu = {kT/KB:.9e}
VX0d = {vx:.9e}
VY0d = {vy:.9e}
VZ0d = 0.0
rhod = {n0:.9e}
Temperatured = {kT/KB:.9e}

[{name}_vspace]
vx_min = {-vb:.9e}
vx_max = {vb:.9e}
vy_min = {-vb:.9e}
vy_max = {vb:.9e}
vz_min = {-vb:.9e}
vz_max = {vb:.9e}
vx_length = {nb}
vy_length = {nb}
vz_length = {nb}

[{name}_sparse]
minValue = {fmin:.6e}

"""

    L = nx * dx
    filt = f"lowPassFilter = 1\nlowPassFilterOrder = {a.filter}\n" if a.filter else "lowPassFilter = 0\n"
    # Vlasiator rejects unknown keys, and the push-field option is not on the LCCL branch
    pushcorr = "gaussLawCorrectsPushField = 1\n" if a.pushcorr else ""
    header = "# Stability test for the AP solver: uniform periodic plasma drifting along B (generated by stability_cfg.py).\n"
    header += "".join(f"# stability: {k} = {v}\n" for k, v in info.items())
    consistent = "" if a.gauss_consistent < 0 else f"gaussLawConsistent = {a.gauss_consistent}\n"
    cfg = header + f"""
project = IPShock
ParticlePopulations = proton
ParticlePopulations = electron
dynamic_timestep = 0
propagate_field = 1
propagate_vlasov_translation = 1
propagate_vlasov_acceleration = 1

[io]
diagnostic_write_interval = 100000
write_initial_state = 0
system_write_t_interval = 1e30
system_write_file_name = bulk
system_write_distribution_stride = 0
system_write_distribution_xline_stride = 0
system_write_distribution_yline_stride = 0
system_write_distribution_zline_stride = 0

[gridbuilder]
x_length = {nx}
y_length = 1
z_length = 1
x_min = {-L/2:.12e}
x_max = {L/2:.12e}
y_min = {-dx/2:.12e}
y_max = {dx/2:.12e}
z_min = {-dx/2:.12e}
z_max = {dx/2:.12e}
dt = {dt:.12e}
t_max = {steps*dt*(1+1e-9):.12e}

[bailout]
min_dt = {dt/2:.6e}
velocity_space_wall_block_margin = 1

[boundaries]
periodic_x = yes
periodic_y = yes
periodic_z = yes

[fieldsolver]
method = {a.method}
theta = {a.theta}
enforceGaussLaw = {a.gauss}
{consistent}{pushcorr}{filt}outflowAbsorbing = 0

[IPShock]
BX0u = {B0*math.cos(th):.9e}
BY0u = {B0*math.sin(th):.9e}
BZ0u = 0.0
BX0d = {B0*math.cos(th):.9e}
BY0d = {B0*math.sin(th):.9e}
BZ0d = 0.0
Width = {2*di:.9e}

""" + species("proton", 1.0, 1, kTi, vbi, nbi, a.minrel * fpk(kTi, MP)) \
    + species("electron", 1.0 / a.mr, -1, kTe, vbe, nbe, a.minrel * fpk(kTe, me)) + """[variables]
output = populations_vg_rho
diagnostic = populations_vg_blocks
"""
    return cfg, info


def main():
    a = parse()
    if not (0 < a.theta_bn < 90):
        sys.exit("--theta-bn must be in (0, 90): IPShock divides by Bx and needs a tangential field")
    if a.drift_va <= 0:
        sys.exit("--drift-va must be > 0 (IPShock divides by the flow speed; use e.g. 1e-3 for 'at rest')")
    cfg, info = build(a)
    print(f"dx/lambda_De = {info['dx_lde']:g}, omega_pe dt = {info['wpe_dt']:g}: dx = {info['dx_de']:.4g} d_e = {info['dx_di']:.4g} d_i, "
          f"{info['nx']} cells = {info['length_de']:.3g} d_e, {info['steps']} steps (omega_pe t = {info['wpe_tmax']:.4g}), "
          f"CFL {info['cfl']:.2f}, electron box {info['vbe_c']:.2f} c, Omega_ce dt = {info['wce_dt']:.3g}")
    if info["cfl"] > a.max_cfl:
        print(f"refused: translation CFL {info['cfl']:.2f} > {a.max_cfl}", file=sys.stderr)
        sys.exit(2)
    out = a.out or f"stab_x{a.dx_lde:g}_w{a.wpe_dt:g}.cfg"
    open(out, "w").write(cfg)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
