#!/usr/bin/env python3
"""
Where in velocity space do the particles go? Compares the velocity distributions of the same cells at the start and
at the end of a run, for one or several runs (e.g. theta = 0.50 and 0.55 of hydrogen_test7_short_vdf_theta.cfg).

For every run directory it takes the cells that carry distributions in the last distributions.*.vlsv and reads them
there and in the first file that has them (distributions.0000000.vlsv, else initial-grid.vlsv). Per population, summed
over these cells, it reports:
  - the change of the number of particles, sum f dv^3, and of the kinetic energy,
  - the temperatures across and along B (in the bulk frame; B from vg_b_vol of the cell, else z) and their change,
  - where the change sits: the change of the number of particles per shell of |v| (in units of the initial thermal
    speed), and separately per bin of |v_perp| and of |v_par|, as a fraction of the initial number,
  - the populated extent (largest |v| with f > 0) and the share of particles beyond 3, 4 and 5 thermal speeds.
With --plot it draws the shell changes and the initial and final f(|v|) of all runs together.

  python3 vdf_compare.py RUN_THETA050 RUN_THETA055 [--pops electron proton] [--plot vdf_compare.png]

Needs analysator (https://github.com/fmihpc/analysator).
"""
import argparse
import glob
import os
import sys

import numpy as np

MASS = {"electron": 9.1093837015e-31, "proton": 1.67262192369e-27}
KB = 1.380649e-23


# ---------------------------------------------------------------------------------------------------- reading
def open_reader(path):
    import analysator
    return analysator.vlsvfile.VlsvReader(path)


def cells_with_vdf(f, pop):
    try:
        return np.atleast_1d(f.read(mesh="SpatialGrid", tag="CELLSWITHBLOCKS", name=pop)).astype(int)
    except Exception:
        return np.atleast_1d(f.read(mesh="SpatialGrid", tag="CELLSWITHBLOCKS")).astype(int)


def read_cell(f, cid, pop):
    """Velocity-cell centres v (N, 3), values (N,), cell volume dv^3, and the direction of B in that cell."""
    vc = f.read_velocity_cells(int(cid), pop=pop)
    ids = np.fromiter(vc.keys(), dtype=np.int64, count=len(vc))
    val = np.fromiter(vc.values(), dtype=float, count=len(vc))
    v = np.atleast_2d(f.get_velocity_cell_coordinates(ids, pop=pop))
    dv3 = float(np.prod(f.get_velocity_mesh_dv(pop=pop)))
    try:
        B = np.asarray(f.read_variable("vg_b_vol", cellids=[int(cid)])).reshape(-1)[:3]
        bhat = B/np.linalg.norm(B)
    except Exception:
        bhat = np.array([0.0, 0.0, 1.0])
    return v, val, dv3, bhat


def run_files(run_dir):
    dist = sorted(glob.glob(os.path.join(run_dir, "distributions.*.vlsv")))
    if not dist:
        raise SystemExit(f"{run_dir}: no distributions.*.vlsv")
    first = dist[0] if len(dist) > 1 else os.path.join(run_dir, "initial-grid.vlsv")
    return first, dist[-1]


# ---------------------------------------------------------------------------------------------------- analysis
def moments(v, f, dv3, mass, bhat):
    """Number, kinetic energy, bulk velocity, and temperatures across and along b (bulk frame) of one distribution."""
    w = f*dv3
    N = w.sum()
    if N <= 0:
        return dict(N=0.0, K=0.0, u=np.zeros(3), Tperp=0.0, Tpar=0.0)
    u = (w[:, None]*v).sum(0)/N
    K = 0.5*mass*(w*(v*v).sum(1)).sum()
    c = v - u
    cpar = c @ bhat
    cperp2 = (c*c).sum(1) - cpar**2
    Tpar = mass*(w*cpar**2).sum()/N/KB
    Tperp = 0.5*mass*(w*cperp2).sum()/N/KB
    return dict(N=N, K=K, u=u, Tperp=Tperp, Tpar=Tpar)


def binned(v, f, dv3, bhat, vth, edges):
    """Particle numbers per shell of |v|, per bin of |v_perp| and of |v_par| (all in units of vth)."""
    w = f*dv3
    vpar = v @ bhat
    vperp = np.sqrt(np.maximum((v*v).sum(1) - vpar**2, 0.0))
    vabs = np.sqrt((v*v).sum(1))
    h = lambda x: np.histogram(x/vth, bins=edges, weights=w)[0]
    return h(vabs), h(vperp), h(np.abs(vpar))


def extent(v, f, vth):
    vabs = np.sqrt((v*v).sum(1))
    pos = f > 0
    return (vabs[pos].max()/vth if pos.any() else 0.0)


def analyse_run(run_dir, pops, edges, reader=open_reader):
    first, last = run_files(run_dir)
    f0, f1 = reader(first), reader(last)
    t0 = float(f0.read_parameter("time")); t1 = float(f1.read_parameter("time"))
    res = {"dir": run_dir, "first": first, "last": last, "t0": t0, "t1": t1, "pops": {}}
    for pop in pops:
        cells = np.intersect1d(cells_with_vdf(f1, pop), cells_with_vdf(f0, pop))
        if len(cells) == 0:
            continue
        mass = MASS[pop]
        acc = {"M0": [], "M1": [], "H0": None, "H1": None, "ext0": 0.0, "ext1": 0.0, "tail0": np.zeros(3), "tail1": np.zeros(3)}
        vth = None
        for cid in cells:
            v0, g0, dv3, b0 = read_cell(f0, cid, pop)
            v1, g1, _, b1 = read_cell(f1, cid, pop)
            m0 = moments(v0, g0, dv3, mass, b0)
            m1 = moments(v1, g1, dv3, mass, b1)
            if vth is None:
                vth = np.sqrt(KB*(2*m0["Tperp"] + m0["Tpar"])/3/mass)
            acc["M0"].append(m0); acc["M1"].append(m1)
            h0 = np.array(binned(v0, g0, dv3, b0, vth, edges)); h1 = np.array(binned(v1, g1, dv3, b1, vth, edges))
            acc["H0"] = h0 if acc["H0"] is None else acc["H0"] + h0
            acc["H1"] = h1 if acc["H1"] is None else acc["H1"] + h1
            acc["ext0"] = max(acc["ext0"], extent(v0, g0, vth)); acc["ext1"] = max(acc["ext1"], extent(v1, g1, vth))
            for i, x in enumerate((3, 4, 5)):
                acc["tail0"][i] += (g0*dv3)[np.sqrt((v0*v0).sum(1)) > x*vth].sum()
                acc["tail1"][i] += (g1*dv3)[np.sqrt((v1*v1).sum(1)) > x*vth].sum()
        S = lambda key, which: sum(m[key] for m in acc[which])
        N0, N1 = S("N", "M0"), S("N", "M1")
        res["pops"][pop] = dict(
            cells=len(cells), vth=vth, N0=N0, N1=N1, K0=S("K", "M0"), K1=S("K", "M1"),
            Tperp0=np.mean([m["Tperp"] for m in acc["M0"]]), Tperp1=np.mean([m["Tperp"] for m in acc["M1"]]),
            Tpar0=np.mean([m["Tpar"] for m in acc["M0"]]), Tpar1=np.mean([m["Tpar"] for m in acc["M1"]]),
            H0=acc["H0"], H1=acc["H1"], ext0=acc["ext0"], ext1=acc["ext1"],
            tail0=acc["tail0"]/N0, tail1=acc["tail1"]/N1)
    return res


def report(res, edges):
    print(f"\n{res['dir']}: {os.path.basename(res['first'])} (t = {res['t0']:.4e} s) -> {os.path.basename(res['last'])} (t = {res['t1']:.4e} s)")
    centres = 0.5*(edges[1:] + edges[:-1])
    for pop, r in res["pops"].items():
        print(f"  {pop}: {r['cells']} cells, initial v_th = {r['vth']:.4e} m/s")
        print(f"    particles {(r['N1']/r['N0'] - 1):+.3e}   kinetic energy {(r['K1']/r['K0'] - 1):+.3e}"
              f"   T_perp {(r['Tperp1']/r['Tperp0'] - 1):+.3e}   T_par {(r['Tpar1']/r['Tpar0'] - 1):+.3e}")
        print(f"    populated up to {r['ext0']:.2f} -> {r['ext1']:.2f} v_th;  share beyond 3, 4, 5 v_th: "
              + ", ".join(f"{a:.2e} -> {b:.2e}" for a, b in zip(r["tail0"], r["tail1"])))
        dN = (r["H1"] - r["H0"])/r["N0"]          # [3, nbins]: |v|, |v_perp|, |v_par|
        for name, row in zip(("|v|", "|v_perp|", "|v_par|"), dN):
            top = np.argsort(-np.abs(row))[:4]
            print(f"    change of the number per bin of {name:8s} (fraction of all, largest): "
                  + ", ".join(f"{centres[i]:.2f} v_th: {row[i]:+.2e}" for i in sorted(top)))
        core = np.abs(dN[0][centres < 2]).sum(); tail = np.abs(dN[0][centres >= 2]).sum()
        print(f"    |change| below 2 v_th {core:.2e}, at and above 2 v_th {tail:.2e} (of all particles)")
        # net (signed) change per range of |v|: where the particles are actually lost or gained
        ranges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, np.inf)]
        print("    net change per range of |v| (fraction of all): " + ", ".join(
            f"{lo:g}-{hi:g} v_th {dN[0][(centres >= lo) & (centres < hi)].sum():+.2e}" for lo, hi in ranges))


def plot(results, edges, out, pops):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    centres = 0.5*(edges[1:] + edges[:-1])
    fig, ax = plt.subplots(len(pops), 3, figsize=(13, 3.6*len(pops)), squeeze=False)
    for i, pop in enumerate(pops):
        for res in results:
            if pop not in res["pops"]:
                continue
            r = res["pops"][pop]; lab = os.path.basename(os.path.normpath(res["dir"]))
            dN = (r["H1"] - r["H0"])/r["N0"]
            ax[i, 0].plot(centres, dN[0], label=lab)
            ax[i, 1].plot(centres, dN[1], label=lab + r" $|v_\perp|$")
            ax[i, 1].plot(centres, dN[2], "--", label=lab + r" $|v_\parallel|$")
            shell = 4*np.pi*centres**2*np.diff(edges)
            g0, g1 = r["H0"][0]/shell, r["H1"][0]/shell
            ax[i, 2].semilogy(centres, np.where(g0 > 0, g0, np.nan), "k:", lw=1)   # empty shells left out
            ax[i, 2].semilogy(centres, np.where(g1 > 0, g1, np.nan), label=lab)
            top = np.nanmax(np.where(g0 > 0, g0, np.nan))
            ax[i, 2].set_ylim(1e-8*top, 2*top)
        ax[i, 0].set_ylabel(f"{pop}: $\\Delta N$ per bin / $N$")
        ax[i, 0].set_xlabel(r"$|v|/v_{\mathrm{th}}$"); ax[i, 1].set_xlabel(r"$|v_\perp|$, $|v_\parallel|$ $/v_{\mathrm{th}}$")
        ax[i, 2].set_xlabel(r"$|v|/v_{\mathrm{th}}$"); ax[i, 2].set_ylabel(r"$f(|v|)$ (shell average; dotted: start)")
        for a in ax[i]:
            a.axhline(0, color="0.7", lw=0.5); a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out, dpi=140)
    print(f"\nwrote {out}")


def main():
    sys.stdout.reconfigure(line_buffering=True)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--pops", nargs="+", default=["electron", "proton"])
    p.add_argument("--vmax", type=float, default=8.0, help="largest |v| of the bins, in initial thermal speeds")
    p.add_argument("--nbins", type=int, default=32, help="bins of 0.25 v_th by default, about two velocity cells")
    p.add_argument("--plot")
    a = p.parse_args()
    edges = np.linspace(0.0, a.vmax, a.nbins + 1)
    results = [analyse_run(r, a.pops, edges) for r in a.runs]
    for res in results:
        report(res, edges)
    if a.plot:
        plot(results, edges, a.plot, a.pops)


if __name__ == "__main__":
    main()
