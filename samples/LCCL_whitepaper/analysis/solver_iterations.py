#!/usr/bin/env python3
"""Iterations of the two linear solves per step over a scan (white paper, Sec. sec:solverconv).

Reads the point directories of the stability or AP-map scans (or any run whose cfg carries '# stability:' or
'# apmap:' header lines with dx_lde and wpe_dt): from run.log the lines that the LCCL solver writes on rank 0 every
fieldsolver.solverReportInterval steps (default every step),
  lcclSolveElectricField: GMRES/BoomerAMG finished, relres=... after N iters
  lcclGaussLawCorrection: Hypre PCG/BoomerAMG finished with relative residual ... after N iterations
and prints per point the median and maximum of both iteration counts. With --csv it writes the table, with --plot
a map of the median GMRES and PCG counts over dx/lambda_De and omega_pe*dt. Solve times per point are in each
point's phiprof_0.txt (tools/lccl_phiprof_breakdown.py).

  solver_iterations.py SCAN_DIR/*/ [--csv table.csv] [--plot map.png]
"""
import argparse, csv, os, re, statistics, sys

RME = re.compile(r"lcclSolveElectricField: GMRES/BoomerAMG finished, relres=\S+ after (\d+) iters")
GAUSS = re.compile(r"lcclGaussLawCorrection: Hypre PCG/BoomerAMG finished with relative residual \S+ after (\d+) iterations")
HEAD = re.compile(r"^# (?:stability|apmap): (\w+) = (\S+)")


def point(d):
    cfg, log = os.path.join(d, "run.cfg"), os.path.join(d, "run.log")
    if not (os.path.isfile(cfg) and os.path.isfile(log)):
        return None
    h = {}
    for line in open(cfg):
        m = HEAD.match(line)
        if m: h[m.group(1)] = m.group(2)
    if "dx_lde" not in h or "wpe_dt" not in h:
        return None
    g, c = [], []
    for line in open(log, errors="replace"):
        m = RME.search(line)
        if m: g.append(int(m.group(1))); continue
        m = GAUSS.search(line)
        if m: c.append(int(m.group(1)))
    return dict(dir=os.path.basename(os.path.normpath(d)), dx_lde=float(h["dx_lde"]), wpe_dt=float(h["wpe_dt"]),
                theta=h.get("theta", ""), solves=len(g),
                gmres_median=statistics.median(g) if g else float("nan"), gmres_max=max(g) if g else float("nan"),
                pcg_median=statistics.median(c) if c else float("nan"), pcg_max=max(c) if c else float("nan"))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("dirs", nargs="+")
    p.add_argument("--csv")
    p.add_argument("--plot")
    a = p.parse_args()
    rows = [r for r in (point(d) for d in a.dirs) if r]
    if not rows:
        sys.exit("no point directories with run.cfg (scan header) and run.log")
    rows.sort(key=lambda r: (r["dx_lde"], r["wpe_dt"]))
    keys = list(rows[0].keys())
    print(" ".join(f"{k:>12s}" for k in keys[1:]))
    for r in rows:
        print(" ".join(f"{r[k]:12.4g}" if isinstance(r[k], float) else f"{str(r[k]):>12s}" for k in keys[1:]))
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        for ax, k, lab in ((axs[0], "gmres_median", "GMRES iterations (RME), median"),
                           (axs[1], "pcg_median", "PCG iterations (Gauss correction), median")):
            pts = [r for r in rows if r[k] == r[k]]
            sc = ax.scatter([r["dx_lde"] for r in pts], [r["wpe_dt"] for r in pts], c=[r[k] for r in pts],
                            s=60, marker="s", cmap="viridis")
            fig.colorbar(sc, ax=ax, label=lab)
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xlabel(r"$\Delta x/\lambda_{\mathrm{De}}$")
        axs[0].set_ylabel(r"$\omega_{\mathrm{pe}}\Delta t$")
        fig.tight_layout()
        fig.savefig(a.plot, dpi=150)


if __name__ == "__main__":
    main()
