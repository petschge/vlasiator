#!/usr/bin/env python3
"""
Compare an uninterrupted run with a restarted one, file by file.

Run A goes from t = 0 to t_max and writes a recover (restart) file on the way
(io.recover_tstep_interval); run B restarts from that file and goes to t_max as well.
For every bulk file both runs wrote (same index), the script prints the largest
difference of each field relative to the largest value in run A. With the LCCL node
state in the restart file (patch 0009) the differences should stay at round-off;
before it, the transverse electric field was smoothed by (1,2,1)/4 at the restart and
the differences start at the grid scale.

  python3 compare_restart.py RUN_A_DIR RUN_B_DIR [--vars fg_e fg_b vg_e_vol ...]
"""
import argparse
import glob
import os
import numpy as np
import analysator

DEFAULT_VARS = ["fg_e", "fg_b", "vg_e_vol", "vg_b_vol", "vg_rhoq", "proton/vg_rho", "electron/vg_rho"]


def read(f, name):
    if name.startswith("fg_"):
        return np.asarray(f.read_fsgrid_variable(name), dtype=float)
    cellids = f.read_variable("cellid")
    return np.asarray(f.read_variable(name), dtype=float)[cellids.argsort()]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_a")
    p.add_argument("run_b")
    p.add_argument("--vars", nargs="+", default=DEFAULT_VARS)
    a = p.parse_args()
    files_b = sorted(glob.glob(os.path.join(a.run_b, "bulk.*.vlsv")))
    if not files_b:
        raise SystemExit(f"no bulk files in {a.run_b}")
    worst = {}
    print("file              " + "  ".join(f"{v:>14s}" for v in a.vars))
    for fb in files_b:
        fa = os.path.join(a.run_a, os.path.basename(fb))
        if not os.path.exists(fa):
            continue
        A = analysator.vlsvfile.VlsvReader(fa)
        B = analysator.vlsvfile.VlsvReader(fb)
        row = []
        for v in a.vars:
            try:
                xa, xb = read(A, v), read(B, v)
            except Exception:
                row.append(f"{'-':>14s}")
                continue
            scale = np.max(np.abs(xa))
            rel = np.max(np.abs(xb - xa))/scale if scale > 0 else np.max(np.abs(xb - xa))
            worst[v] = max(worst.get(v, 0.0), rel)
            row.append(f"{rel:14.3e}")
        print(f"{os.path.basename(fb):18s}" + "  ".join(row))
    print("largest relative difference per field: " + ", ".join(f"{v} {r:.2e}" for v, r in worst.items()))


if __name__ == "__main__":
    main()
