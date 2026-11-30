#!/usr/bin/env python3
"""
Table of analysed Landau-damping AP-map runs, one line per run, sorted by dx/lambda_De and omega_pe*dt:
fitted omega and gamma, the continuous kinetic root and the theta-mapped root (all in omega_pe), and the
verdict with the reason for runs without a fit.

  python3 landau_apmap_table.py [JSON ...] [--csv out.csv]
"""
import argparse
import glob
import json


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("json", nargs="*")
    p.add_argument("--csv", default=None)
    a = p.parse_args()
    files = a.json or sorted(glob.glob("landau_runs/*/run.json"))
    rows = []
    for f in files:
        try:
            r = json.load(open(f))
        except (OSError, ValueError) as e:
            print(f"skipped {f}: {str(e).splitlines()[0]}")
            continue
        rows.append(r)
    rows.sort(key=lambda r: (r.get("dx_lde", 0), r.get("wpe_dt", 0)))
    cols = ("dx_lde", "wpe_dt", "klde", "theta", "verdict", "omega", "gamma", "omega_landau", "gamma_landau",
            "omega_mapped", "gamma_mapped", "envelope_ratio", "rel_residual", "floor", "t_fit")
    fmt = lambda v: (f"{v:.6g}" if isinstance(v, float) else (" ".join(f"{x:.3g}" for x in v) if isinstance(v, list) else str(v)))
    print(" ".join(f"{c:>13s}" for c in cols))
    for r in rows:
        print(" ".join(f"{fmt(r.get(c, '-')):>13s}" for c in cols))
    if a.csv:
        with open(a.csv, "w") as f:
            f.write(",".join(cols) + "\n")
            for r in rows:
                f.write(",".join(fmt(r.get(c, "")) for c in cols) + "\n")
        print(f"wrote {a.csv}")


if __name__ == "__main__":
    main()
