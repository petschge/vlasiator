#!/bin/bash
# Stability scan of a uniform, periodic plasma (white paper, Sec. sec:stability, Fig. fig:stability): one run per
# point of dx/lambda_De x omega_pe*dt, cfg from stability_cfg.py, result from stability_analyze.py.
# The built-in points are the paper's grid: dx/lambda_De = 1, 2, 4, ..., 512 and omega_pe*dt = 0.0625 ... 5.0;
# points beyond the translation Courant limit are skipped. Paper maps (stability_cfg.py defaults otherwise):
#   at rest:  CFG_ARGS="--drift-va 1e-3"      drifting: CFG_ARGS=""      (add --gauss-consistent 1 for the
#   consistent Gauss correction; the paper's maps use Eq. 45)
# Modes and settings: see ../scan_lib.sh.  Overview: stability_overview.py RUNDIR/*/run.json --out map.png
SCAN=stability
GEN="$(cd "$(dirname "$0")" && pwd)/stability_cfg.py"
XOPT=--dx-lde
PREFIX=x
DEFAULT_TIME=4:00:00
analyze_cmd() { echo "python3 \"$(dirname "$GEN")/stability_analyze.py\" run.log run.cfg"; }
default_points() {
   local x w
   for w in 0.0625 0.09 0.125 0.17 0.25 0.33 0.5 0.75 1.0 1.25 1.5 1.75 2.0 2.25 2.5 3.5 5.0; do
      for x in 1 2 4 8 16 32 64 128 256 512; do echo "$x $w"; done
   done
}
. "$(dirname "$0")/../scan_lib.sh"
