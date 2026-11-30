#!/bin/bash
# Landau-damping AP map (white paper, Sec. sec:apmap, Fig. fig:apmap): one run per point of dx/lambda_De x
# omega_pe*dt with 32 cells per wavelength, cfg from landau_apmap_cfg.py, result from landau_apmap_analyze.py.
# The built-in points are the paper's grid (58 runs for theta = 1/2, 49 for theta = 1 after the Courant limit),
# with alpha_0 = 0.002 in the column at dx = 16 lambda_De as in the paper. Second map: CFG_ARGS="--theta 1".
# Modes and settings: see ../scan_lib.sh.  Overview: landau_apmap_overview.py RUNDIR/*/run.json --out map.png
SCAN=landau_apmap
GEN="$(cd "$(dirname "$0")" && pwd)/landau_apmap_cfg.py"
XOPT=--dx-lde
PREFIX=x
DEFAULT_TIME=2:00:00
analyze_cmd() { echo "python3 \"$(dirname "$GEN")/landau_apmap_analyze.py\" \"$1\""; }
default_points() {
   local x w
   for x in 0.19635 0.2805 0.3927 0.561 0.7854 1.9635 3.927 7.854 15.708; do
      for w in 0.005 0.01 0.02 0.05 0.1 0.2 0.5 1 2 4; do
         if [ "$x" = 15.708 ]; then echo "$x $w --amp 0.002"; else echo "$x $w"; fi
      done
   done
}
. "$(dirname "$0")/../scan_lib.sh"
