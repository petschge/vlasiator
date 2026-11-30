#!/bin/bash
# Weibel AP map (white paper, Sec. sec:apmap, Fig. fig:apmap-weibel): one run per point of v_th,x/c x omega_pe*dt,
# cfg from weibel_apmap_cfg.py, result from weibel_apmap_analyze.py. The built-in points are the paper's grid
# (36 runs for theta = 1/2, 31 for theta = 1 after the Courant and step limits). Second map: CFG_ARGS="--theta 1".
# The longest points have 20000 steps (time limit 12 h). Memory: setting up the initial state fills the whole
# velocity mesh, about 0.7 GiB on 32 cells.
# Modes and settings: see ../scan_lib.sh.  Overview: weibel_apmap_overview.py RUNDIR/*/run.json --out map.png
SCAN=weibel_apmap
GEN="$(cd "$(dirname "$0")" && pwd)/weibel_apmap_cfg.py"
XOPT=--vth-c
PREFIX=v
DEFAULT_TIME=12:00:00
analyze_cmd() { echo "python3 \"$(dirname "$GEN")/weibel_apmap_analyze.py\" \"$1\""; }
default_points() {
   local x w
   for x in 0.141421 0.0707107 0.0353553 0.0176777 0.00883883 0.00441942; do
      for w in 0.005 0.01 0.02 0.05 0.1 0.2 0.5 1 2 4 8; do echo "$x $w"; done
   done
}
. "$(dirname "$0")/../scan_lib.sh"
