# Common part of the job scripts in jobs/ (sourced by every job, not run on its own).
#
#   WP             this directory; rerun.sh exports it
#   RUNS           where the run directories go; default: the directory the job was submitted from
#   ANALYSIS_ONLY  1: do not run Vlasiator, redo the analysis in the existing run directory
#   RESTART_FROM   restart or recover file: continue the run in its existing directory from that file
#   REP            repetition number of the scaling runs (run directory <job>_r<REP>)
set -o pipefail
. "$WP/site.sh"
SRC=${VLASIATOR_SRC:-$(cd "$WP/../.." && pwd)}
RUNS=${RUNS:-${SLURM_SUBMIT_DIR:-$PWD}}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export PTNOINTERACTIVE=1
umask 007
site_env
VLASIATOR_STATUS=0

setup_run() {   # DIR CFG [INPUT ...]: $RUNS/DIR with configs/CFG.cfg and the input files INPUT of the source tree, and cd there
   RUN=$RUNS/$1; CFG=$2.cfg; shift 2
   if [ "${ANALYSIS_ONLY:-0}" = 1 ] || [ -n "${RESTART_FROM:-}" ]; then
      cd "$RUN" || { echo "no run directory $RUN" >&2; exit 1; }
   else
      # never mix two runs in one directory
      if [ -e "$RUN/logfile.txt" ]; then
         echo "$RUN already holds a run: move it away, or set ANALYSIS_ONLY=1 or RESTART_FROM" >&2; exit 1
      fi
      mkdir -p "$RUN" && cd "$RUN" || exit 1
      cp "$WP/configs/$CFG" . || exit 1
      local f
      for f in "$@"; do cp "$SRC/$f" . || exit 1; done
   fi
   mkdir -p plots
   echo "run directory $RUN, job ${SLURM_JOB_ID:-none} on $(hostname)"
}

analysis_dir() {   # DIR: $RUNS/DIR for a job that only analyses other runs
   RUN=$RUNS/$1
   mkdir -p "$RUN/plots" && cd "$RUN" || exit 1
}

use_recover_of() {   # RUN STEP: set restart.filename of this cfg to the recover file that run RUN wrote at step STEP
   [ "${ANALYSIS_ONLY:-0}" = 1 ] && return 0
   local log=$RUNS/$1/logfile.txt idx
   idx=$(sed -n "s/.*Writing recover data to disk, index = \([0-9]*\), tstep = $2 .*/\1/p" "$log" 2>/dev/null | tail -1)
   if [ -z "$idx" ] || [ ! -f "$RUNS/$1/recover.$idx.vlsv" ]; then
      echo "no recover file of step $2 in $RUNS/$1" >&2; exit 1
   fi
   sed -i "s|^filename = RECOVER_FILE_FROM_RUN_A.vlsv|filename = $RUNS/$1/recover.$idx.vlsv|" "$CFG"
   grep -q "^filename = $RUNS/$1/recover.$idx.vlsv" "$CFG" || { echo "could not set restart.filename in $CFG" >&2; exit 1; }
}

run_vlasiator() {   # [extra Vlasiator options]
   [ "${ANALYSIS_ONLY:-0}" = 1 ] && return 0
   local opts=()
   [ -n "${RESTART_FROM:-}" ] && opts+=("--restart.filename=$RESTART_FROM")
   { hostname; ldd "$VLASIATOR"; md5sum "$VLASIATOR"; } >> build_info.txt 2>&1
   srun -n 1 -N 1 "$VLASIATOR" --version >> build_info.txt 2>&1
   srun -n "$SLURM_NTASKS" -N "$SLURM_NNODES" "$VLASIATOR" --run_config="$CFG" "${opts[@]}" "$@" 2>&1 | tee -a "${CFG%.cfg}.log"
   VLASIATOR_STATUS=${PIPESTATUS[0]}
   echo "Vlasiator exit status $VLASIATOR_STATUS"
}

disp() {   # TAG [Dispersion.py options]: k-omega spectra with the settings of the paper (Appendix B) into plots/TAG_*
   local tag=$1; shift
   touch .disp_stamp
   python3 "$SRC/projects/Dispersion/Dispersion.py" --cmap gnuplot --window-shape blackmanharris "$@" . \
      > "plots/$tag.log" 2>&1 || echo "Dispersion.py ($tag) failed, see plots/$tag.log"
   # Dispersion.py names its images by quantity only; the tag keeps the calls apart
   find . -maxdepth 1 \( -name '*.png' -o -name cutoffs.txt \) -newer .disp_stamp -print0 |
      while IFS= read -r -d '' f; do mv "$f" "plots/${tag}_${f#./}"; done
}

cutoffs() {   # TAG [options]: frequencies at the smallest |k|, temporal window only (Appendix B), into plots/TAG_cutoffs.txt
   local tag=$1; shift
   disp "$tag" --measure-cutoffs --window temporal --window-shape hamming "$@"
}

pos_plot() {   # T NAME: profiles at t = T t0 (Liu et al. Figs. 5-7) and the conservation check
   local paper=()
   [ -f "$WP/inputs/paper_sec53_curves.csv" ] && paper=(--paper "$WP/inputs/paper_sec53_curves.csv")
   python3 "$SRC/plot_pos.py" . "$1" -o "plots/$2.png" "${paper[@]}" > "plots/$2.txt" 2>&1
   python3 "$SRC/plot_pos.py" . --conservation > plots/conservation.txt 2>&1
}

weibel_plots() {   # Figs. 2-4 of Liu et al. (energies, conservation including the ions, distribution)
   python3 "$SRC/projects/MultiPeak/plot_weibel.py" . --pops electron ion --gamma-ref 0.272 --outdir plots \
      > plots/plot_weibel.txt 2>&1
}

gem_plots() {   # reconnected flux (Fig. 8 of Liu et al., overlaid if inputs/ has it), Figs. 9-13
   local ref=()
   [ -f "$WP/inputs/liu2025_fig8_psi.csv" ] && ref=("$WP/inputs/liu2025_fig8_psi.csv")
   PYTHONPATH="$SRC/projects/Harris${PYTHONPATH:+:$PYTHONPATH}" \
      python3 "$WP/analysis/reconnected_flux.py" "bulk.*.vlsv" "${ref[@]}" > plots/reconnected_flux.txt 2>&1
   python3 "$SRC/projects/Harris/gem_figures.py" --t9 16 --t10 16 40 > plots/gem_figures.txt 2>&1
   local f
   for f in psi.png psi.csv xlines.log fig9.png fig10.png fig11.png fig12.png fig13.png; do
      [ -f "$f" ] && mv "$f" plots/
   done
}

standard_reports() {   # cost breakdown, conservation and energy summary, system description
   local reports=()
   if [ -f phiprof_0.txt ]; then
      python3 "$SRC/tools/lccl_phiprof_breakdown.py" phiprof_0.txt > plots/phiprof_breakdown.txt 2>&1
      reports=(--reports phiprof_0.txt)
   fi
   [ -f lccl_diagnostics.txt ] && python3 "$SRC/tools/lccl_diagnostics_summary.py" lccl_diagnostics.txt \
      --plot plots/lccl_diagnostics.png > plots/lccl_diagnostics_summary.txt 2>&1
   python3 "$WP/analysis/lccl_system_info.py" --binary "$VLASIATOR" --source "$SRC" "${reports[@]}" \
      --json plots/system_info.json --latex > plots/system_info.txt 2>&1
   rm -f .disp_stamp
}

finish() {   # exit with Vlasiator's status, so that afterok dependencies see a failed run
   exit "$VLASIATOR_STATUS"
}
