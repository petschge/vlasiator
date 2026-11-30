# Common part of the scan scripts (stability/place_runs.sh, landau_apmap/place_landau_runs.sh,
# weibel_apmap/place_weibel_runs.sh); sourced by them, not run on its own.
#
# Each point gets a directory RUNDIR/<prefix><x>_w<w> with run.cfg (from the scan's generator), job.sh and, after
# the run, run.log and the per-point results of the scan's analysis script (run.json, run.png).
#
#   MODE=prepare   directories, cfgs and job scripts only (default)
#   MODE=local     run the points one after the other here
#   MODE=sbatch    one job per point
#   MODE=array     one Slurm job array for all points, at most MAX_PARALLEL running at a time;
#                  prints "array job <id>: ..." (rerun.sh reads it)
#
# Settings (environment variables):
#   RUNDIR        where the point directories go                       [default: ./<scan>_runs]
#   CFG_ARGS      extra generator options for every point, e.g. "--theta 1"
#   POINTS        file with "x wpe_dt [generator options]" per line, replacing the built-in list (the paper's grid)
#   SBATCH_OPTS   sbatch options                                       [default: site.sh, and the scan's time limit]
#   MAX_PARALLEL  array tasks running at the same time (MODE=array)    [default: SCAN_MAX_PARALLEL of site.sh]
#   AFTER         job id the array waits for (afterany; MODE=array)
#   FORCE         1: prepare and submit points that already have a run.json        [default: 0]
#   VLASIATOR     Vlasiator binary                                     [default: site.sh]
#   LAUNCH        MPI launcher                                         [default: srun under Slurm, else mpirun -np 1]
#   OMP           OMP_NUM_THREADS                                      [default: 4]
#
# The scan script sets before sourcing: SCAN, GEN (generator), XOPT (its option for the first coordinate), PREFIX
# (directory prefix), DEFAULT_TIME (time limit per point), analyze_cmd (function printing the analysis command for
# point directory $1) and default_points (function printing the built-in list).
set -u
SCANS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WP=${WP:-$(cd "$SCANS/.." && pwd)}
. "$WP/site.sh"
MODE=${MODE:-prepare}
RUNDIR=${RUNDIR:-$PWD/${SCAN}_runs}
CFG_ARGS=${CFG_ARGS:-}
OMP=${OMP:-4}
SBATCH_OPTS=${SBATCH_OPTS:-"$SBATCH_SITE_OPTS $SCAN_SBATCH_OPTS --time=$DEFAULT_TIME"}
MAX_PARALLEL=${MAX_PARALLEL:-$SCAN_MAX_PARALLEL}
AFTER=${AFTER:-}
FORCE=${FORCE:-0}
case "$MODE" in sbatch|array) LAUNCH=${LAUNCH:-srun}; SITE_ENV=1 ;; *) LAUNCH=${LAUNCH:-mpirun -np 1}; SITE_ENV=0 ;; esac
case "$MODE" in prepare|local|sbatch|array) ;; *) echo "unknown MODE=$MODE" >&2; exit 1 ;; esac
if [ "$MODE" != prepare ] && [ ! -x "$VLASIATOR" ]; then
   echo "VLASIATOR=$VLASIATOR is not an executable; set it in site.sh or the environment" >&2; exit 1
fi

points() {
   if [ -n "${POINTS:-}" ]; then grep -v '^\s*#' "$POINTS"; else default_points; fi
}

mkdir -p "$RUNDIR"
# a separate list per invocation: an array submitted earlier still reads its own
tag=$(date +%Y%m%d-%H%M%S)-$$
list="$RUNDIR/array_runs_$tag.txt"
[ "$MODE" = array ] && : > "$list"
n_ok=0; n_skip=0; n_done=0
while read -r x w extra; do
   [ -z "${x:-}" ] && continue
   d="$RUNDIR/${PREFIX}${x}_w${w}"
   if [ -f "$d/run.json" ] && [ "$FORCE" != 1 ]; then n_done=$((n_done + 1)); continue; fi
   mkdir -p "$d"
   # the generators refuse points beyond the translation Courant limit (exit code 2)
   if ! python3 "$GEN" "$XOPT" "$x" --wpe-dt "$w" --out "$d/run.cfg" $CFG_ARGS ${extra:-} > "$d/cfg.txt" 2>&1; then
      echo "skip ${PREFIX}${x} w=$w: $(tail -1 "$d/cfg.txt")"
      rm -rf "$d"; n_skip=$((n_skip + 1)); continue
   fi
   {
      echo "#!/bin/bash"
      if [ "$SITE_ENV" = 1 ]; then echo "WP=\"$WP\"; . \"\$WP/site.sh\"; site_env"; fi
      echo "cd \"$d\" || exit 1"
      echo "export OMP_NUM_THREADS=$OMP PTNOINTERACTIVE=1"
      echo "$LAUNCH \"$VLASIATOR\" --run_config run.cfg > run.log 2>&1"
      analyze_cmd "$d"
   } > "$d/job.sh"
   chmod +x "$d/job.sh"
   n_ok=$((n_ok + 1))
   case "$MODE" in
      local)  echo "running ${PREFIX}${x} w=$w"; "$d/job.sh" ;;
      sbatch) (cd "$d" && sbatch $SBATCH_OPTS --job-name="${SCAN}_${PREFIX}${x}_w${w}" --output=slurm.out job.sh) ;;
      array)  echo "$d" >> "$list" ;;
   esac
done < <(points)
echo "$n_ok points placed in $RUNDIR, $n_skip skipped, $n_done already done; MODE=$MODE"

if [ "$MODE" = array ] && [ "$n_ok" -gt 0 ]; then
   # absolute paths: Slurm runs a copy of the batch script from its spool directory
   cat > "$RUNDIR/array_job_$tag.sh" << EOF
#!/bin/bash
# One task of the job array: the point directory on line SLURM_ARRAY_TASK_ID + 1 of $list.
d=\$(sed -n "\$((SLURM_ARRAY_TASK_ID + 1))p" "$list")
echo "array task \$SLURM_ARRAY_TASK_ID: \$d"
exec "\$d/job.sh"
EOF
   chmod +x "$RUNDIR/array_job_$tag.sh"
   dep=""; [ -n "$AFTER" ] && dep="--dependency=afterany:$AFTER"
   jid=$(cd "$RUNDIR" && sbatch --parsable $SBATCH_OPTS $dep --array=0-$((n_ok - 1))%$MAX_PARALLEL \
         --job-name="$SCAN" --output="$RUNDIR/array_%A_%a.out" "$RUNDIR/array_job_$tag.sh") || exit 1
   echo "array job ${jid%%;*}: $n_ok points, at most $MAX_PARALLEL at a time${AFTER:+, after job $AFTER}"
fi
