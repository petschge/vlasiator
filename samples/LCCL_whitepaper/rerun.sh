#!/bin/bash
# Submit the runs of the white paper ("Kinetic electrons in Vlasiator with an AP field solver") with sbatch.
#
#   cd /where/the/runs/should/go
#   /path/to/samples/LCCL_whitepaper/rerun.sh [options] [GROUP | JOB ...]
#
# GROUP   core     the runs behind the figures and tables
#         text     runs whose outcome the text quotes (several are expected to stop early)
#         open     runs the paper still needs (its todo items), including the scans with the consistent correction
#         perf     scaling runs of K8b, three repetitions each, one after another
#         scans    stability scan and AP maps of the paper (job arrays), then their maps (scan_overview)
#         figures  the paper's figure files from the runs (paper_figures; after core and scans if submitted together)
#         all      everything (default)
# JOB     a job of jobs/ by name, e.g. hydrogen_test1_EMmode
#
# Options -n, --dry-run      print the sbatch calls, submit nothing
#         --analysis-only    redo only the analysis of existing runs (one task with 16 threads per job)
#         -h, --help
#
# Run directories go into the current directory (or $RUNS), Slurm output into its slurm/ subdirectory. Machine
# settings are in site.sh. A run directory that already holds a run is not overwritten: its job stops at once.
# To continue a run after a time limit: RESTART_FROM=/path/to/recover.N.vlsv rerun.sh JOB
set -u
WP=$(cd "$(dirname "$0")" && pwd)
. "$WP/site.sh"
RUNS=${RUNS:-$PWD}
DRY=0; AONLY=0; sel=()
while [ $# -gt 0 ]; do
   case $1 in
      -n|--dry-run) DRY=1 ;;
      --analysis-only) AONLY=1 ;;
      -h|--help) sed -n '2,/^set -u/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
      -*) echo "unknown option $1" >&2; exit 1 ;;
      *) sel+=("$1") ;;
   esac
   shift
done
[ ${#sel[@]} -eq 0 ] && sel=(all)
[ $DRY = 1 ] || mkdir -p "$RUNS/slurm"

wanted() {   # JOB GROUP
   local s
   for s in "${sel[@]}"; do [ "$s" = all ] || [ "$s" = "$2" ] || [ "$s" = "$1" ] && return 0; done
   return 1
}

declare -A JID          # job name -> Slurm job id (this invocation)
GROUPJIDS=()            # ids of core jobs and scan_overview, for paper_figures
fake=100000
EXPORT="ALL,WP=$WP,RUNS=$RUNS"
[ $AONLY = 1 ] && EXPORT="$EXPORT,ANALYSIS_ONLY=1"
AOPTS=(); [ $AONLY = 1 ] && AOPTS=(--nodes=1 --ntasks=1 --ntasks-per-node=1 -c 16 --time=4:00:00)

submit() {   # JOB DEPSPEC [sbatch options]   DEPSPEC: '-' or TYPE:job,job,... (jobs not submitted now are skipped)
   local job=$1 spec=$2 ids=() deps=() d out; shift 2
   if [ "$spec" != - ]; then
      IFS=, read -ra deps <<< "${spec#*:}"
      for d in "${deps[@]}"; do [ -n "${JID[$d]:-}" ] && ids+=("${JID[$d]}"); done
   fi
   local dep=()
   [ ${#ids[@]} -gt 0 ] && dep=("--dependency=${spec%%:*}:$(IFS=:; echo "${ids[*]}")")
   local cmd=(sbatch --parsable --chdir="$RUNS" --output="$RUNS/slurm/%x-%j.out" --export="$EXPORT${EXTRA_EXPORT:-}"
              $SBATCH_SITE_OPTS $SBATCH_MAIL_OPTS "${dep[@]}" "${AOPTS[@]}" "$@" "$WP/jobs/$job.job")
   if [ $DRY = 1 ]; then
      fake=$((fake + 1)); out=$fake; echo "${cmd[*]}   # -> $out"
   else
      out=$("${cmd[@]}") || { echo "sbatch failed for $job" >&2; return 1; }
      out=${out%%;*}; echo "$job: job $out"
   fi
   JID[$job]=$out
}

# ---- single runs and their analysis jobs (runs.txt), perf runs three times each
while read -r job group spec; do
   case $job in ''|\#*) continue ;; esac
   wanted "$job" "$group" || continue
   if [ "$group" = perf ]; then
      [ $AONLY = 1 ] && continue
      for rep in 1 2 3; do
         # singleton: the repetitions of one configuration run one after another
         EXTRA_EXPORT=",REP=$rep" submit "$job" - --dependency=singleton
      done
   else
      submit "$job" "$spec" || continue
      [ "$group" = core ] && GROUPJIDS+=("${JID[$job]}")
   fi
done < "$WP/runs.txt"

# ---- scans: job arrays from the placement scripts
SCANJIDS=()
scan() {   # NAME GROUP SCRIPT TIME CFG_ARGS
   local name=$1 group=$2 script=$3 time=$4 args=$5 out
   wanted "$name" "$group" || return 0
   [ $AONLY = 1 ] && return 0
   local opts="$SBATCH_SITE_OPTS $SCAN_SBATCH_OPTS --time=$time"
   if [ $DRY = 1 ]; then
      fake=$((fake + 1))
      echo "MODE=array RUNDIR=$RUNS/scans/$name CFG_ARGS=\"$args\" SBATCH_OPTS=\"$opts\" $WP/scans/$script   # -> $fake"
      SCANJIDS+=("$fake"); return 0
   fi
   local sp=$WP/scans/$script
   out=$(MODE=array RUNDIR="$RUNS/scans/$name" CFG_ARGS="$args" SBATCH_OPTS="$opts" WP="$WP" \
         bash "$sp" | tee /dev/stderr | sed -n 's/^array job \([0-9]*\):.*/\1/p')
   [ -n "$out" ] && SCANJIDS+=("$out")
}
scan stability_rest            scans stability/place_runs.sh            4:00:00  "--drift-va 1e-3"
scan stability_drift           scans stability/place_runs.sh            4:00:00  ""
scan landau_apmap_theta05      scans landau_apmap/place_landau_runs.sh  2:00:00  ""
scan landau_apmap_theta1       scans landau_apmap/place_landau_runs.sh  2:00:00  "--theta 1"
scan weibel_apmap_theta05      scans weibel_apmap/place_weibel_runs.sh  12:00:00 ""
scan weibel_apmap_theta1       scans weibel_apmap/place_weibel_runs.sh  12:00:00 "--theta 1"
scan stability_rest_consistent  open stability/place_runs.sh            4:00:00  "--drift-va 1e-3 --gauss-consistent 1"
scan stability_drift_consistent open stability/place_runs.sh            4:00:00  "--gauss-consistent 1"

if [ ${#SCANJIDS[@]} -gt 0 ] || { [ $AONLY = 1 ] && { wanted scan_overview scans || wanted scan_overview open; }; }; then
   dep=(); [ ${#SCANJIDS[@]} -gt 0 ] && dep=("--dependency=afterany:$(IFS=:; echo "${SCANJIDS[*]}")")
   AOPTS=()   # an analysis job already: its own resources
   submit scan_overview - "${dep[@]}"
   GROUPJIDS+=("${JID[scan_overview]}")
fi

# ---- the paper's figure files
if wanted paper_figures figures; then
   dep=(); [ ${#GROUPJIDS[@]} -gt 0 ] && dep=("--dependency=afterany:$(IFS=:; echo "${GROUPJIDS[*]}")")
   AOPTS=()
   submit paper_figures - "${dep[@]}"
fi
