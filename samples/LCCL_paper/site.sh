# Machine settings for the white-paper runs, read by lib.sh (every job), rerun.sh and the scan scripts.
#
# As shipped: Turso (University of Helsinki), Carrington nodes: 2 x AMD EPYC 7302 (32 cores, 64 hardware threads),
# 503 GiB, time limit 2 days. The job scripts run 16 MPI ranks x 4 OpenMP threads per node, one thread per hardware
# thread, with 5 GB per hardware thread; their node counts and times are sized for these nodes (README.md).

# Vlasiator built from this branch with DISTRIBUTION_FP_PRECISION=DPF (single precision loses electrons, README.md)
VLASIATOR=${VLASIATOR:-/home/pkilian/vlasiator_LCCL/vlasiator_DPF}
# Source tree of that build, for the analysis scripts and lccl_system_info.py (default: the checkout this file is in)
#VLASIATOR_SRC=/home/pkilian/vlasiator_LCCL

# Options added to every sbatch call
SBATCH_SITE_OPTS="--constraint=carrington,c"
# Mail for the single runs (not for the scan arrays), e.g. "--mail-type=END,FAIL --mail-user=name@example.org"
SBATCH_MAIL_OPTS=""

# Scans: one Vlasiator process with 4 threads per point, at most SCAN_MAX_PARALLEL points of each scan at a time
SCAN_SBATCH_OPTS="--nodes=1 --ntasks=1 --cpus-per-task=4 --hint=multithread --mem-per-cpu=5G"
SCAN_MAX_PARALLEL=8

site_env() {   # environment of every job: modules, libraries, Python with analysator
   [ -f ~/.bashrc ] && . ~/.bashrc
   [ -f ~/ptenv.sh ] && . ~/ptenv.sh
   module purge
   module -I load PrgEnv-gnu/15.2.0
   module -I load MPICH/5.0.1
   module -I load bzip2
   module -I load CMake
   module -I load HY_proxy
   module -I load Automake
   module -I load git
   export LD_LIBRARY_PATH=/home/pkilian/vlasiator_LCCL/libraries-turso-amd_GNU_MPICH/lib/:$LD_LIBRARY_PATH
}
