# Runs of the white paper "Kinetic electrons in Vlasiator with an AP field solver"

This directory holds everything needed to repeat the simulations of the white paper on the LCCL branch: the
configuration files, one Slurm job script per run (simulation and analysis), the scans, the analysis scripts that
are not elsewhere in the source tree, and `rerun.sh`, which submits it all. It covers the runs behind every figure
and table (group `core`), the runs whose outcome the text quotes (`text`), the runs the draft still needs for its
open items (`open`), the scaling runs of Sec. sec:performance (`perf`) and the stability scan and AP maps (`scans`).

Labels such as `sec:k7` or `fig:tierC` are those of the paper's `main.tex`.

## Quick start

1. Build Vlasiator from this branch with double-precision distribution functions,
   `make DISTRIBUTION_FP_PRECISION=DPF` (the LCCL solver is on by default, `USE_LCCL=1`). Single precision loses
   about 1.5e-6 of the electrons per step (Secs. sec:electrons and sec:k7), so every run here assumes DPF.
2. Edit `site.sh`: the Vlasiator binary, modules and libraries, the Python environment with
   [analysator](https://github.com/fmihpc/analysator), and the sbatch options of the machine. As shipped it is set up
   for Turso's Carrington nodes (2 x AMD EPYC 7302, 64 hardware threads, 503 GiB, 2-day limit).
3. From the directory that should hold the run directories:

       /path/to/vlasiator/samples/LCCL_whitepaper/rerun.sh -n            # show what would be submitted
       /path/to/vlasiator/samples/LCCL_whitepaper/rerun.sh core scans figures

   Each run gets its own directory, named after its job; Slurm output goes to `slurm/`. When the core runs and the
   scans are done, `paper_figures/` holds the paper's figure files under the names that `main.tex` uses, the
   overview figures tiled from their panels, and the cutoff tables in `paper_figures/tables/`.

`rerun.sh` takes groups (`core text open perf scans figures all`, default `all`) or job names, `-n` for a dry run
and `--analysis-only` to redo only the analysis of existing runs (one task with 16 threads per job, no Vlasiator).
A job refuses to start in a directory that already holds a run. To continue a run after a time limit, from one of
its recover files:

    RESTART_FROM=$PWD/hydrogen_test8b_lowfreqLmode_tierU_dx40_production/recover.0.vlsv \
       /path/to/samples/LCCL_whitepaper/rerun.sh hydrogen_test8b_lowfreqLmode_tierU_dx40_production

A single job can also be submitted by hand: `WP=/path/to/samples/LCCL_whitepaper sbatch jobs/<job>.job` from the run
base directory (Slurm passes `WP` on; the job needs it to find `lib.sh`).

## Layout

| path | contents |
|---|---|
| `rerun.sh` | submits the runs of the selected groups with their dependencies |
| `runs.txt` | run list of `rerun.sh`: job, group and dependencies, in submission order |
| `site.sh` | machine settings (binary, modules, sbatch options, scan throttling) |
| `lib.sh` | common part of the job scripts: run directory, launch, the analysis helpers (`disp`, `cutoffs`, `pos_plot`, `weibel_plots`, `gem_plots`, `standard_reports`) |
| `jobs/<job>.job` | one job per run: resources, the run, its analysis |
| `configs/<cfg>.cfg` | the configuration files, named as in the paper |
| `scans/` | stability scan and AP maps: cfg generators, placement scripts (modes prepare, local, sbatch, array), per-point analysis, maps; `results_*.csv` are the paper's AP-map results |
| `analysis/` | analysis scripts not elsewhere in the tree, the figure assembly (`paper_figures.sh`, `tile.py`), the scan maps (`scan_overview.sh`) and the solver iterations over the scans (`solver_iterations.py`) |
| `analysis/theory/` | the paper's semi-analytic scripts (no simulation needed) |
| `inputs/` | optional digitised reference curves for the overlays (not included, see `inputs/README.md`) |

The analysis uses the scripts of the source tree where they exist: `projects/Dispersion/Dispersion.py` (k-omega
spectra and cutoffs), `plot_pos.py`, `projects/MultiPeak/plot_weibel.py`, `projects/LandauDamping/compare_landau_damping.py`,
`projects/Harris/gem_figures.py`, `tools/lccl_phiprof_breakdown.py` and `tools/lccl_diagnostics_summary.py`. Every job
ends with `standard_reports`: the cost breakdown from `phiprof_0.txt`, the conservation and energy summary of
`lccl_diagnostics.txt` where the run writes one, and the system description of `analysis/lccl_system_info.py` for
Table tab:systems. The outputs of a run's analysis are in its `plots/` subdirectory; the k-omega plots are
named `<tag>_k<quantity>.png`, after the tag of the `disp` call in the job.

## Resources

All jobs use the layout of the Carrington template: 16 MPI ranks x 4 OpenMP threads per node, one thread per
hardware thread (`--hint=multithread`), 5 GB per hardware thread. Node counts and time limits come from a cost
model calibrated on the two runs with phiprof reports, the K8b production run (2732 cells, 2.02 s per step on two
nodes) and the K7 seed test (194 cells, 0.32 s per step): per velocity block and step, 0.45 + 2.2 n us of
acceleration with n substeps, 1.4 us of translation and 0.8 us of energy accounting on one rank of 2 hardware
threads, plus 35 ms per step for the field solve and the rest in 1D and 0.7 s per output file. Velocity blocks per
cell follow from the sparse extent of each Maxwellian. The limits are 1.6 times the estimate for runs above 6 h and
2.5 times below, plus the analysis, at least 1 h and at most 2 days; the GEM runs have 8 h, since the model does not
cover the 2D field solve. Runs that the paper reports as stopping early are sized for their full length. Node counts
keep at least 8 cells per rank where the run is long, and spread the plasma-opening-switch runs over enough ranks
for their large electron meshes (up to 11 million blocks per cell in the wide ones, which the set-up may fill
completely before it removes the sparse blocks). For another machine, change `site.sh` and the `#SBATCH` lines; the
header of every job states its size and the estimate.

Estimated Vlasov work (node-hours, without the analysis and the scans): core 190, text 137, open 98, perf 43 (perf with its three repetitions).
The paper's scans have 412 points (238 stability, 107 Landau, 67 Weibel), the open stability scans 238 more; each
point is one process with 4 threads for minutes up to a few hours.

## Runs

### core: figures and tables

| job | nodes, time limit | purpose |
|---|---|---|
| `hydrogen_test1_EMmode` | 1, 16:00:00 | K1 and K4, tier R (Figs. fig:k1 and fig:k4, cutoff table): EM and Langmuir modes, B0 = 0. |
| `hydrogen_test2_LRmode` | 1, 16:00:00 | K2, tier R (Fig. fig:k2, cutoff table): high-frequency L and R modes. |
| `hydrogen_test3_Xmode` | 1, 16:00:00 | K3 and K5, tier R (Figs. fig:k3 and fig:k5, cutoff table): X mode and electron Bernstein modes. |
| `hydrogen_test6_lowfreqRmode` | 4, 1-06:30:00 | K6, tier R (Fig. fig:k6ref): low-frequency R mode (whistler). |
| `hydrogen_test1_EMmode_tierC` | 1, 1:30:00 | K1 and K4, tier C (Fig. fig:tierC a and d, Table tab:cutoffsC). |
| `hydrogen_test2_LRmode_tierC` | 1, 1:30:00 | K2, tier C (Fig. fig:tierC b, Table tab:cutoffsC). |
| `hydrogen_test3_Xmode_tierC` | 1, 1:30:00 | K3 and K5, tier C (Fig. fig:tierC c and e, Table tab:cutoffsC). |
| `hydrogen_test6_lowfreqRmode_tierC_dx2` | 1, 6:00:00 | K6 in tier C at 2 lambda_D (Fig. fig:tierC f). |
| `hydrogen_test1_EMmode_tierU_theta0.5` | 1, 2:30:00 | K1 and K4, tier U, theta = 1/2 (Fig. fig:tierU a and b). |
| `hydrogen_test1_EMmode_tierU_theta1` | 1, 2:30:00 | K1 and K4, tier U, theta = 1 (Fig. fig:tierU c and d). |
| `hydrogen_test2_LRmode_tierU_theta0.5_matched` | 1, 2:30:00 | K2, tier U, theta = 1/2 with the matched current prediction (Fig. fig:tierU e). |
| `hydrogen_test3_Xmode_tierU_theta0.5_matched_consistent` | 1, 2:30:00 | K3, tier U, theta = 1/2, matched current and consistent Gauss correction (Fig. fig:tierU f). |
| `hydrogen_test8a_lowfreqLmode_tierC_dx2_theta1` | 2, 13:30:00 | K8a in tier C at 2 lambda_D with theta = 1 (Fig. fig:k8a-tierC, warm-L comparison). |
| `hydrogen_test8b_lowfreqLmode_tierU_dx40_production` | 4, 1-20:30:00 | K8b production run, tier U (Fig. fig:k8b-tierU, cost breakdown of Sec. sec:breakdown). |
| `landau_damping_theta_0.5_1` | 1, 1:00:00 | Landau damping with the Gauss correction, theta = 0.5 (Fig. fig:landau). |
| `landau_damping_theta_0.5_wo` | 1, 1:00:00 | Landau damping without the Gauss correction, theta = 0.5 (Fig. fig:landau). |
| `landau_damping_theta_1.0_1` | 1, 1:00:00 | Landau damping with the Gauss correction, theta = 1.0 (Fig. fig:landau). |
| `landau_damping_theta_1.0_wo` | 1, 1:00:00 | Landau damping without the Gauss correction, theta = 1.0 (Fig. fig:landau). |
| `landau_compare` | 1, 1:00:00 | Fig. fig:landau: field energy of the four Landau runs and fitted damping rates. |
| `weibel_C1.0_DPF_square_LCCL` | 1, 2:30:00 | Weibel instability as Liu et al. Sec. 5.2 (Figs. fig:weibel-energy, -vdf, -cons). |
| `pos_low` | 1, 1:00:00 | Plasma opening switch, low density (Fig. fig:pos-low). |
| `pos_medium_fine` | 2, 1:00:00 | Plasma opening switch, medium density, 200 cells, correction of Eq. 45 (Fig. fig:pos-medium). |
| `pos_high` | 1, 1:00:00 | Plasma opening switch, high density, correction of Eq. 45 (Fig. fig:pos-high). |
| `pos_medium_fine_nogauss` | 2, 1:00:00 | Plasma opening switch, medium density, no correction (Fig. fig:pos-medium-nogauss). |
| `pos_high_nogauss` | 1, 1:00:00 | Plasma opening switch, high density, no correction (Fig. fig:pos-high-nogauss). |
| `single_harris_2d_paperdt_th055_localized` | 2, 8:00:00 | GEM reconnection as Liu et al. Sec. 5.4 (Figs. fig:gemflux, fig:gem-hall, fig:gem-jz). |

Figures from the scans (stability maps, AP maps): group `scans`, below. `paper_figures` collects all of them.

### text: runs whose outcome the text quotes

Several of these stop early, which is what the paper reports about them. Their jobs still analyse what was written
and then exit with Vlasiator's status.

| job | nodes, time limit | purpose |
|---|---|---|
| `hydrogen_test2_LRmode_tierU_theta0.5` | 1, 2:30:00 | K2, tier U, theta = 1/2 without the matched current: stops within 41 steps (Sec. sec:coarse15, tier U). |
| `hydrogen_test3_Xmode_tierU_theta0.5` | 1, 2:30:00 | K3, tier U, theta = 1/2 without the matched current: stops within 32 steps (Sec. sec:coarse15, tier U). |
| `hydrogen_test2_LRmode_tierU_theta1` | 1, 2:30:00 | K2, tier U, theta = 1: runs to the end (Sec. sec:coarse15, tier U). |
| `hydrogen_test3_Xmode_tierU_theta0.5_matched` | 1, 2:30:00 | K3, tier U, theta = 1/2, matched current, correction of Eq. 45: stops after 760 to 1070 steps, lower-hybrid band at 0.002 w_pe (Sec. sec:coarse15, tier U). |
| `hydrogen_test3_Xmode_tierU_theta0.5_matched_dt2` | 1, 4:30:00 | K3, tier U, theta = 1/2, matched, half the step, correction of Eq. 45: stops after 760 to 1070 steps, lower-hybrid band at 0.002 w_pe (Sec. sec:coarse15, tier U). |
| `hydrogen_test3_Xmode_tierU_theta0.5_matched_rot10` | 1, 2:30:00 | K3, tier U, theta = 1/2, matched, 10-degree substeps, correction of Eq. 45: stops after 760 to 1070 steps, lower-hybrid band at 0.002 w_pe (Sec. sec:coarse15, tier U). |
| `hydrogen_test3_Xmode_tierU_theta1` | 1, 2:30:00 | K3, tier U, theta = 1, correction of Eq. 45: stops after 760 to 1070 steps, lower-hybrid band at 0.002 w_pe (Sec. sec:coarse15, tier U). |
| `hydrogen_test3_Xmode_tierU_theta1_dt2` | 1, 4:30:00 | K3, tier U, theta = 1, half the step, correction of Eq. 45: stops after 760 to 1070 steps, lower-hybrid band at 0.002 w_pe (Sec. sec:coarse15, tier U). |
| `hydrogen_test6_lowfreqRmode_tierC` | 1, 3:00:00 | K6 at 4 lambda_D and w_pe dt = 0.5: fails after 266 steps (Sec. sec:k6). |
| `hydrogen_test8a_lowfreqLmode_tierC` | 1, 10:30:00 | K8a at 4 lambda_D and w_pe dt = 0.5: fails after 259 steps (Sec. sec:k8). |
| `hydrogen_test8a_lowfreqLmode_tierC_dx2` | 2, 13:00:00 | K8a at 2 lambda_D, theta = 1/2, Eq. 45: stops after w_pe t ~ 600, Langmuir band at k lambda_D = 0.15-0.27 (Sec. sec:k8). |
| `hydrogen_test8a_lowfreqLmode_tierC_dx2_consistent` | 2, 13:00:00 | K8a at 2 lambda_D, theta = 1/2, consistent correction: lasts to w_pe t = 2545 (Sec. sec:k8). |
| `hydrogen_test7_ionBernstein_tierU_dx60` | 1, 1-01:30:00 | K7, first run (w_pe dt = 11.6, theta = 1/2): stops at W_ci t ~ 34, E_x, E_y grow at 0.25 W_ci (Sec. sec:k7). |
| `hydrogen_test7_ionBernstein_tierU_dx60_dt7_accounting_wide` | 1, 12:30:00 | K7, second run (W_ce dt = 1.5, +-10 v_th,e, theta = 1/2): growth at 0.47 W_ci and its energy budget (Sec. sec:k7). |
| `hydrogen_test7_ionBernstein_tierU_dx60_dt7_accounting_wide_theta055` | 1, 12:30:00 | K7 with theta = 0.55: stable to W_ci t = 35, energy budget, X-mode segments in E_y (Sec. sec:k7). The paper's run used single-precision distributions; this DPF rerun should not lose the 5 % of electrons. |
| `hydrogen_test7_short_vdf_theta050` | 1, 1:30:00 | K7 short run (4286 steps) with theta = 0.50: electron loss and distributions (Sec. sec:k7). |
| `hydrogen_test7_short_vdf_theta055` | 1, 1:30:00 | K7 short run (4286 steps) with theta = 0.55: electron loss and distributions (Sec. sec:k7). |
| `k7_vdf_compare` | 1, 1:00:00 | Compares the distributions of the two short K7 runs (vdf_compare.py; Sec. sec:k7). |
| `hydrogen_test7_seed_velocity_noise` | 2, 14:00:00 | K7 with ion velocity-space noise a = 0.1: ion Bernstein bands in E_x (Sec. sec:k7); first cost breakdown (Sec. sec:breakdown). |
| `hydrogen_test8b_lowfreqLmode_tierU_dx40` | 4, 2-00:00:00 | K8b, first run (theta = 1/2, +-6 v_th): stops at W_ci t = 28 (Sec. sec:k8). |
| `restarttest_K1_tierU_A` | 1, 2:00:00 | Restart test, run A: K1 tier U, 2000 steps, recover file at step 1000 (Sec. sec:implementation). |
| `restarttest_K1_tierU_B` | 1, 2:00:00 | Restart test, run B: continues run A from its recover file at step 1000; compared bit for bit (compare_restart.py). |
| `pos_medium` | 1, 1:00:00 | Plasma opening switch, medium density on 100 cells: not enough cells (Sec. sec:pos). |
| `pos_high_dt_half` | 1, 1:00:00 | Plasma opening switch, high density, half the step: worse (Sec. sec:pos). |
| `pos_high_dt_eighth` | 1, 1:00:00 | Plasma opening switch, high density, an eighth of the step: worse (Sec. sec:pos). |
| `pos_high_dt_half_wide` | 4, 1:00:00 | Plasma opening switch, high density, half the step, wider electron mesh: leaves the mesh (Sec. sec:pos). |
| `pos_high_dt_half_wide_nogauss` | 4, 1:00:00 | Plasma opening switch, high density, half the step, no correction: independent of the step (Sec. sec:pos). |
| `pos_high_fine_nogauss` | 2, 1:00:00 | Plasma opening switch, high density on 200 cells, no correction: J_ey -0.66, front field 1.55e4 E0 (Sec. sec:pos). |
| `pos_high_consistent_potential` | 1, 1:00:00 | Plasma opening switch, high density, consistent correction without barrier and mask: fails within tens of steps (Sec. sec:pos). |
| `pos_high_consistent` | 1, 1:00:00 | Plasma opening switch, high density, consistent correction with the defaults: front sheath 2.4e4 E0 (Sec. sec:pos). |
| `pos_medium_fine_consistent` | 2, 1:00:00 | Plasma opening switch, medium density on 200 cells, consistent correction with the defaults (Sec. sec:pos). |
| `pos_medium_fine_matched` | 2, 1:00:00 | Plasma opening switch, medium density on 200 cells with the matched current: no difference (Sec. sec:pos). |

### open: runs the paper still needs

| job | nodes, time limit | purpose |
|---|---|---|
| `hydrogen_test7_ionBernstein_tierU_dx60_dt7_theta055_long` | 2, 1-03:00:00 | K7 full-length run (W_ci t = 150), theta = 0.55, DPF, charge-neutral density seed (todo in Sec. sec:k7). |
| `hydrogen_test7_ionBernstein_kilian_production_tierU` | 4, 1-07:30:00 | K7 production run with Kilian et al.'s physics, domain, duration and k range, tier U (todo in Sec. sec:k7). |
| `hydrogen_test8a_lowfreqLmode_tierC_dx2_consistent_wide` | 2, 16:00:00 | K8a at 2 lambda_D, theta = 1/2, consistent correction, +-10 v_th,e, small seed (todo (3) in Sec. sec:k8). |
| `hydrogen_test8a_lowfreqLmode_tierC_production` | 2, 15:00:00 | K8a production run in tier C with the K7/K8b settings (todo (1) in Sec. sec:k8). |
| `hydrogen_test8a_lowfreqLmode_tierU_dx20` | 1, 1:30:00 | K8a in tier U: 546 cells of 20 lambda_D, w_pe dt = 4, 1000 steps (todo (2) in Sec. sec:k8). |
| `pos_high_fine_consistent` | 2, 1:00:00 | Plasma opening switch, high density on 200 cells with the consistent correction (todo in Sec. sec:pos). |
| `single_harris_2d_paperdt_th055_localized_accounting` | 2, 8:00:00 | GEM as the paper's run (Eq. 45) with the energy budget: source of the P_z drift and the energy gain (todo in Sec. sec:reconnection). |
| `single_harris_2d_paperdt_th055_localized_consistent` | 2, 8:00:00 | GEM with the consistent Gauss correction, with the energy budget (todo in Sec. sec:discretedisp). |
| `weibel_C1.0_DPF_square_LCCL_accounting` | 1, 3:00:00 | Weibel run with the energy budget (todo in Sec. sec:liu-resolved). |
| `hydrogen_test1_EMmode_tierC_consistent` | 1, 1:30:00 | As hydrogen_test1_EMmode_tierC.cfg with the consistent Gauss correction (todo in Sec. sec:discretedisp: tests in the other K runs). |
| `hydrogen_test2_LRmode_tierC_consistent` | 1, 1:30:00 | As hydrogen_test2_LRmode_tierC.cfg with the consistent Gauss correction (todo in Sec. sec:discretedisp: tests in the other K runs). |
| `hydrogen_test3_Xmode_tierC_consistent` | 1, 1:30:00 | As hydrogen_test3_Xmode_tierC.cfg with the consistent Gauss correction (todo in Sec. sec:discretedisp: tests in the other K runs). |
| `hydrogen_test6_lowfreqRmode_tierC_dx2_consistent` | 1, 6:00:00 | As hydrogen_test6_lowfreqRmode_tierC_dx2.cfg with the consistent Gauss correction (todo in Sec. sec:discretedisp: tests in the other K runs). |
| `hydrogen_test1_EMmode_tierU_theta0.5_consistent` | 1, 2:30:00 | As hydrogen_test1_EMmode_tierU_theta0.5.cfg with the consistent Gauss correction (todo in Sec. sec:discretedisp: tests in the other K runs). |
| `hydrogen_test1_EMmode_tierU_theta1_consistent` | 1, 2:30:00 | As hydrogen_test1_EMmode_tierU_theta1.cfg with the consistent Gauss correction (todo in Sec. sec:discretedisp: tests in the other K runs). |
| `hydrogen_test2_LRmode_tierU_theta0.5_matched_consistent` | 1, 2:30:00 | As hydrogen_test2_LRmode_tierU_theta0.5_matched.cfg with the consistent Gauss correction (todo in Sec. sec:discretedisp: tests in the other K runs). |
| `hydrogen_test2_LRmode_tierU_theta1_consistent` | 1, 2:30:00 | As hydrogen_test2_LRmode_tierU_theta1.cfg with the consistent Gauss correction (todo in Sec. sec:discretedisp: tests in the other K runs). |

Scans in this group: the stability scan with the consistent Gauss correction, at rest and drifting
(`scans/stability_*_consistent`).

### perf: scaling (Sec. sec:scaling, Table tab:systems)

`rerun.sh perf` submits each job three times (`REP=1..3`, run directories `<job>_r<REP>`), one after another
(`--dependency=singleton`), with `PHIPROF_PRINTS=groups,full` for complete timer tables. The weak-scaling point on
four nodes is `k8b_strong_n4`.

| job | nodes, time limit | purpose |
|---|---|---|
| `k8b_strong_n1` | 1, 4:00:00 | Strong scaling of K8b (2732 cells, 2000 steps) on 1 node(s); run 3 times by rerun.sh (REP=1..3). |
| `k8b_strong_n2` | 2, 2:30:00 | Strong scaling of K8b (2732 cells, 2000 steps) on 2 node(s); run 3 times by rerun.sh (REP=1..3). |
| `k8b_strong_n4` | 4, 1:30:00 | Strong scaling of K8b (2732 cells, 2000 steps) on 4 node(s); run 3 times by rerun.sh (REP=1..3). |
| `k8b_strong_n8` | 8, 1:00:00 | Strong scaling of K8b (2732 cells, 2000 steps) on 8 node(s); run 3 times by rerun.sh (REP=1..3). |
| `k8b_weak_n1` | 1, 2:00:00 | Weak scaling of K8b: 683 cells (683 per node), 2000 steps, on 1 node(s); the 4-node point is k8b_strong_n4. Run 3 times by rerun.sh (REP=1..3). |
| `k8b_weak_n2` | 2, 2:00:00 | Weak scaling of K8b: 1366 cells (683 per node), 2000 steps, on 2 node(s); the 4-node point is k8b_strong_n4. Run 3 times by rerun.sh (REP=1..3). |
| `k8b_weak_n8` | 8, 2:00:00 | Weak scaling of K8b: 5464 cells (683 per node), 2000 steps, on 8 node(s); the 4-node point is k8b_strong_n4. Run 3 times by rerun.sh (REP=1..3). |

### scans

| scan directory | script | settings | paper |
|---|---|---|---|
| `scans/stability_rest` | `scans/stability/place_runs.sh` | `--drift-va 1e-3` | Fig. fig:stability, left |
| `scans/stability_drift` | `scans/stability/place_runs.sh` | default drift 6.93 v_A | Fig. fig:stability, right |
| `scans/landau_apmap_theta05` | `scans/landau_apmap/place_landau_runs.sh` | theta = 1/2 | Fig. fig:apmap, top |
| `scans/landau_apmap_theta1` | `scans/landau_apmap/place_landau_runs.sh` | `--theta 1` | Fig. fig:apmap, bottom |
| `scans/weibel_apmap_theta05` | `scans/weibel_apmap/place_weibel_runs.sh` | theta = 1/2 | Fig. fig:apmap-weibel, left |
| `scans/weibel_apmap_theta1` | `scans/weibel_apmap/place_weibel_runs.sh` | `--theta 1` | Fig. fig:apmap-weibel, right |
| `scans/stability_rest_consistent`, `scans/stability_drift_consistent` | `scans/stability/place_runs.sh` | `--gauss-consistent 1` | open item of Sec. sec:stability |

The built-in point lists are the paper's grids: for the stability scan dx/lambda_De = 1, 2, 4, ..., 512 and
omega_pe dt = 0.0625 ... 5.0 (238 points at rest and drifting together), for the Landau map 58 points with
theta = 1/2 and 49 with theta = 1 (alpha_0 = 0.002 in the column at 16 lambda_De, as in the paper), for the Weibel map
36 and 31; points beyond the translation Courant limit are skipped. Each scan is one job array, at most
`SCAN_MAX_PARALLEL` points at a time. `scan_overview` draws the maps and the tables when the arrays are done, and
the iterations of both linear solves per point (`solver_iterations.py`), the data for Sec. sec:solverconv; the solve times per point are in its `phiprof_0.txt`.

## Differences from the runs in the paper

The configurations are those of the paper. The code is the LCCL branch as it is now, and some results depended on
builds that no longer exist, so not everything will come out bit for bit:

- Solver name: configurations made on `ES_FS` said `fieldsolver.method = AP`; here they say `LCCL`. The stability
  maps were made on `ES_FS` with the IPShock patch, the GEM run on 69827f6 with an uncommitted patch; both are now
  part of the branch.
- Gauss's law correction: configurations from before the consistent correction became the default pin
  `gaussLawConsistent = 0` (Eq. 45), as the paper's runs had it. The consistent runs of the paper filtered the
  residual (patches 0002/0003), the branch filters the potential; in a uniform plasma (all K tests) the two are the
  same. For the plasma opening switch the statements about the consistent correction "on its own" come from that
  earlier form; `pos_high_consistent_potential` is its closest current equivalent (no barrier, no uniformity mask).
- Push-field correction: off everywhere (the branch default). The K8a run at 2 lambda_D with Eq. 45 had it on
  (Sec. sec:k8), and some tier-C runs may have had it on (open item of Sec. sec:coarse15); these reruns settle it.
- Initial field: the branch solves the initial periodic Poisson problem with BoomerAMG (f4057664). Runs made before
  that commit on periodic grids whose length is not a power of two (the tier-C K runs, for example) started with a
  field that did not quite match the seeded charge.
- Single precision: the K7 run with theta = 0.55 (which lost about 5 % of its electrons) and the two short K7 runs
  of the paper used single-precision distributions; here they run in double precision, which loses electrons twenty
  to forty times more slowly. K4 was a double-precision repeat of K1; here K1 and K4 are the same run.
- Not included, because the code they need is not in the branch: the K7 run with the time-averaged current
  prediction (option withdrawn), `pos_high_consistent_barrier` (residual filter, removed), the Landau run without
  the remap limiter, and the Weibel energy numbers of an uncommitted patch (the accounting run replaces them).
- Not included: the GEM conservation figure (fig:gem-cons; its plotting script is not in the tree), the comparisons
  with the hybrid solver and with eVlasiator (plan items of Secs. sec:k6 and sec:tts; they need choices
  of resolution and set-up that the paper does not make yet), and the stability scan "at the parameters of the K
  tests" (not specified).
- Reference overlays: the curves of Liu et al. in the plasma-opening-switch and GEM figures are digitised data
  that is not in the repository; with the files in `inputs/` the analysis adds them (`inputs/README.md`).
- Plot settings: the ranges, colour spans and panel labels of the k-omega figures were read off the paper's images;
  the Blackman-Harris window and the gnuplot colour map are set in `lib.sh` (`disp`). The cutoffs (`cutoffs`) use the
  temporal window only, as Appendix app:kw says, with Dispersion.py's default Hamming shape;
  the appendix does not name the shape the tables used.

## Semi-analytic scripts (`analysis/theory/`)

They need only numpy and scipy, run in seconds and print their results:

| script | paper |
|---|---|
| `ap_dispersion_check.py` | Eq. (ampfactor) against the AP update applied step by step |
| `longitudinal_gauss_dispersion.py` | Langmuir mode with the Gauss's law correction (Sec. sec:discretedisp) |
| `gauss_correction_timedomain.py` | Eq. 45 against the consistent correction in the time domain |
| `magnetised_rotation_stability.py` | implicit push in the RME against exact gyration (Sec. sec:discretedisp) |
| `current_prediction_modes.py` | matched against time-averaged current prediction (Sec. sec:k7) |
| `magnetised_modes_ions.py` | lower-hybrid branch of the tier-U K3 run |
| `warm_lmode_k8a.py` | kinetic L mode for K8a (Sec. sec:k8) |
| `ion_bernstein.py` | ion Bernstein reference curves for K7 |
| `kilian_params.py` | SI parameters and cost estimates of the Kilian et al. tests (Appendix app:params, Table tab:estimates) |

    for f in analysis/theory/*.py; do python3 "$f" > "${f%.py}.txt"; done
