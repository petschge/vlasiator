#!/bin/bash
# Collect the figure files of the white paper (main.tex, figs/) from the run directories in RUNS, under the
# paper's file names, into the current directory; overview figures are tiled from their panels. Called by
# jobs/paper_figures.job; can be run by hand: paper_figures.sh RUNS WP
RUNS=$1; WP=$2
missing=0
take() {   # PAPER_NAME SOURCE (relative to RUNS)
   mkdir -p "$(dirname "$1")"
   if [ -f "$RUNS/$2" ]; then cp "$RUNS/$2" "$1"; else echo "missing for $1: $2"; missing=$((missing + 1)); fi
}
tile() {   # PAPER_NAME COLUMNS SOURCE ...
   local out=$1 cols=$2 s src=(); shift 2
   for s in "$@"; do src+=("$RUNS/$s"); done
   python3 "$WP/analysis/tile.py" "$out" --cols "$cols" "${src[@]}" || missing=$((missing + 1))
}
K1=hydrogen_test1_EMmode; K2=hydrogen_test2_LRmode; K3=hydrogen_test3_Xmode; K6=hydrogen_test6_lowfreqRmode
take k1_kEz_zoom.png          $K1/plots/zoom_kEz.png
take k1_kEz_full.png          $K1/plots/full_kEz.png
take k2_kEleft_zoom.png       $K2/plots/left_kEleft.png
take k2_kEright_zoom.png      $K2/plots/right_kEright.png
take k3_kEy_zoom.png          $K3/plots/zoom_kEy.png
take k4_kEx_zoom.png          $K1/plots/langmuir_kEx.png
take k5_kEx_re.png            $K3/plots/bernstein_kEx.png
take k6_kEright.png           $K6/plots/whistler_kEright.png
take landau_comparison.png    landau_compare/plots/landau_comparison.png
W=weibel_C1.0_DPF_square_LCCL/plots
take weibel_energy.png        $W/weibel_fig2.png
take weibel_vdf.png           $W/weibel_fig4.png
take weibel_conservation.png  $W/weibel_fig3.png
take stability_nodrift.png    scan_overview/stability_rest.png
take stability_drift.png      scan_overview/stability_drift.png
tile tierC_overview.png 3 ${K1}_tierC/plots/grid_kEz.png ${K2}_tierC/plots/right_kEright.png ${K3}_tierC/plots/zoom_kEy.png \
     ${K1}_tierC/plots/langmuir_kEx.png ${K3}_tierC/plots/bernstein_kEx.png ${K6}_tierC_dx2/plots/whistler_kEright.png
tile tierU_overview.png 3 ${K1}_tierU_theta0.5/plots/grid_a_kEz.png ${K1}_tierU_theta0.5/plots/grid_b_kEx.png \
     ${K1}_tierU_theta1/plots/grid_kEz.png ${K1}_tierU_theta1/plots/phys_kEx.png \
     ${K2}_tierU_theta0.5_matched/plots/phys_kEright.png ${K3}_tierU_theta0.5_matched_consistent/plots/phys_kEy.png
B=hydrogen_test8b_lowfreqLmode_tierU_dx40_production/plots
take k8b/k8b_tierU_kEleft.png  $B/left_kEleft.png
take k8b/k8b_tierU_kEright.png $B/right_kEright.png
A=hydrogen_test8a_lowfreqLmode_tierC_dx2_theta1/plots
tile k8a_tierC_theta1.png 2 $A/left_kEleft.png $A/right_kEright.png
take weibel_apmap_theta05.png scan_overview/weibel_apmap_theta05.png
take weibel_apmap_theta1.png  scan_overview/weibel_apmap_theta1.png
take landau_apmap_theta05.png scan_overview/landau_apmap_theta05.png
take landau_apmap_theta1.png  scan_overview/landau_apmap_theta1.png
take pos_low.png              pos_low/plots/pos_low.png
take pos_medium.png           pos_medium_fine/plots/pos_medium.png
take pos_high.png             pos_high/plots/pos_high.png
take pos_medium_nogauss.png   pos_medium_fine_nogauss/plots/pos_medium_nogauss.png
take pos_high_nogauss.png     pos_high_nogauss/plots/pos_high_nogauss.png
G=single_harris_2d_paperdt_th055_localized/plots
take gem_psi.png              $G/psi.png
take gem_bz_uze.png           $G/fig9.png
take gem_jz.png               $G/fig10.png
echo "gem_conservation.png: not produced here (its plotting script is not in the branch; README.md)"
# cutoff tables (tier R and tier C)
for r in $K1 $K2 $K3 ${K1}_tierC ${K2}_tierC ${K3}_tierC; do take "tables/${r}_cutoffs.txt" "$r/plots/cutoffs_cutoffs.txt"; done
echo "$missing figure files missing"
