#!/bin/bash
# Maps of the scans in RUNS/scans (stability, Landau and Weibel AP maps) and the solver iterations over them,
# into the current directory. Called by jobs/scan_overview.job; can be run by hand: scan_overview.sh RUNS WP
RUNS=$1; WP=$2
S=$WP/scans
for d in "$RUNS"/scans/*/; do
   n=$(basename "$d")
   ls "$d"/*/run.json > /dev/null 2>&1 || { echo "$n: no results yet"; continue; }
   case $n in
      stability_*)
         python3 "$S/stability/stability_overview.py" "$d"/*/run.json --out "$n.png" > "$n.txt" 2>&1 ;;
      landau_apmap_*)
         python3 "$S/landau_apmap/landau_apmap_overview.py" "$d"/*/run.json --out "$n.png" > "$n.txt" 2>&1
         python3 "$S/landau_apmap/landau_apmap_table.py" "$d"/*/run.json --csv "$n.csv" >> "$n.txt" 2>&1 ;;
      weibel_apmap_*)
         python3 "$S/weibel_apmap/weibel_apmap_overview.py" "$d"/*/run.json --out "$n.png" > "$n.txt" 2>&1
         python3 "$S/weibel_apmap/weibel_apmap_table.py" "$d"/*/run.json --csv "$n.csv" >> "$n.txt" 2>&1 ;;
      *) echo "$n: unknown scan"; continue ;;
   esac
   python3 "$WP/analysis/solver_iterations.py" "$d"/*/ --csv "${n}_solver_iterations.csv" \
      --plot "${n}_solver_iterations.png" > "${n}_solver_iterations.txt" 2>&1
   echo "$n: $(ls "$d"/*/run.json | wc -l) points"
done
