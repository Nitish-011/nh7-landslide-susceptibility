#!/usr/bin/env bash
# Full pipeline. Run from the repository root: bash run_all.sh
set -e
cd "$(dirname "$0")/scripts"
# python make_patches.py            # optional: rebuild DEM patches (needs data/raw/dem tiles)
for s in seeds calib sampling importance m1 tuning; do python run_all.py "$s"; done
python drop.py
python lr2.py
python cnn_worker.py 0 1
python stats.py
python seg.py
python fig2.py
python fig_extra.py
python fig_final.py
python fig_diagrams.py
python export_results.py
echo "Done. Tables in results/tables, figures in figures/."
