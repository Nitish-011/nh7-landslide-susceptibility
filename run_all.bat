@echo off
REM Full pipeline. Run from the repository root: run_all.bat
cd /d "%~dp0scripts"
REM python make_patches.py   (optional: rebuild DEM patches; needs data\raw\dem tiles)
for %%s in (seeds calib sampling importance m1 tuning) do python run_all.py %%s || exit /b 1
python drop.py || exit /b 1
python lr2.py || exit /b 1
python cnn_worker.py 0 1 || exit /b 1
python stats.py || exit /b 1
python seg.py || exit /b 1
python fig2.py || exit /b 1
python fig_extra.py || exit /b 1
python fig_final.py || exit /b 1
python fig_diagrams.py || exit /b 1
python export_results.py || exit /b 1
echo Done. Tables in results\tables, figures in figures\.
