# Legacy script (provenance only)

`run_experiments_first_version.py` is the experiment script of the first version of the analysis. It defines the CNN architecture and the DEM-patch rule used in the paper; `../cnn.py` and `../make_patches.py` reproduce them exactly inside the revised evaluation protocol (spatial folds with a great-circle buffer, ten seeds, in-fold calibration).

Its own outputs (single runs, Platt scaling fitted on held-out chunks) are superseded by the revised analysis and are not reported in the paper. It is kept so that readers can trace where the architecture and patch rule come from.
