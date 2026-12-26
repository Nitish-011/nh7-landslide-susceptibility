"""Build the 33x33 relative-elevation DEM patches used by the CNN (Branch A).

Input : data/raw/dem/dem_wgs84.tif - the Copernicus GLO-30 mosaic of tiles N30E078 and N30E079
        (WGS84) used in the study. It can be recreated by merging the two tiles listed in
        data/raw/README.md (e.g. `gdal_merge.py -o dem_wgs84.tif <tile1> <tile2>`).
Output: data/derived/nh7_patches_33x33.npz, array "p" of shape (1236, 1, 33, 33), float32,
        rows in the same order as data/derived/nh7_labelled_points.csv.

Patch rule (identical to the original experiment code): the 33x33 window centred on the DEM
cell containing the point (about 1 km x 1 km), cells outside the raster filled with the
centre value, elevation minus the centre elevation, divided by 200 m and clipped to [-3, 3].
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEM = os.environ.get("NH7_DEM", os.path.join(ROOT, "data", "raw", "dem", "dem_wgs84.tif"))
OUT = os.path.join(ROOT, "data", "derived", "nh7_patches_33x33.npz")
HALF = 16


def main():
    import rasterio
    from rasterio.windows import Window
    if not os.path.exists(DEM):
        sys.exit(f"DEM not found: {DEM}. See data/raw/README.md.")
    d = load()
    n = 2 * HALF + 1
    P = np.zeros((len(d), 1, n, n), np.float32)
    with rasterio.open(DEM) as ds:
        rows, cols = rasterio.transform.rowcol(ds.transform, d.longitude.values, d.latitude.values)
        for i, (r, c) in enumerate(zip(rows, cols)):
            w = ds.read(1, window=Window(c - HALF, r - HALF, n, n), boundless=True, fill_value=np.nan).astype(np.float32)
            ctr = w[HALF, HALF]
            if np.isnan(ctr):
                ctr = np.nanmean(w) if np.isfinite(w).any() else 0.0
            w = np.where(np.isnan(w), ctr, w) - ctr
            P[i, 0] = np.clip(w / 200.0, -3, 3)
    np.savez_compressed(OUT, p=P)
    print(f"saved {OUT}  shape {P.shape}")


if __name__ == "__main__":
    main()
