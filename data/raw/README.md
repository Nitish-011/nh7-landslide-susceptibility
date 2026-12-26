# Raw third-party data (not included)

These are only needed to rebuild the derived data from scratch.

1. **Landslide inventory, lithology, faults and widened road sections**: Mey, J., Guntu, R. K., Plakias, A., Silva de Almeida, I., and Schwanghart, W. (2024). More than one landslide per road kilometer – surveying and modeling mass movements along the Rishikesh–Joshimath (NH-7) highway, Uttarakhand, India. Natural Hazards and Earth System Sciences, 24, 3207–3223. https://doi.org/10.5194/nhess-24-3207-2024 (see the article's supplement).

2. **Copernicus GLO-30 DEM**: the patches were cut from `dem_wgs84.tif`, the mosaic of the two 1° tiles that cover the corridor (WGS84). To rebuild the patches, download the two tiles, merge them (for example `gdal_merge.py -o dem_wgs84.tif <tile1> <tile2>`), place `dem_wgs84.tif` in `data/raw/dem/` and run `scripts/make_patches.py`:
   - https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N30_00_E078_00_DEM/Copernicus_DSM_COG_10_N30_00_E078_00_DEM.tif
   - https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N30_00_E079_00_DEM/Copernicus_DSM_COG_10_N30_00_E079_00_DEM.tif

3. **OpenStreetMap**: NH-7 road centreline and waterways, via the Overpass API (https://overpass-api.de).

4. **CHIRPS v2.0** daily rainfall (https://www.chc.ucsb.edu/data/chirps) and **Open-Meteo** forecasts (https://open-meteo.com): used by the prototype only, not by the models in this repository.
