# Data

## derived/nh7_labelled_points.csv

1,236 points along NH-7 (Rishikesh–Joshimath): 309 road-blocking landslides from the post-monsoon 2022 survey of Mey et al. (2024) (label = 1) and 927 background points on the road centreline at least 250 m from any landslide (label = 0). One row per point. Coordinates are WGS84 (EPSG:4326).

| Column | Description | Used in the paper |
|---|---|---|
| label | 1 = landslide, 0 = background | yes |
| source | `mey_2024_inventory` or `road_background` | — |
| latitude, longitude | point location (decimal degrees, WGS84) | yes |
| landslide_id | identifier in the Mey et al. inventory (landslides only) | — |
| elevation_m_inventory | elevation reported in the inventory (landslides only) | — |
| dist_coarse_km | distance to a simplified corridor line used to order points (km) | sampling check only (Section 7.7) |
| along_km | position of the point projected onto that corridor line, from the Rishikesh end (km) | defines blocks and 5-km chunks |
| dist_ref_km | distance to the road reference line used to place points (km) | sampling check only (Section 7.7) |
| elevation_m, slope_deg, aspect_sin, aspect_cos, local_relief_m | terrain of the earlier prototype, from the Open-Meteo 90-m elevation service | no |
| block_id | spatial cross-validation block (0–5 = B1–B6, from the Rishikesh end; 206 points each) | yes |
| dem_elev_m | elevation, Copernicus GLO-30 (m) | yes (terrain) |
| dem_slope_deg | slope, Horn's method on the 30-m grid (degrees) | yes (terrain) |
| dem_slope_max_210m | maximum slope within 210 m (degrees) | yes (terrain) |
| dem_aspect_sin, dem_aspect_cos | sine and cosine of aspect | yes (terrain) |
| dem_curvature | curvature | yes (terrain) |
| dem_relief_300m | local relief within 300 m (m) | yes (terrain) |
| dem_tpi_300m | topographic position index over 300 m (m) | yes (terrain) |
| dist_stream_km, dist_river_km | distance to OpenStreetMap streams / rivers (km) | no |
| lithology_berinag_chamoli_nagnithank, lithology_mandhali_bijni, lithology_kauriyala_krol_cde, lithology_infra_krol | 1 if the point lies in this lithological unit (Mey et al. supplementary geology); all 0 = other units (reference category, 298 points) | yes (lithology) |
| dist_fault_km | distance to mapped faults (km) | no |
| near_widened_100m | 1 if within 100 m of a widened road section (Mey et al. supplementary roads) | yes (road widening) |

The 13 tabular features of the paper are the 8 `dem_*` terrain columns, the 4 lithology columns and `near_widened_100m`. Distances were computed in UTM zone 44N (EPSG:32644).

## derived/nh7_patches_33x33.npz

Array `p`, shape (1236, 1, 33, 33), float32, one patch per row of the labelled table (same order). Each patch is the 33×33 window of Copernicus GLO-30 elevation (about 1 km × 1 km) centred on the cell containing the point, minus the centre elevation, divided by 200 m and clipped to [−3, 3]. Built by `scripts/make_patches.py` from `dem_wgs84.tif` (see `raw/README.md`) with the same rule as the original experiment code; every patch is identical to the original patch file of the study.

## derived/nh7_route_vertices.csv

4,950 ordered vertices (longitude, latitude) of the NH-7 route from Rishikesh to Joshimath, from OpenStreetMap, as used by the earlier prototype. `scripts/seg.py` uses it with the 18 segment start coordinates to assign points to segments (Table 9). © OpenStreetMap contributors, ODbL.

## raw/

The original third-party data are not redistributed here; see `raw/README.md` for where to obtain them.
