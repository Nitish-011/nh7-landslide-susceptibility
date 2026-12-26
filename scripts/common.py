"""Shared helpers: data loading, spatial block CV with exclusion buffer, metrics."""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

DATA = os.environ.get("NH7_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "derived", "nh7_labelled_points.csv"))

TERRAIN8 = ["dem_elev_m", "dem_slope_deg", "dem_aspect_cos", "dem_aspect_sin",
            "dem_relief_300m", "dem_slope_max_210m", "dem_tpi_300m", "dem_curvature"]
LITH = ["lithology_berinag_chamoli_nagnithank", "lithology_mandhali_bijni",
        "lithology_kauriyala_krol_cde", "lithology_infra_krol"]
ROAD = ["near_widened_100m"]
TAB13 = TERRAIN8 + LITH + ROAD


def load():
    d = pd.read_csv(DATA)
    return d


def haversine_matrix(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1)[:, None], np.radians(lat2)[None, :]
    dl = np.radians(lon2)[None, :] - np.radians(lon1)[:, None]
    dp = p2 - p1
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def make_blocks(d, k):
    """Contiguous blocks of (nearly) equal size ordered along the corridor."""
    order = np.argsort(d["along_km"].values, kind="stable")
    blocks = np.empty(len(d), int)
    for b, idx in enumerate(np.array_split(order, k)):
        blocks[idx] = b
    return blocks


def folds(d, blocks, buffer_km=2.0, mode="euclid"):
    """Yield (train_idx, test_idx) with training points within buffer_km of any
    test point removed. mode='euclid' uses great-circle distance; 'along' uses along_km."""
    lat, lon, al = d["latitude"].values, d["longitude"].values, d["along_km"].values
    for b in np.unique(blocks):
        te = np.where(blocks == b)[0]
        tr = np.where(blocks != b)[0]
        if buffer_km > 0:
            if mode == "euclid":
                dist = haversine_matrix(lat[tr], lon[tr], lat[te], lon[te]).min(1)
            else:
                dist = np.abs(al[tr][:, None] - al[te][None, :]).min(1)
            tr = tr[dist > buffer_km]
        yield tr, te


def random_folds(n, k, seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    for te in np.array_split(perm, k):
        tr = np.setdiff1d(np.arange(n), te)
        yield tr, np.sort(te)


def evaluate(y, oof, blocks):
    per_block = [roc_auc_score(y[blocks == b], oof[blocks == b]) for b in np.unique(blocks)]
    return dict(block_mean=float(np.mean(per_block)), block_sd=float(np.std(per_block, ddof=1)),
                per_block=per_block, pooled=float(roc_auc_score(y, oof)),
                prauc=float(average_precision_score(y, oof)), brier=float(brier_score_loss(y, oof)))
