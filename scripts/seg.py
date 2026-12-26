"""Assign points to the 18 named segments (nearest route vertex) and compare OOF predictions with observed density."""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, haversine_matrix
from scipy.stats import spearmanr
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "intermediate")
SEG = os.environ.get("NH7_SEGMENTS", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "derived", "nh7_route_vertices.csv"))
d = load(); y = d.label.values
route = pd.read_csv(SEG)
dist = haversine_matrix(d.latitude.values, d.longitude.values, route.latitude.values, route.longitude.values)
# route vertices in order; segment boundaries from score_segments.py (start/end coordinates of the 18 segments)
STARTS = [(30.1158, 78.2853), (30.1361, 78.3898), (30.1133, 78.4387), (30.0751, 78.5014), (30.1460, 78.5993), (30.2106, 78.6793),
          (30.2177, 78.7452), (30.2228, 78.7841), (30.2416, 78.8534), (30.2851, 78.9821), (30.2890, 79.1552), (30.2599, 79.2194),
          (30.2880, 79.2576), (30.3290, 79.3210), (30.4055, 79.3536), (30.4129, 79.3937), (30.4308, 79.4292), (30.5294, 79.5284),
          (30.5561, 79.5617)]
rl, ro = route.latitude.values, route.longitude.values
cum = np.r_[0, np.cumsum(haversine_matrix(rl[:-1], ro[:-1], rl[1:], ro[1:]).diagonal())]
bpos = [cum[haversine_matrix(np.array([a]), np.array([b]), rl, ro).argmin()] for a, b in STARTS]
ppos = cum[dist.argmin(1)]
d["seg"] = np.clip(np.searchsorted(bpos, ppos, side="right"), 1, 18)
out_route_km = float(cum[-1]); seg_len_route = np.diff(bpos)
d["dmin_m"] = dist.min(1) * 1000
length = [17.43, 6.83, 13.86, 32.51, 14.94, 12.47, 4.95, 9.42, 23.64, 22.49, 9.56, 6.07, 13.15, 13.05, 5.24, 6.74, 28.68, 6.33]
slides_t1 = [23, 20, 36, 96, 44, 7, 4, 1, 17, 4, 3, 4, 2, 9, 0, 4, 32, 3]
out = {"max_dist_to_route_m": float(d.dmin_m.max()), "route_km": out_route_km, "seg_len_route": [round(float(x), 2) for x in seg_len_route]}
models = {"RF-13 (C2)": [f"{R}/infold_C2_RF13_s{s}.npy" for s in range(3)],
          "LR slope+relief (C11)": [f"{R}/oof_LR2_s0.npy"],
          "MI-CNN (C3)": [f"{R}/oof_C3_MICNN_s{s}.npy" for s in range(10)]}
g = d.groupby("seg").agg(n=("label", "size"), slides=("label", "sum"))
g["length_km"] = length; g["density"] = g.slides / g.length_km; g["slides_table1"] = slides_t1
rows = {}
for name, fs in models.items():
    fs = [f for f in fs if os.path.exists(f)]
    if not fs:
        continue
    p = np.mean([np.load(f) for f in fs], 0); d["p"] = p
    g[name] = d.groupby("seg").p.mean()
    r, pv = spearmanr(g[name], g.density)
    rows[name] = dict(rho=float(r), p=float(pv), n_runs=len(fs))
out["spearman_vs_density"] = rows
out["table"] = g.reset_index().round(4).to_dict(orient="records")
out["counts_match_table1"] = bool((g.slides.values == np.array(slides_t1)).all())
json.dump(out, open(f"{R}/segments.json", "w"), indent=1)
print(g.round(3).to_string()); print(json.dumps({k: v for k, v in out.items() if k != "table"}, indent=1))
