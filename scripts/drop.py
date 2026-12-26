import os
import sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_all import *
res = {}
for name, drop in [("no_elev", ["dem_elev_m"]), ("no_lith", LITH), ("no_road", ROAD), ("slope_relief_only", None)]:
    feats = ["dem_slope_deg", "dem_relief_300m"] if drop is None else [f for f in TAB13 if f not in drop]
    for kind in ["rf", "gbm", "lr"]:
        bms = [evaluate(y, cv(kind, feats, s), BLOCKS6) for s in ([0] if kind == "lr" else range(5))]
        res[f"{name}_{kind}"] = dict(block_mean=float(np.mean([r["block_mean"] for r in bms])), pooled=float(np.mean([r["pooled"] for r in bms])))
        print(name, kind, round(res[f"{name}_{kind}"]["block_mean"], 3), round(res[f"{name}_{kind}"]["pooled"], 3), flush=True)
json.dump(res, open(OUT + "/drop.json", "w"), indent=1)
