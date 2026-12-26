import os
import sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_all import *
for nm, fs in [("LR2", ["dem_slope_deg", "dem_relief_300m"]), ("LR1slope", ["dem_slope_deg"])]:
    oof = cv("lr", fs, 0); np.save(f"{OUT}/oof_{nm}_s0.npy", oof)
    r = evaluate(y, oof, BLOCKS6); print(nm, round(r["block_mean"],3), round(r["pooled"],3), np.round(r["per_block"],3))
