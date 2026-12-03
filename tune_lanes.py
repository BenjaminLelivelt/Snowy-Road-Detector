"""Choose the road model's settings on the DEVELOPMENT photos only, with leave-one-out.

    python tune_lanes.py          -> results/lanes_final/tuning.csv, tuning_summary.json

For each edge map (raw / shadows removed) separately:
  1. Run every setting in GRID on the 10 development photos (data/road_edges.json).
  2. Leave-one-out: for each photo, pick the best setting on the other 9 and score it on
     the one left out. This estimates how well "tune, then use" works on a new photo.
  3. The final setting is the best one on all 10. Copy it into ROAD_PARAMS in
     shadow/lanes.py.

The held-out test photos (data/road_edges_test.json) are not read here.

Objective: mean road-edge error with each edge's error capped at 30% of the width
(lower is better), so one hopeless photo does not dominate the choice.
"""
import csv
import itertools
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np

from shadow import classify as C
from shadow import lanes as L

GRID = dict(
    sigma=[2.5, 3.5],
    seg_top=[0.30, 0.45],
    w_con=[0.0, 0.5],
    w_reg=[2.0, 4.0],
    low_pow=[0.0],
    clutter_max=[1.0, 0.15],
    use_ground=[0, 1],
    center_tol=[0.0, 0.15, 0.30],
)
CAP = 0.30
# the settings chosen by the previous round (before the ground mask and camera tolerance)
PREVIOUS = {"raw": dict(sigma=2.5, seg_top=0.30, w_con=0.0, w_reg=2.0, low_pow=0.0, clutter_max=1.0, use_ground=0, center_tol=0.0),
            "clean": dict(sigma=2.5, seg_top=0.45, w_con=0.5, w_reg=4.0, low_pow=0.0, clutter_max=0.15, use_ground=0, center_tol=0.0)}
_DATA = {}


def load_dev():
    C.load_params()
    gt = json.load(open("data/road_edges.json"))
    data = {}
    for name, g in gt.items():
        if name.startswith("_") or "skip" in g:
            continue
        d = C.compute(cv2.imread(f"data/snow_web/{name}.jpg"))
        data[name] = (d["img"], C.label_map(d, "full_vote"), g)
    return data


def _init(data):
    _DATA.update(data)


def run(args):
    """Errors (left, right) on every development photo for one setting and one edge map."""
    variant, p = args
    errs = {}
    for name, (img, lab, g) in _DATA.items():
        h, w = img.shape[:2]
        e = L.coarse_edges(img, p["sigma"])
        if variant == "clean":
            e = L.transfer_shadow_labels(e, lab, C.SHADOW, C.OBJECT)
        r = L.road_model(img, e, **p)
        errs[name] = [L.boundary_error(r[k], g[k], g["vp"], h, w) for k in ("left", "right")]
    return variant, p, errs


def objective(errs, names):
    v = [min(e, CAP) for n in names for e in errs[n] if e is not None]
    return float(np.mean(v))


def found(errs, names, t=0.05):
    return sum(e < t for n in names for e in errs[n] if e is not None)


def main():
    data = load_dev()
    names = sorted(data)
    keys = list(GRID)
    settings = [dict(zip(keys, v)) for v in itertools.product(*GRID.values())]
    jobs = [(var, p) for var in ("raw", "clean") for p in settings]
    print(f"{len(settings)} settings x 2 edge maps on {len(names)} development photos")
    with Pool(os.cpu_count(), initializer=_init, initargs=(data,)) as pool:
        res = pool.map(run, jobs, chunksize=4)

    os.makedirs("results/lanes_final", exist_ok=True)
    with open("results/lanes_final/tuning.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["edges"] + keys + ["objective", "found_5", "found_10"])
        for var, p, errs in res:
            wr.writerow([var] + [p[k] for k in keys] + [round(objective(errs, names), 4),
                                                         found(errs, names), found(errs, names, 0.10)])
    summary = {}
    for var in ("raw", "clean"):
        rs = [(p, errs) for v, p, errs in res if v == var]
        # final choice: best on all development photos
        p_best, e_best = min(rs, key=lambda r: objective(r[1], names))
        # leave-one-out estimate
        loo = {}
        for n in names:
            others = [m for m in names if m != n]
            p_n, e_n = min(rs, key=lambda r: objective(r[1], others))
            loo[n] = e_n[n]
        prev = PREVIOUS[var]
        default = next(e for p, e in rs if all(p[k] == prev.get(k, 0) for k in p))
        summary[var] = dict(
            best=p_best,
            dev_found_5=found(e_best, names), dev_found_10=found(e_best, names, 0.10),
            dev_found_15=found(e_best, names, 0.15),
            loo_found_5=found(loo, names), loo_found_10=found(loo, names, 0.10),
            loo_found_15=found(loo, names, 0.15),
            before_found_5=found(default, names), before_found_10=found(default, names, 0.10),
            before_found_15=found(default, names, 0.15),
            edges=2 * len(names),
        )
        print(var, json.dumps(summary[var]))
    json.dump(summary, open("results/lanes_final/tuning_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
