"""Step 3 evaluation: road edges on the snowy-road photos.

    python lane_eval.py              -> development photos: results/lanes_final/
    python lane_eval.py --set test   -> held-out test photos: results/lanes_test/

Four variants (2 x 2):
    lane finder:      classic (Hough + slope averaging)  |  road model (vanishing point + edge rays)
    edges:            raw Canny                           |  Canny with our shadow edges removed

Scored against the reference road edges in data/road_edges.json. A road edge
counts as found if its mean horizontal error over the lower road rows is below
HIT_T of the image width.
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np

from shadow import classify as C
from shadow import lanes as L

HIT_T = 0.05          # 5 % of image width (32 px at 640 px)
OUT = "results/lanes_final"
FIG_ROWS = ["snow_09", "snow_05", "snow_13", "snow_03", "snow_01"]   # 4 wins/partial wins + 1 failure
FIG_TILES = {}
VARIANTS = [("classic", "raw"), ("classic", "clean"), ("road", "raw"), ("road", "clean")]
NAMES = {("classic", "raw"): "classic Hough, raw edges",
         ("classic", "clean"): "classic Hough, shadows removed",
         ("road", "raw"): "road model, raw edges",
         ("road", "clean"): "road model, shadows removed"}


SETS = {"dev": ("data/road_edges.json", "data/snow_web", "results/lanes_final"),
        "test": ("data/road_edges_test.json", "data/road_test", "results/lanes_test")}


def run_one(img, edges, finder, ek):
    return L.classic_lanes(edges) if finder == "classic" else L.road_model(img, edges, **L.ROAD_PARAMS[ek])


def draw(img, edges, res, gt, title, err):
    vis = (img * 0.5).astype(np.uint8)
    vis[edges > 0] = (120, 120, 120)
    for s in res["segments"]:
        cv2.line(vis, (int(s[0]), int(s[1])), (int(s[2]), int(s[3])), (0, 160, 255), 1)
    if gt is not None:
        for k in ("left", "right"):
            if gt[k] is None:
                continue
            x1, y1, x2, y2 = gt[k]
            cv2.line(vis, (x1, y1), (x2, y2), (255, 255, 255), 1, cv2.LINE_AA)
    for k in ("left", "right"):
        p = res.get(k)
        if p is None:
            continue
        ok = err is not None and err[k] is not None and err[k] < HIT_T
        col = (0, 255, 0) if (err is None or ok) else ((0, 200, 255) if err[k] is None else (0, 0, 255))
        cv2.line(vis, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), col, 3, cv2.LINE_AA)
    if res.get("vp") is not None:
        cv2.circle(vis, (int(res["vp"][0]), int(res["vp"][1])), 6, (255, 0, 255), -1)
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(vis, title, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(SETS), default="dev")
    args = ap.parse_args()
    gt_path, img_dir, OUT = SETS[args.set]
    C.load_params()
    gt_all = json.load(open(gt_path))
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for name, gt in gt_all.items():
        if name.startswith("_"):
            continue
        d = C.compute(cv2.imread(f"{img_dir}/{name}.jpg"))
        img = d["img"]
        h, w = img.shape[:2]
        lab = C.label_map(d, "full_vote")
        edge_sets = {}
        for ek in ("raw", "clean"):
            e = L.coarse_edges(img, L.ROAD_PARAMS[ek]["sigma"])
            edge_sets[ek] = e if ek == "raw" else L.transfer_shadow_labels(e, lab, C.SHADOW, C.OBJECT)
        # the classic lane finder uses the same coarse edges as the road model on that edge map
        scored = "skip" not in gt
        tiles = []
        for finder, ek in VARIANTS:
            res = run_one(img, edge_sets[ek], finder, ek)
            err = None
            if scored:
                err = {k: L.boundary_error(res[k], gt[k], gt["vp"], h, w) for k in ("left", "right")}
                vp_err = (np.hypot(res["vp"][0] - gt["vp"][0], res["vp"][1] - gt["vp"][1]) / w
                          if res.get("vp") is not None else np.nan)
                rnd = lambda v: "" if v is None else round(v, 4)
                hit = lambda v: "" if v is None else int(v < HIT_T)
                rows.append(dict(image=name, finder=finder, edges=ek,
                                 err_left=rnd(err["left"]), err_right=rnd(err["right"]),
                                 hit_left=hit(err["left"]), hit_right=hit(err["right"]),
                                 vp_err=round(float(vp_err), 4) if not np.isnan(vp_err) else "",
                                 n_segments=len(res["segments"])))
                n_gt = sum(err[k] is not None for k in ("left", "right"))
                n_hit = sum(err[k] is not None and err[k] < HIT_T for k in ("left", "right"))
                title = f"{NAMES[(finder, ek)]}: {n_hit}/{n_gt} edges"
            else:
                title = f"{NAMES[(finder, ek)]} (not scored)"
            tiles.append(draw(img, edge_sets[ek], res, gt if scored else None, title, err))
        FIG_TILES[name] = (img, gt if scored else None, tiles)
        inp = img.copy()
        cv2.rectangle(inp, (0, 0), (w, 24), (0, 0, 0), -1)
        cv2.putText(inp, f"input {name}", (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        sep = np.full((h, 4, 3), 255, np.uint8)
        top = np.hstack([inp, sep, tiles[0], sep, tiles[1]])
        bot = np.hstack([np.full_like(inp, 255), sep, tiles[2], sep, tiles[3]])
        cv2.imwrite(f"{OUT}/{name}.jpg", np.vstack([top, np.full((4, top.shape[1], 3), 255, np.uint8), bot]),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    with open(f"{OUT}/lane_eval.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"{'variant':34s} edges found   mean error (% width)   median VP error (% width)")
    summary = []
    for v in VARIANTS:
        r = [x for x in rows if (x["finder"], x["edges"]) == v]
        errs = [x[k] for x in r for k in ("err_left", "err_right") if x[k] != ""]
        hits = int(sum(e < HIT_T for e in errs))
        vps = [x["vp_err"] for x in r if x["vp_err"] != ""]
        both = sum(1 for x in r if x["hit_left"] != "" and x["hit_right"] != "" and x["hit_left"] * x["hit_right"])
        summary.append(dict(variant=NAMES[v], edges_found=hits, edges_total=len(errs), both_edges=both,
                            images=len(r), mean_err=round(100 * float(np.mean(errs)), 1),
                            median_err=round(100 * float(np.median(errs)), 1),
                            median_vp_err=round(100 * float(np.median(vps)), 1) if vps else "",
                            **{f"found_at_{int(t*100)}pct": int(sum(e < t for e in errs)) for t in (0.05, 0.10, 0.15)}))
        s = summary[-1]
        print(f"{s['variant']:34s} {hits:2d}/{len(errs)}  both {both}/{len(r)}   mean {s['mean_err']:5.1f}  median {s['median_err']:5.1f}   VP {s['median_vp_err']}")
    with open(f"{OUT}/lane_summary.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(summary[0]))
        wr.writeheader()
        wr.writerows(summary)
    figures(summary, args.set)


def figures(summary, which="dev"):
    """Example rows and a bar chart: results/figures/lanes_final.jpg + lane_bars.png (dev),
    lanes_test.jpg + lane_bars_test.png (held-out test)."""
    os.makedirs("results/figures", exist_ok=True)
    suffix = "" if which == "dev" else "_test"
    rows = []
    for name in (FIG_ROWS if which == "dev" else sorted(FIG_TILES)):
        img, gt, tiles = FIG_TILES[name]
        ref = img.copy()
        for k in ("left", "right"):
            if gt[k] is None:
                continue
            x1, y1, x2, y2 = gt[k]
            cv2.line(ref, (x1, y1), (x2, y2), (255, 255, 255), 3, cv2.LINE_AA)
        cv2.rectangle(ref, (0, 0), (ref.shape[1], 24), (0, 0, 0), -1)
        cv2.putText(ref, f"{name}: reference road edges (white)", (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        row = [ref, tiles[0], tiles[2], tiles[3]]          # classic raw, road raw, road clean
        H = 300
        row = [cv2.resize(t, (round(t.shape[1] * H / t.shape[0]), H)) for t in row]
        sep = np.full((H, 4, 3), 255, np.uint8)
        r = row[0]
        for t in row[1:]:
            r = np.hstack([r, sep, t])
        rows.append(r)
    W = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 4, 0, W - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]
    cv2.imwrite("results/figures/lanes_final.jpg" if which == "dev" else "results/figures/lanes_test.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ts = [5, 10, 15]
    cols = ["#bdbdbd", "#8c8c8c", "#7fb3e6", "#d64541"]
    bw = 0.2
    for k, s in enumerate(summary):
        vals = [s[f"found_at_{t}pct"] for t in ts]
        xs = np.arange(len(ts)) + (k - 1.5) * bw
        ax.bar(xs, vals, bw, color=cols[k], label=s["variant"])
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.2, str(v), ha="center", fontsize=8)
    ax.set_xticks(range(len(ts)), [f"error < {t}% of width" for t in ts])
    ax.set_ylabel(f"road edges found (of {summary[0]['edges_total']})")
    ax.set_ylim(0, summary[0]["edges_total"])
    ax.set_title(f"Road edges on {summary[0]['images']} snowy-road photos"
                 + (" (development set)" if which == "dev" else " (held-out test set)"))
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"results/figures/lane_bars{suffix}.png", dpi=150)


if __name__ == "__main__":
    main()
