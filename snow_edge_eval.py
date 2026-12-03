"""The snow stress test from the proposal: hand-labeled shadow / object edges on snow photos.

    python snow_edge_eval.py   -> results/snow_edges/snow_edge_eval.csv, per_point.csv,
                                  results/figures/snow_edge_f1.png

Labels: data/snow_edge_labels/labels.json (720 random edge pixels on the 30 snow photos,
labeled S / O / U by eye, independently of the draft masks and of every method).

For each method we read its label at each labeled pixel and report precision, recall
and F1 for shadow edges, plus the share of object edges wrongly removed. 95% intervals
come from a bootstrap over photos (photos resampled with replacement, 2000 times).
The draft masks (data/snow_masks_draft, made with a blue-shift rule) are scored the
same way, to show how far the old snow numbers could be trusted.
"""
import csv
import json
import os

import cv2
import numpy as np

from shadow import classify as C
from shadow.evaluate import gt_shadow_band

NAMES = {"canny": "Plain Canny (keeps every edge)", "color": "Color-only (baseline)",
         "width": "Edge width (proposal cue)", "blue": "Blue shift only",
         "msblur": "Multi-scale blur only (sharpness)", "full": "Blue shift + blur",
         "full_vote": "Blue shift + blur + contour vote (ours)", "full_hough": "... + straight-line (Hough) grouping", "draft": "Draft masks (blue-shift rule)"}
ORDER = ["canny", "color", "width", "blue", "msblur", "full", "full_vote", "full_hough", "draft"]
B = 2000


def scores(rows):
    tp = sum(r["pred"] and r["gt"] for r in rows)
    fp = sum(r["pred"] and not r["gt"] for r in rows)
    fn = sum((not r["pred"]) and r["gt"] for r in rows)
    n_obj = sum(not r["gt"] for r in rows)
    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
    return dict(precision=p, recall=rc, f1=f1, obj_removed=fp / n_obj if n_obj else 0.0)


def main():
    C.load_params()
    labels = json.load(open("data/snow_edge_labels/labels.json"))
    per = []          # one row per (photo, point, method)
    for name, pts in labels.items():
        if name.startswith("_"):
            continue
        d = C.compute(cv2.imread(f"data/snow_web/{name}.jpg"))
        maps = {m: C.label_map(d, m) for m in ORDER if m not in ("canny", "draft")}
        h, w = d["edges"].shape
        draft = cv2.resize(cv2.imread(f"data/snow_masks_draft/{name}.png", 0), (w, h), interpolation=cv2.INTER_NEAREST)
        band = gt_shadow_band(draft, 3)
        for k, p in enumerate(pts):
            if p["label"] == "U":
                continue
            y, x = p["y"], p["x"]
            gt = p["label"] == "S"
            for m in ORDER:
                if m == "canny":
                    pred = False
                elif m == "draft":
                    pred = bool(band[y, x])
                else:
                    pred = maps[m][y, x] == C.SHADOW
                per.append(dict(image=name, point=k + 1, method=m, gt=gt, pred=bool(pred)))

    photos = sorted({r["image"] for r in per})
    by = {(m, ph): [r for r in per if r["method"] == m and r["image"] == ph] for m in ORDER for ph in photos}
    rng = np.random.default_rng(0)
    boot_idx = [rng.integers(0, len(photos), len(photos)) for _ in range(B)]
    results, f1_boot = [], {}
    for m in ORDER:
        rows = [r for r in per if r["method"] == m]
        s = scores(rows)
        bs = []
        for idx in boot_idx:
            rr = [r for i in idx for r in by[(m, photos[i])]]
            bs.append(scores(rr)["f1"])
        f1_boot[m] = np.array(bs)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        results.append(dict(method=NAMES[m], key=m, points=len(rows), precision=round(s["precision"], 3),
                            recall=round(s["recall"], 3), f1=round(s["f1"], 3), f1_lo=round(lo, 3), f1_hi=round(hi, 3),
                            object_edges_removed=round(s["obj_removed"], 3)))
    # paired comparisons: ours vs each single cue and the baseline
    comps = []
    for other in ("color", "width", "blue", "msblur", "full", "draft"):
        diff = f1_boot["full_vote"] - f1_boot[other]
        comps.append(dict(ours_minus=other, f1_diff=round(float(np.mean(diff)), 3),
                          lo=round(float(np.percentile(diff, 2.5)), 3), hi=round(float(np.percentile(diff, 97.5)), 3),
                          share_of_resamples_ours_better=round(float(np.mean(diff > 0)), 3)))

    os.makedirs("results/snow_edges", exist_ok=True)
    with open("results/snow_edges/snow_edge_eval.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(results[0]))
        wr.writeheader(); wr.writerows(results)
    with open("results/snow_edges/comparisons.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(comps[0]))
        wr.writeheader(); wr.writerows(comps)
    with open("results/snow_edges/per_point.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(per[0]))
        wr.writeheader(); wr.writerows(per)
    n_s = sum(r["gt"] for r in per if r["method"] == "canny")
    n_o = sum(not r["gt"] for r in per if r["method"] == "canny")
    print(f"{n_s} shadow-edge points, {n_o} object-edge points on {len(photos)} photos")
    for r in results:
        print(f"{r['method']:44s} P {r['precision']:.2f} R {r['recall']:.2f} F1 {r['f1']:.2f} "
              f"[{r['f1_lo']:.2f}-{r['f1_hi']:.2f}]  object edges removed {100 * r['object_edges_removed']:.0f}%")
    for c in comps:
        print(f"ours - {c['ours_minus']:7s}: {c['f1_diff']:+.3f}  [{c['lo']:+.3f}, {c['hi']:+.3f}]  "
              f"ours better in {100 * c['share_of_resamples_ours_better']:.0f}% of resamples")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    show = [r for r in results if r["key"] not in ("canny",)]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ys = np.arange(len(show))[::-1]
    cols = ["#d64541" if r["key"] == "full_vote" else ("#c9c9c9" if r["key"] == "draft" else "#8fb3e0") for r in show]
    ax.barh(ys, [r["f1"] for r in show], color=cols, height=0.62)
    ax.errorbar([r["f1"] for r in show], ys, xerr=[[r["f1"] - r["f1_lo"] for r in show], [r["f1_hi"] - r["f1"] for r in show]],
                fmt="none", ecolor="#333333", lw=1, capsize=3)
    for y, r in zip(ys, show):
        ax.text(r["f1_hi"] + 0.01, y, f"{r['f1']:.2f}", va="center", fontsize=8)
    ax.set_yticks(ys, [r["method"] for r in show], fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("shadow-edge F1 (95% interval, bootstrap over photos)")
    ax.set_title(f"Snow stress test: {n_s + n_o} hand-labeled edge pixels on {len(photos)} snow photos", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    os.makedirs("results/figures", exist_ok=True)
    fig.savefig("results/figures/snow_edge_f1.png", dpi=150)


if __name__ == "__main__":
    main()
