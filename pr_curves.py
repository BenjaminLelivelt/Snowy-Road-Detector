"""Precision-recall curves and per-image F1 spread on a labeled set (ISTD test).

    python pr_curves.py --images data/ISTD/test/test_A --masks data/ISTD/test/test_B

For each method, its main threshold is swept while the brightness test stays at
the method's tuned value (so each curve passes through the operating point
reported in eval.py). For `full`, the blue-shift and blur thresholds are scaled
together. Writes results/pr/pr_points.csv, results/pr/per_image_f1.csv and
results/figures/pr_curves.png.
"""
import argparse
import csv
import os

import cv2
import numpy as np

from shadow import classify as C
from shadow.evaluate import counts, gt_shadow_band, metrics

EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif")
SCALES = [0.0, 0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0]
SWEEP = {"color": ["CHROMA_T"], "width": ["WIDTH_T"], "blue": ["BLUE_T"],
         "msblur": ["BLUR_T"], "full": ["BLUE_T", "BLUR_T"]}
COLOR_SWEEP = [0.01, 0.02, 0.04, 0.06, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 3.0]   # chroma: smaller = stricter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    C.load_params()
    files = sorted(f for f in os.listdir(args.images) if f.lower().endswith(EXTS))
    if args.limit:
        files = files[: args.limit]

    settings = []   # (method, label, params)
    for m, keys in SWEEP.items():
        base = C.params_for(m)
        values = COLOR_SWEEP if m == "color" else SCALES
        for v in values:
            p = dict(base)
            for k in keys:
                p[k] = v if m == "color" else base[k] * v
            settings.append((m, v, p))
    tot = [dict(tp=0, fp=0, fn=0, tn=0) for _ in settings]
    per_image = []
    for n, f in enumerate(files):
        name = os.path.splitext(f)[0]
        mp = next((os.path.join(args.masks, name + e) for e in EXTS
                   if os.path.exists(os.path.join(args.masks, name + e))), None)
        img = cv2.imread(os.path.join(args.images, f))
        if mp is None or img is None:
            continue
        d = C.compute(img)
        mask = cv2.resize(cv2.imread(mp, 0), d["edges"].shape[::-1], interpolation=cv2.INTER_NEAREST)
        band = gt_shadow_band(mask, 3)
        for i, (m, _, p) in enumerate(settings):
            for k, v in counts(C.label_map(d, m, p), band).items():
                tot[i][k] += v
        row = {"image": name}
        for m in ("color", "full_vote"):
            c = counts(C.label_map(d, m), band)
            row[m] = round(metrics(c)["f1"], 4) if c["tp"] + c["fn"] > 0 else ""
        per_image.append(row)
        if n % 50 == 0:
            print(f"[{n}/{len(files)}] {f}")

    os.makedirs("results/pr", exist_ok=True)
    pts = []
    for (m, v, _), t in zip(settings, tot):
        r = metrics(t)
        pts.append(dict(method=m, sweep_value=v, precision=round(r["precision"], 4),
                        recall=round(r["recall"], 4), f1=round(r["f1"], 4)))
    with open("results/pr/pr_points.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pts[0]))
        w.writeheader()
        w.writerows(pts)
    with open("results/pr/per_image_f1.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["image", "color", "full_vote"])
        w.writeheader()
        w.writerows(per_image)

    # summary: best F1 along each curve, and per-image statistics
    for m in SWEEP:
        best = max((p for p in pts if p["method"] == m), key=lambda p: p["f1"])
        print(f"{m:8s} best F1 on the curve {best['f1']:.3f} (P {best['precision']:.3f}, R {best['recall']:.3f})")
    a = np.array([[r["color"], r["full_vote"]] for r in per_image if r["color"] != "" and r["full_vote"] != ""], float)
    print(f"per-image F1 ({len(a)} images with shadow edges): color median {np.median(a[:, 0]):.3f}, "
          f"full_vote median {np.median(a[:, 1]):.3f}; full_vote better on {np.mean(a[:, 1] > a[:, 0]) * 100:.0f}% "
          f"of images, worse on {np.mean(a[:, 1] < a[:, 0]) * 100:.0f}%")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing: CSVs written, no figure")
        return
    names = {"color": "color-only (baseline)", "width": "width (proposal cue)", "blue": "blue shift",
             "msblur": "multi-scale blur", "full": "blue shift + blur (ours)"}
    cols = {"color": "#9e9e9e", "width": "#c7a46b", "blue": "#3b7dd8", "msblur": "#55a868", "full": "#d64541"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for m in SWEEP:
        q = sorted((p for p in pts if p["method"] == m), key=lambda p: p["recall"])
        ax[0].plot([p["recall"] for p in q], [p["precision"] for p in q], "-o", ms=3, lw=2 if m == "full" else 1.4,
                   color=cols[m], label=names[m])
    for f1 in (0.2, 0.4, 0.6):
        r = np.linspace(f1 / 2 + 1e-3, 1, 100)
        ax[0].plot(r, f1 * r / (2 * r - f1), ":", color="#cccccc", lw=0.8)
        ax[0].text(0.98, f1 / (2 - f1) + 0.01, f"F1={f1}", fontsize=7, color="#999999", ha="right")
    ax[0].set(xlim=(0, 1), ylim=(0, 1), xlabel="recall (shadow edges found)", ylabel="precision",
              title="ISTD test: precision-recall of shadow-edge labels")
    ax[0].legend(fontsize=8, frameon=False, loc="lower left")
    ax[0].spines[["top", "right"]].set_visible(False)
    ax[1].boxplot([a[:, 0], a[:, 1]], widths=0.5, showfliers=False)
    for k in range(2):
        ax[1].scatter(np.random.default_rng(0).normal(k + 1, 0.05, len(a)), a[:, k], s=4, alpha=0.25,
                      color=["#9e9e9e", "#d64541"][k])
    ax[1].set_xticks([1, 2], ["color-only (baseline)", "ours (full + vote)"])
    ax[1].set(ylabel="F1 per image", ylim=(0, 1), title=f"Per-image F1 ({len(a)} test images)")
    ax[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    os.makedirs("results/figures", exist_ok=True)
    fig.savefig("results/figures/pr_curves.png", dpi=150)
    print("saved results/figures/pr_curves.png")


if __name__ == "__main__":
    main()
