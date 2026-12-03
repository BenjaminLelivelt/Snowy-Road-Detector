"""Tune the straight-line (Hough) grouping on the ISTD TRAINING images only.

    python tune_hough.py --images data/ISTD/train/train_A --masks data/ISTD/train/train_B

Tries a small grid of (T, MIN_LEN) on top of the tuned blue + blur + contour-vote labels
and prints pixel-level shadow-edge F1 for each; also prints full_vote for reference.
Copy the best into HOUGH in shadow/classify.py. The test images are not used.
"""
import argparse
import itertools
import os

import cv2

from shadow import classify as C
from shadow.evaluate import counts, gt_shadow_band, metrics

EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--masks", required=True)
    args = ap.parse_args()
    C.load_params()
    data = []
    for f in sorted(os.listdir(args.images)):
        if not f.lower().endswith(EXTS):
            continue
        name = os.path.splitext(f)[0]
        mp = next((os.path.join(args.masks, name + e) for e in EXTS
                   if os.path.exists(os.path.join(args.masks, name + e))), None)
        if mp is None:
            continue
        d = C.compute(cv2.imread(os.path.join(args.images, f)))
        mask = cv2.resize(cv2.imread(mp, 0), d["edges"].shape[::-1], interpolation=cv2.INTER_NEAREST)
        data.append((d, gt_shadow_band(mask, 3)))
    print(len(data), "training images")

    def f1(method):
        tot = dict(tp=0, fp=0, fn=0, tn=0)
        for d, band in data:
            for k, v in counts(C.label_map(d, method), band).items():
                tot[k] += v
        return metrics(tot)

    r = f1("full_vote")
    print(f"full_vote (no Hough grouping): F1 {r['f1']:.4f}  P {r['precision']:.3f}  R {r['recall']:.3f}")
    best = None
    for t, ml in itertools.product([0.55, 0.6, 0.7, 0.8], [30, 40, 60]):
        C.HOUGH.update(T=t, MIN_LEN=ml)
        r = f1("full_hough")
        print(f"T={t} MIN_LEN={ml}: F1 {r['f1']:.4f}  P {r['precision']:.3f}  R {r['recall']:.3f}")
        if best is None or r["f1"] > best[0]:
            best = (r["f1"], t, ml)
    print("best on training images:", best)


if __name__ == "__main__":
    main()
