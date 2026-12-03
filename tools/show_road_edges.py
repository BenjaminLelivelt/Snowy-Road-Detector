"""Draw the reference road edges (data/road_edges.json) on the photos, to check or fix them.

    python tools/show_road_edges.py        -> results/lanes_final/reference_edges.jpg

Red = left edge, magenta = right edge, yellow dot = vanishing point. To fix a
label, edit its two points in data/road_edges.json (640-px working image) and
re-run this script and lane_eval.py.
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shadow.classify import resize_to_work  # noqa: E402


def main():
    labels = json.load(open("data/road_edges.json"))
    tiles = []
    for name, v in labels.items():
        if name.startswith("_") or "skip" in v:
            continue
        im = resize_to_work(cv2.imread(f"data/snow_web/{name}.jpg"))
        for k, c in (("left", (0, 0, 255)), ("right", (255, 0, 255))):
            x1, y1, x2, y2 = v[k]
            cv2.line(im, (x1, y1), (x2, y2), c, 2, cv2.LINE_AA)
        cv2.circle(im, tuple(v["vp"]), 5, (0, 255, 255), -1)
        s = 320 / max(im.shape[:2])
        im = cv2.resize(im, None, fx=s, fy=s)
        im = cv2.copyMakeBorder(im, 0, 320 - im.shape[0], 0, 320 - im.shape[1], cv2.BORDER_CONSTANT)
        cv2.putText(im, name, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        tiles.append(im)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    os.makedirs("results/lanes_final", exist_ok=True)
    out = "results/lanes_final/reference_edges.jpg"
    cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
    print("saved", out)


if __name__ == "__main__":
    main()
