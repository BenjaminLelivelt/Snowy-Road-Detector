"""Review the hand labels of the snow stress test (data/snow_edge_labels/labels.json).

    python tools/show_edge_labels.py            -> results/snow_edges/review/<photo>.jpg
    python tools/show_edge_labels.py snow_09    -> one photo only

Each sheet shows the 24 labeled edge pixels of one photo as zoomed crops (60 px around
the point, 2x), with the point circled and its label: S = shadow border (red),
O = object / texture edge (green), U = cannot tell (grey). To change a label, edit
the "label" of that point in labels.json and re-run snow_edge_eval.py.
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shadow.classify import resize_to_work  # noqa: E402

R = 60
COL = {"S": (60, 60, 230), "O": (60, 190, 60), "U": (160, 160, 160)}


def sheet(name, pts):
    img = resize_to_work(cv2.imread(f"data/snow_web/{name}.jpg"))
    pad = cv2.copyMakeBorder(img, R, R, R, R, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    tiles = []
    for k, p in enumerate(pts, 1):
        y, x, lab = p["y"], p["x"], p["label"]
        c = cv2.resize(pad[y:y + 2 * R, x:x + 2 * R], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        cv2.circle(c, (2 * R, 2 * R), 9, COL[lab], 2)
        cv2.rectangle(c, (0, 0), (58, 22), (0, 0, 0), -1)
        cv2.putText(c, f"{k} {lab}", (3, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COL[lab], 2)
        tiles.append(c)
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[j:j + 6]) for j in range(0, len(tiles), 6)])


def main():
    labels = json.load(open("data/snow_edge_labels/labels.json"))
    names = sys.argv[1:] or [n for n in labels if not n.startswith("_")]
    os.makedirs("results/snow_edges/review", exist_ok=True)
    for n in names:
        cv2.imwrite(f"results/snow_edges/review/{n}.jpg", sheet(n, labels[n]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"saved {len(names)} sheets to results/snow_edges/review/")


if __name__ == "__main__":
    main()
