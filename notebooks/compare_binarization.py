"""Compare binarization methods on the SAME CGHD symbols (2 per CGHD class name).
Rows = methods, columns = symbols. Run from the project root:
    python notebooks/compare_binarization.py
Output: results/compare_binarization.png
"""
import random
from pathlib import Path

import cv2
import numpy as np

import make_dataset as md                      # reuses RAW, CLASS_MAP, read_image, read_boxes
from config import BOX_PAD, THRESH_WINDOW
from s2c.preprocess import to_gray, crop_symbol

S = 112                                         # tile size
PER_CLASS = 2


def bin_fixed(gray, c):
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY_INV, THRESH_WINDOW, c)


def bin_otsu_norm(gray):
    """Remove the lighting (divide by a blurred background), then one Otsu threshold per image."""
    bg = cv2.GaussianBlur(gray, (0, 0), 25)
    norm = cv2.divide(gray, bg, scale=255)
    _, b = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return b


METHODS = {
    "C=25 (current)": lambda g: bin_fixed(g, 25),
    "C=10": lambda g: bin_fixed(g, 10),
    "normalize+Otsu": bin_otsu_norm,
}


def collect():
    """CGHD class name -> list of (drafter folder, image stem, xml w, xml h, box)."""
    items = {}
    for folder in sorted(md.RAW.glob("drafter_*")):
        for xml in sorted((folder / "annotations").glob("*.xml")):
            w, h, boxes = md.read_boxes(xml)
            for name, x0, y0, x1, y1 in boxes:
                if name in md.CLASS_MAP:
                    items.setdefault(name, []).append((folder, xml.stem, w, h, (x0, y0, x1, y1)))
    return items


def main():
    random.seed(1)
    items = collect()
    labels, tiles = [], {m: [] for m in METHODS}

    for name in sorted(items):                  # keyed by CGHD name, so voltage.dc and voltage.battery are separate
        picked = 0
        pool = items[name][:]
        random.shuffle(pool)
        for folder, stem, w, h, (x0, y0, x1, y1) in pool:
            if picked == PER_CLASS:
                break
            path = next((folder / "images").glob(stem + ".*"), None)
            if path is None:
                continue
            img = md.read_image(path)
            if img is None or (img.shape[1], img.shape[0]) != (w, h):
                continue
            gray = to_gray(img)
            s = gray.shape[1] / img.shape[1]
            H, W = gray.shape
            X0, Y0 = max(0, int(x0 * s) - BOX_PAD), max(0, int(y0 * s) - BOX_PAD)
            X1, Y1 = min(W, int(x1 * s) + BOX_PAD), min(H, int(y1 * s) + BOX_PAD)
            if min(X1 - X0, Y1 - Y0) < md.MIN_SIDE:
                continue
            for m, f in METHODS.items():
                crop = crop_symbol(f(gray), (X0, Y0, X1 - X0, Y1 - Y0))
                tiles[m].append(cv2.resize(crop, (S, S), interpolation=cv2.INTER_AREA))
            labels.append(name)
            picked += 1

    rows = []
    for m, row_tiles in tiles.items():
        for k, t in enumerate(row_tiles):
            t = t.copy()
            if m == next(iter(METHODS)):
                cv2.putText(t, labels[k], (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, 0, 1)
            if k == 0:
                cv2.putText(t, m, (3, S - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, 0, 1)
            row_tiles[k] = t
        rows.append(np.hstack(row_tiles))

    Path("results").mkdir(exist_ok=True)
    ok, buf = cv2.imencode(".png", np.vstack(rows))
    buf.tofile("results/compare_binarization.png")
    print("saved results/compare_binarization.png | columns:", labels)


if __name__ == "__main__":
    main()