"""Build data/symbols/{train,val,test}/<class>/*.png from CGHD (images + Pascal VOC xml).
Every crop goes through the SAME path as inference: to_gray -> binarize -> crop_symbol.
Run from the project root:  python notebooks/make_dataset.py
"""
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so `import config`, `s2c` work
from config import BOX_PAD
from s2c.preprocess import to_gray, binarize, crop_symbol

RAW = Path("data/raw/cghd")
OUT = Path("data/symbols")
MIN_SIDE = 20                      # px (after resize): smaller boxes are annotation noise

# CGHD class name -> your class. Battery merges two CGHD classes: CHECK the crops visually.
CLASS_MAP = {
    "resistor": "resistor",
    "capacitor.unpolarized": "capacitor",
    "voltage.battery": "battery",
    "voltage.dc": "battery",
    "gnd": "ground",
    "diode": "diode",
    "diode.light_emitting": "led",
    "inductor": "inductor",
}


def read_image(path):
    # IGNORE_ORIENTATION: annotations are in raw pixel coordinates, not EXIF-rotated ones
    data = np.fromfile(str(path), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)


def write_png(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)          # imwrite fails on non-ASCII Windows paths
    buf.tofile(str(path))


def read_boxes(xml_path):
    """Return (width, height, [(name, xmin, ymin, xmax, ymax), ...]) from a Pascal VOC file."""
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    w, h = int(size.find("width").text), int(size.find("height").text)
    boxes = []
    for obj in root.findall("object"):
        bb = obj.find("bndbox")
        boxes.append((obj.find("name").text.strip(),
                      *(int(float(bb.find(k).text)) for k in ("xmin", "ymin", "xmax", "ymax"))))
    return w, h, boxes


def split_drafters(ids):
    """Split BY DRAFTER (same person/circuit never in two splits): ~60/20/20."""
    ids = sorted(ids)
    n = len(ids)
    n_val = n_test = max(1, round(0.2 * n))
    n_train = n - n_val - n_test
    assert n_train >= 1, f"need at least 3 drafters, found {n}"
    split = {d: "train" for d in ids[:n_train]}
    split.update({d: "val" for d in ids[n_train:n_train + n_val]})
    split.update({d: "test" for d in ids[n_train + n_val:]})
    return split


def main():
    folders = {}
    MANUAL_SPLIT = {2: "train", 4: "train", 5: "train", 7: "train",
                1: "val",   6: "val",
                3: "test",  8: "test"}
      
    for p in RAW.glob("drafter_*"):
        m = re.fullmatch(r"drafter_(-?\d+)", p.name)
        if m and (p / "images").exists() and (p / "annotations").exists():
            folders[int(m.group(1))] = p
    if not folders:
        sys.exit(f"No drafter folders with images/ and annotations/ in {RAW}")

    split_of = MANUAL_SPLIT or split_drafters(folders)
    print("drafter -> split:", dict(sorted(split_of.items())))

    counts = {s: Counter() for s in ("train", "val", "test")}
    per_drafter = Counter()          # (drafter, label) -> crops
    skipped_by_drafter = Counter()
    skipped = Counter()

    for d, folder in sorted(folders.items()):
        split = split_of[d]
        for img_path in sorted((folder / "images").iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            xml_path = folder / "annotations" / f"{img_path.stem}.xml"
            if not xml_path.exists():
                skipped["no xml"] += 1
                continue

            img = read_image(img_path)
            if img is None:
                skipped["unreadable image"] += 1
                continue
            xml_w, xml_h, boxes = read_boxes(xml_path)
            if (img.shape[1], img.shape[0]) != (xml_w, xml_h):
                skipped["size mismatch"] += 1
                skipped_by_drafter[d] += 1
                continue
            boxes = [b for b in boxes if b[0] in CLASS_MAP]
            if not boxes:
                continue

            gray = to_gray(img)                           # same resize + blur as inference
            scale = gray.shape[1] / img.shape[1]
            binary = binarize(gray)
            H, W = binary.shape

            for k, (name, x0, y0, x1, y1) in enumerate(boxes):
                x0, x1 = int(x0 * scale) - BOX_PAD, int(x1 * scale) + BOX_PAD   # pad like find_symbols
                y0, y1 = int(y0 * scale) - BOX_PAD, int(y1 * scale) + BOX_PAD
                x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
                w, h = x1 - x0, y1 - y0
                if min(w, h) < MIN_SIDE:
                    skipped["box too small"] += 1
                    continue

                label = CLASS_MAP[name]
                crop = crop_symbol(binary, (x0, y0, w, h))
                # original CGHD name kept in the filename so you can inspect battery sources
                write_png(OUT / split / label / f"d{d}_{img_path.stem}_{k}_{name}.png", crop)
                counts[split][label] += 1
                per_drafter[(d, label)] += 1

    # ---- report ----
    labels = sorted(set(CLASS_MAP.values()))
    print(f"\n{'class':12s}" + "".join(f"{s:>8s}" for s in counts) + f"{'total':>8s}")
    for lab in labels:
        row = [counts[s][lab] for s in counts]
        print(f"{lab:12s}" + "".join(f"{v:8d}" for v in row) + f"{sum(row):8d}")
    if skipped:
        print("\nskipped:", dict(skipped))

    print("---------------new-------------------")
    print("\ncrops per drafter:")
    print(f"{'drafter':8s}" + "".join(f"{l[:7]:>9s}" for l in labels))
    for d in sorted(folders):
        print(f"{d:<8d}" + "".join(f"{per_drafter[(d, l)]:9d}" for l in labels))
    print("mismatch skips per drafter:", dict(skipped_by_drafter))


if __name__ == "__main__":
    main()