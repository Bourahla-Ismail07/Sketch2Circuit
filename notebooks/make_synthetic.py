"""Synthetic symbols in the style of YOUR sketches (zigzag resistor, bar battery, 3-bar and squiggle ground,
equal-plate capacitor as a contrast). TRAIN split only: val/test must stay real, otherwise the
scores would measure this generator and not real drawings.

Every sample goes through the SAME path as real data: render -> blur -> binarize -> crop_symbol.
Run AFTER make_dataset.py, from the project root:  python notebooks/make_synthetic.py
Files are named syn_<class>_NNNN.png; the script deletes its own old files first, so it is re-runnable.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import BOX_PAD, DATASETS_PATH, SEED
from s2c.preprocess import binarize, crop_symbol

COUNTS = {"battery": 120, "capacitor": 150, "ground": 250, "resistor": 150}   # adjust here
SIZE = 400                                   # canvas px, same scale as the 1200 px working images
PREVIEW_PER_CLASS = 10
SQUIGGLE_P = 0.4                             # share of grounds drawn as a T with a wavy tail (drafters 3 and 6)

rng = np.random.default_rng(SEED)


def U(a, b):
    return float(rng.uniform(a, b))


def wobbly(p0, p1, amp=1.6):
    """A hand-drawn straight stroke: a few intermediate points nudged sideways."""
    p0, p1 = np.array(p0, float), np.array(p1, float)
    d = p1 - p0
    n = max(2, int(np.linalg.norm(d) // 18))
    nrm = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
    return [tuple(p0 + d * t / n + (nrm * rng.normal(0, amp) if 0 < t < n else 0)) for t in range(n + 1)]


# ---- symbols, in local coordinates (x = lead axis, centred near the origin) ----
def battery():
    n = int(rng.choice([2, 3, 4, 4, 4, 4, 6]))              # your sketch has 4 plates
    gap, long_h, lead = U(14, 26), U(26, 48), U(30, 70)
    short_h = long_h * U(0.4, 0.62)
    start_long = rng.random() < 0.5
    xs = (np.arange(n) - (n - 1) / 2) * gap
    strokes = []
    for i, x in enumerate(xs):
        h = long_h if (i % 2 == 0) == start_long else short_h
        strokes.append(wobbly((x, -h), (x, h)))
    strokes.append(wobbly((xs[0] - lead, 0), (xs[0], 0)))
    strokes.append(wobbly((xs[-1], 0), (xs[-1] + lead, 0)))
    return strokes


def capacitor():
    gap, h, lead = U(14, 30), U(26, 48), U(30, 70)           # two EQUAL plates
    return [wobbly((-gap / 2, -h), (-gap / 2, h)), wobbly((gap / 2, -h), (gap / 2, h)),
            wobbly((-gap / 2 - lead, 0), (-gap / 2, 0)), wobbly((gap / 2, 0), (gap / 2 + lead, 0))]


def ground():
    if rng.random() < SQUIGGLE_P:
        return ground_squiggle()
    return ground_bars()


def ground_squiggle():
    stem, w = U(24, 55), U(36, 70)
    length, amp, waves = U(45, 95), U(7, 18), U(1.0, 2.5)
    t = np.linspace(0, 1, 26)
    tail = [(amp * np.sin(2 * np.pi * waves * v) + rng.normal(0, 1.0), U(6, 12) + length * v) for v in t]
    return [wobbly((0, -stem), (0, 0)), wobbly((-w, 0), (w, 0)), tail]


def ground_bars():
    n = int(rng.choice([3, 3, 3, 4]))                        # 2 bars would look like a capacitor
    gap, w, stem = U(12, 22), U(34, 56), U(24, 55)
    strokes = [wobbly((0, -stem), (0, 0))]
    for i in range(n):
        half = w * (1 - i / n)
        strokes.append(wobbly((-half, i * gap), (half, i * gap)))
    return strokes


def resistor():
    n, amp, lz, lead = int(rng.integers(3, 6)), U(22, 42), U(120, 200), U(20, 50)
    dx = lz / (2 * n)
    pts = [(-lz / 2 - lead, 0), (-lz / 2, 0)]
    pts += [(-lz / 2 + i * dx, amp * (-1) ** i) for i in range(1, 2 * n)]
    pts += [(lz / 2, 0), (lz / 2 + lead, 0)]
    return [[(x + rng.normal(0, 1.5), y + rng.normal(0, 1.5)) for x, y in pts]]


MAKERS = {"battery": battery, "capacitor": capacitor, "ground": ground, "resistor": resistor}
ROT_P = {"ground": [0.9, 0.04, 0.02, 0.04]}                # a sideways ground looks like a battery: keep it rare


def render(strokes, cls):
    k = int(rng.choice(4, p=ROT_P.get(cls, [0.25] * 4)))
    theta = np.deg2rad(90 * k + rng.normal(0, 4))            # quarter turn + small hand tilt
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    cx, cy = SIZE / 2 + rng.uniform(-20, 20, 2)

    yy, xx = np.mgrid[0:SIZE, 0:SIZE]                        # paper: level + lighting gradient + noise
    img = np.full((SIZE, SIZE), U(200, 248), np.float32)
    img += U(-25, 25) * xx / SIZE + U(-25, 25) * yy / SIZE
    img += rng.normal(0, U(1, 4), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)

    ink, thick = int(U(15, 110)), int(rng.integers(3, 9))    # dark pen ... light pencil
    for pts in strokes:
        p = np.array(pts, float) @ R.T + [cx, cy]
        cv2.polylines(img, [np.round(p).astype(np.int32)], False, ink, thick, cv2.LINE_AA)
    return cv2.GaussianBlur(img, (5, 5), 0)                  # same blur as to_gray()


def to_crop(gray):
    binary = binarize(gray)
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary)
    boxes = [stats[i, :4] for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 20]
    if not boxes:
        return None
    x0, y0 = min(int(b[0]) for b in boxes), min(int(b[1]) for b in boxes)
    x1, y1 = max(int(b[0] + b[2]) for b in boxes), max(int(b[1] + b[3]) for b in boxes)
    H, W = binary.shape
    x0, y0, x1, y1 = max(0, x0 - BOX_PAD), max(0, y0 - BOX_PAD), min(W, x1 + BOX_PAD), min(H, y1 + BOX_PAD)
    if min(x1 - x0, y1 - y0) < 20:
        return None
    return crop_symbol(binary, (x0, y0, x1 - x0, y1 - y0))


def main():
    preview = []
    for cls, n in COUNTS.items():
        out = DATASETS_PATH / "train" / cls
        out.mkdir(parents=True, exist_ok=True)
        for old in out.glob("syn_*.png"):
            old.unlink()
        made = tries = 0
        shown = []
        while made < n and tries < n * 5:
            tries += 1
            crop = to_crop(render(MAKERS[cls](), cls))
            if crop is None:
                continue
            ok, buf = cv2.imencode(".png", crop)
            buf.tofile(str(out / f"syn_{cls}_{made:04d}.png"))
            if len(shown) < PREVIEW_PER_CLASS:
                tile = cv2.resize(crop, (112, 112), interpolation=cv2.INTER_AREA)
                shown.append(tile)
            made += 1
        print(f"{cls:10s} wrote {made}/{n} synthetic crops -> {out}")
        row = np.hstack(shown)
        cv2.putText(row, cls, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 0, 1)
        preview.append(row)

    Path("results").mkdir(exist_ok=True)
    ok, buf = cv2.imencode(".png", np.vstack(preview))
    buf.tofile("results/synthetic_preview.png")
    print("preview: results/synthetic_preview.png")


if __name__ == "__main__":
    main()