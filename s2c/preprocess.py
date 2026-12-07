from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from config import (BLUR_KSIZE, CROP_MARGIN, CROP_SIZE, DENSITY_THR, DENSITY_WIN,
                    MAX_SIDE, MIN_SYMBOL_AREA, SKEW_MAX_DEG, SYMBOL_PAD,
                    THRESH_C, THRESH_WINDOW)


@dataclass
class Symbol:
    id: int
    bbox: tuple          # (x, y, w, h)
    crop: np.ndarray     # 224x224 uint8, black ink on white


@dataclass
class PreprocessResult:
    gray: np.ndarray
    binary: np.ndarray
    wire_mask: np.ndarray
    symbols: list
    skew_deg: float


def load_image(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    # imdecode + fromfile also works with non-ASCII Windows paths
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Image unreadable: {path}")
    return img


def to_gray(img):
    h, w = img.shape[:2]
    scale = MAX_SIDE / max(h, w)
    if scale != 1:
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=interp)  # (width, height)!
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return cv2.GaussianBlur(gray, (BLUR_KSIZE, BLUR_KSIZE), 0)


def estimate_skew(gray):
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 80,
                            minLineLength=gray.shape[1] // 6, maxLineGap=10)
    if lines is None:
        return 0.0
    angles = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        deg = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        angles.append((deg + 45) % 90 - 45)      # fold: horizontal and vertical both vote
    angle = float(np.median(angles))
    return 0.0 if abs(angle) > SKEW_MAX_DEG else angle


def deskew(img, angle):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    border = (255, 255, 255) if img.ndim == 3 else 255
    return cv2.warpAffine(img, M, (w, h), borderValue=border)


def binarize(gray):
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY_INV, THRESH_WINDOW, THRESH_C)
    # CAUTION: a 3x3 opening can erase 2 px wires; check the debug image
    return cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def find_symbols(binary):
    density = cv2.boxFilter((binary > 0).astype(np.float32), -1, (DENSITY_WIN, DENSITY_WIN))
    mask = ((density > DENSITY_THR) * 255).astype(np.uint8)
    mask = cv2.dilate(mask, np.ones((SYMBOL_PAD, SYMBOL_PAD), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)

    comps = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < MIN_SYMBOL_AREA:
            continue
        x, y, w, h = (int(v) for v in stats[i, :4])
        comps.append({"bbox": (x, y, w, h)})

    comps.sort(key=lambda c: (c["bbox"][0], c["bbox"][1]))   # left-to-right, then top-to-bottom
    for idx, c in enumerate(comps):
        c["id"] = idx
    return comps


def split_wires(binary, symbols):
    wire_mask = binary.copy()
    for s in symbols:
        x, y, w, h = s["bbox"]
        wire_mask[y:y + h, x:x + w] = 0
    return wire_mask


def crop_symbol(binary, bbox):
    x, y, w, h = bbox
    roi = 255 - binary[y:y + h, x:x + w]            # black ink on white
    s = max(w, h) + 2 * CROP_MARGIN
    canvas = np.full((s, s), 255, np.uint8)
    oy, ox = (s - h) // 2, (s - w) // 2
    canvas[oy:oy + h, ox:ox + w] = roi
    return cv2.resize(canvas, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)


def preprocess(path, debug_dir=None):
    gray = to_gray(load_image(path))
    angle = estimate_skew(gray)
    gray = deskew(gray, angle)
    binary = binarize(gray)

    comps = find_symbols(binary)
    wire_mask = split_wires(binary, comps)
    symbols = [Symbol(c["id"], c["bbox"], crop_symbol(binary, c["bbox"])) for c in comps]

    if debug_dir is not None:
        d = Path(debug_dir); d.mkdir(parents=True, exist_ok=True)
        overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        for s in symbols:
            x, y, w, h = s.bbox
            cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(overlay, str(s.id), (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imwrite(str(d / "binary.png"), binary)
        cv2.imwrite(str(d / "wire_mask.png"), wire_mask)
        cv2.imwrite(str(d / "overlay.png"), overlay)

    return PreprocessResult(gray, binary, wire_mask, symbols, angle)