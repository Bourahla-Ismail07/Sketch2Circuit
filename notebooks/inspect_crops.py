import random
from pathlib import Path
import cv2, numpy as np

ROOT, N, S = Path("data/symbols"), 10, 112
CLASSES = ["battery", "capacitor", "diode", "ground", "inductor", "led", "resistor"]

def load(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE)

Path("results").mkdir(exist_ok=True)
for split in ("train", "val"):
    rows = []
    for c in CLASSES:
        files = sorted((ROOT / split / c).glob("*.png"))
        random.seed(0)
        pick = random.sample(files, min(N, len(files)))
        tiles = [cv2.resize(load(f), (S, S), interpolation=cv2.INTER_AREA) for f in pick]
        tiles += [np.full((S, S), 255, np.uint8)] * (N - len(tiles))
        row = np.hstack(tiles)
        cv2.putText(row, c, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 0, 1)
        rows.append(row)
    ok, buf = cv2.imencode(".png", np.vstack(rows))
    buf.tofile(f"results/crops_{split}.png")