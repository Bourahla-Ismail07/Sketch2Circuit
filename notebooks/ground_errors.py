import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import CLASSES, DATASETS_PATH, BATCH_SIZE
from s2c.cnn import make_loaders, DEVICE
from eval_model import load_model

KIND = "resnet18_ft"
TARGET = "ground"
MAX_CROPS = 24
COLUMNS = 6
OUTPUT = Path("results/ground_errors.png")


@torch.no_grad()
def main():
    model = load_model(KIND)
    _, _, test_loader, _ = make_loaders(DATASETS_PATH, BATCH_SIZE)
    samples = test_loader.dataset.samples
    target_index = CLASSES.index(TARGET)

    predictions = []
    for images, _ in test_loader:
        predictions.extend(model(images.to(DEVICE)).argmax(dim=1).cpu().tolist())

    tiles = []
    total = Counter()
    wrong = Counter()
    for (path, label), prediction in zip(samples, predictions):
        if label != target_index:
            continue

        drafter = Path(path).name.split("_")[0]
        total[drafter] += 1
        if prediction == target_index:
            continue

        wrong[drafter] += 1

        data = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        image = cv2.cvtColor(cv2.resize(image, (160, 160)), cv2.COLOR_GRAY2BGR)
        cv2.putText(image, CLASSES[prediction], (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        tiles.append(image)

    print(f"{sum(wrong.values())} {TARGET} crops misclassified in test")
    for drafter in sorted(total):
        print(f"  {drafter}: {wrong[drafter]}/{total[drafter]} wrong")
    tiles = tiles[:MAX_CROPS]
    while len(tiles) % COLUMNS:
        tiles.append(np.full((160, 160, 3), 255, dtype=np.uint8))

    rows = [np.hstack(tiles[i:i + COLUMNS]) for i in range(0, len(tiles), COLUMNS)]
    OUTPUT.parent.mkdir(exist_ok=True)
    success, buffer = cv2.imencode(".png", np.vstack(rows))
    buffer.tofile(str(OUTPUT))
    print(f"saved {OUTPUT}")


if __name__ == "__main__":
    main()