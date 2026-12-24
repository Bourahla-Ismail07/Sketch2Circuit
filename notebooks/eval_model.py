import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import CLASSES, NUM_CLASSES, DATASETS_PATH, MODELS_DIR, BATCH_SIZE, TOPK,TEST_IMAGE_PATH
from s2c.cnn import build_model, make_loaders, predict_top3, DEVICE

KIND = "resnet18_ft"
DEMO_IMAGE = TEST_IMAGE_PATH


def load_model(kind):
    checkpoint = torch.load(MODELS_DIR / f"{kind}.pt", map_location=DEVICE)
    model, _ = build_model(kind)
    model.load_state_dict(checkpoint["state"])
    return model.to(DEVICE).eval()


@torch.no_grad()
def per_class_recall(model, loader):
    top1 = np.zeros(NUM_CLASSES)
    top3 = np.zeros(NUM_CLASSES)
    total = np.zeros(NUM_CLASSES)

    for images, targets in loader:
        order = model(images.to(DEVICE)).topk(TOPK, dim=1).indices.cpu()

        for guesses, target in zip(order, targets):
            target = int(target)
            total[target] += 1
            top1[target] += int(guesses[0]) == target
            top3[target] += target in guesses.tolist()

    return top1 / total, top3 / total, total


def print_table(name, top1, top3, total):
    print(f"\n{name}")
    print(f"{'class':<10}{'n':>6}{'top-1':>8}{'top-3':>8}")
    for i, class_name in enumerate(CLASSES):
        print(f"{class_name:<10}{int(total[i]):>6}{top1[i]:>8.2f}{top3[i]:>8.2f}")


def demo_crops(model):
    if not DEMO_IMAGE.exists():
        print("\ndemo image missing, skipped")
        return

    from s2c.preprocess import preprocess

    result = preprocess(DEMO_IMAGE)
    crops = [symbol.crop for symbol in result.symbols]
    print("\ndemo sketch top-3 per symbol")
    for symbol, guesses in zip(result.symbols, predict_top3(model, crops)):
        text = ", ".join(f"{name} {p:.2f}" for name, p in guesses)
        print(f"  symbol {symbol.id} bbox {tuple(symbol.bbox)}: {text}")


def main():
    model = load_model(KIND)
    _, val_loader, test_loader, _ = make_loaders(DATASETS_PATH, BATCH_SIZE)

    print_table("VAL", *per_class_recall(model, val_loader))
    print_table("TEST", *per_class_recall(model, test_loader))
    demo_crops(model)


if __name__ == "__main__":
    main()
