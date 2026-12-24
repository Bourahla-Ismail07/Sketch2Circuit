import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import DATASETS_PATH, BATCH_SIZE,TEST_IMAGE_PATH
from s2c.cnn import make_loaders, predict_top3, DEVICE
from s2c.preprocess import preprocess
from s2c.graph import build_topology
from s2c.optimize import fit_temperature, best_circuits
from eval_model import load_model

model = load_model("resnet18_ft")
_, val_loader, _, _ = make_loaders(DATASETS_PATH, BATCH_SIZE)

logits, targets = [], []
with torch.no_grad():
    for x, y in val_loader:
        logits.append(model(x.to(DEVICE)).cpu().numpy())
        targets.append(y.numpy())
print("fitted T:", fit_temperature(np.concatenate(logits), np.concatenate(targets)))

res = preprocess(str(TEST_IMAGE_PATH))
cands = dict(enumerate(predict_top3(model, [s.crop for s in res.symbols])))
topology, stats = build_topology(res.wire_mask, res.symbols)
for h in best_circuits(cands, topology):
    print(round(h["score"], 2), h["labels"], h["violations"])