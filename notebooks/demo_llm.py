import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from s2c.cnn import predict_top3
from s2c.preprocess import preprocess
from s2c.graph import build_topology
from s2c.optimize import best_circuits
from s2c.llm import generate, normalize_circuit, rule_based_netlist
from eval_model import load_model
from config import TEST_IMAGE_PATH

model = load_model("resnet18_ft")
res = preprocess(str(TEST_IMAGE_PATH))
cands = dict(enumerate(predict_top3(model, [s.crop for s in res.symbols])))
topology, _ = build_topology(res.wire_mask, res.symbols)
best = best_circuits(cands, topology)[0]
print("labels:", best["labels"])

values = {}
resistor_values = iter(["1k", "2k"])
for symbol_id, label in best["labels"].items():
    if label == "battery":
        values[symbol_id] = "9"
    elif label == "resistor":
        values[symbol_id] = next(resistor_values)
print("values:", values)

result = generate(best["circuit"], values)
print("\nsource:", result["source"], "| attempts:", result["attempts"])
print("\nNETLIST\n" + result["netlist"])
print("\nEXPLANATION\n" + result["explanation"])
print("\nWARNINGS", result["warnings"])

components, _ = normalize_circuit(best["circuit"], values)
print("\nRULE-BASED NETLIST (for comparison)\n" + rule_based_netlist(components))