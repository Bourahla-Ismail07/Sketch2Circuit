from pathlib import Path

import cv2
import numpy as np
import pytest

from s2c.graph import (
    skeleton_components,
    build_topology,
    apply_labels,
    match_gaps,
    gap_cost,
    draw_debug,
)

TEST_IMAGE_PATH = Path("data/sketches/test_01.png")


def make_symbols(boxes):
    return [tuple(box) for box in boxes]


def two_symbol_mask():
    mask = np.zeros((200, 300), dtype=np.uint8)
    mask[68:73, 50:250] = 255
    return mask


NEAR_SYMBOLS = [(20, 55, 30, 130), (250, 55, 30, 130)]
FAR_SYMBOLS = [(20, 55, 30, 130), (270, 55, 30, 130)]


def far_mask():
    mask = np.zeros((200, 300), dtype=np.uint8)
    mask[68:73, 50:270] = 255
    return mask


def test_skeleton_components_counts_pieces():
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:24, 10:40] = 255
    mask[60:64, 10:40] = 255
    sk, labels, sizes = skeleton_components(mask)
    assert sk.shape == mask.shape
    assert labels.max() == 2
    assert len(sizes) == 2


def test_single_wire_one_net():
    topology, stats = build_topology(two_symbol_mask(), NEAR_SYMBOLS)
    assert stats["nets_after_repair"] == 1
    assert stats["junk_removed"] == 0
    assert len(topology["contacts"][0]) == 1
    assert len(topology["contacts"][1]) == 1


def test_junk_piece_removed():
    mask = two_symbol_mask()
    mask[150:154, 100:140] = 255
    topology, stats = build_topology(mask, NEAR_SYMBOLS)
    assert stats["junk_removed"] == 1
    assert stats["nets_before_repair"] == 1


def test_gap_repaired():
    mask = far_mask()
    mask[68:73, 140:165] = 0
    topology, stats = build_topology(mask, FAR_SYMBOLS)
    assert stats["nets_before_repair"] == 2
    assert stats["gaps_repaired"] == 1
    assert stats["nets_after_repair"] == 1
    assert stats["false_nodes_removed"] == 1


def test_gap_not_repaired_when_disabled():
    mask = far_mask()
    mask[68:73, 140:165] = 0
    topology, stats = build_topology(mask, FAR_SYMBOLS, repair=False)
    assert stats["gaps_repaired"] == 0
    assert stats["nets_after_repair"] == 2


def test_gap_too_large_not_repaired():
    mask = far_mask()
    mask[68:73, 100:180] = 0
    topology, stats = build_topology(mask, FAR_SYMBOLS)
    assert stats["gaps_repaired"] == 0
    assert stats["nets_after_repair"] == 2


def test_collinear_pair_preferred():
    ends = [
        {"x": 100, "y": 50, "dx": 1.0, "dy": 0.0, "comp": 1, "touches_symbol": False},
        {"x": 120, "y": 50, "dx": -1.0, "dy": 0.0, "comp": 2, "touches_symbol": False},
        {"x": 120, "y": 60, "dx": 0.0, "dy": 1.0, "comp": 3, "touches_symbol": False},
    ]
    assert match_gaps(ends) == [(0, 1)]


def test_gap_cost_rejects_same_piece_and_symbol_ends():
    a = {"x": 0, "y": 0, "dx": 1.0, "dy": 0.0, "comp": 1, "touches_symbol": False}
    b = {"x": 10, "y": 0, "dx": -1.0, "dy": 0.0, "comp": 1, "touches_symbol": False}
    c = {"x": 10, "y": 0, "dx": -1.0, "dy": 0.0, "comp": 2, "touches_symbol": True}
    assert gap_cost(a, b) is None
    assert gap_cost(a, c) is None


def test_symbol_touched_twice_by_same_net():
    mask = np.zeros((200, 300), dtype=np.uint8)
    mask[68:73, 50:99] = 255
    mask[18:23, 50:190] = 255
    mask[18:73, 50:54] = 255
    mask[18:73, 186:190] = 255
    mask[68:73, 141:190] = 255
    topology, stats = build_topology(mask, [(100, 50, 40, 40)], repair=False)
    assert stats["nets_after_repair"] == 1
    assert topology["contacts"][0] == [0, 0]
    assert topology["facts"][0]["type"] == "short_circuit"
    assert topology["facts"][0]["contact_count"] == 2


def test_apply_labels_simple_loop():
    mask = np.zeros((300, 400), dtype=np.uint8)
    mask[48:52, 60:340] = 255
    mask[248:252, 60:340] = 255
    symbols = [(20, 30, 40, 240), (340, 30, 40, 240), (150, 150, 40, 40)]
    topology, _ = build_topology(mask, symbols[:2])
    circuit = apply_labels(topology, {0: "battery", 1: "resistor"})
    assert len(circuit["components"]) == 2
    assert circuit["facts"]["bad_terminal_count"] == []


def test_ground_merges_two_pieces():
    mask = np.zeros((200, 400), dtype=np.uint8)
    mask[68:73, 50:150] = 255
    mask[168:173, 50:150] = 255
    symbols = [(20, 55, 30, 130), (150, 55, 30, 130)]
    topology, stats = build_topology(mask, symbols, repair=False)
    circuit = apply_labels(topology, {0: "ground", 1: "ground"})
    assert circuit["nodes"] == [0]


def test_multiple_ground_symbols():
    mask = np.zeros((300, 400), dtype=np.uint8)
    mask[68:73, 60:240] = 255
    mask[168:173, 60:240] = 255
    symbols = [(20, 55, 40, 40), (240, 55, 60, 40), (20, 155, 40, 40)]
    topology, _ = build_topology(mask, symbols, repair=False)
    circuit = apply_labels(topology, {0: "ground", 1: "resistor", 2: "ground"})
    resistor = [c for c in circuit["components"] if c["type"] == "resistor"][0]
    assert 0 in circuit["nodes"]
    assert len(resistor["terminals"]) >= 1


def test_floating_net_flagged():
    topology, _ = build_topology(two_symbol_mask(), NEAR_SYMBOLS)
    circuit = apply_labels(topology, {0: "resistor", 1: "resistor"})
    assert circuit["facts"]["bad_terminal_count"] != []


def test_values_passed_through():
    topology, _ = build_topology(two_symbol_mask(), NEAR_SYMBOLS)
    circuit = apply_labels(topology, {0: "resistor", 1: "resistor"}, values={0: 1000})
    assert circuit["components"][0]["value"] == 1000
    assert circuit["components"][1]["value"] is None


def test_draw_debug_writes_file(tmp_path):
    mask = far_mask()
    mask[68:73, 140:165] = 0
    topology, _ = build_topology(mask, FAR_SYMBOLS)
    image = np.full(mask.shape, 255, dtype=np.uint8)
    out = tmp_path / "debug.png"
    result = draw_debug(topology, image, out)
    assert out.exists()
    assert result.shape == mask.shape + (3,)


def test_demo_sketch():
    if not TEST_IMAGE_PATH.exists():
        pytest.skip("demo image missing")
    from s2c.preprocess import preprocess
    res = preprocess(TEST_IMAGE_PATH)
    topology, stats = build_topology(res.wire_mask, res.symbols)
    assert stats["nets_after_repair"] <= stats["nets_before_repair"]
    assert stats["nets_after_repair"] >= 1