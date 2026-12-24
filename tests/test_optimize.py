import math

import numpy as np
import pytest

from s2c.graph import build_topology, apply_labels
from s2c.optimize import (
    soften,
    fit_temperature,
    penalty,
    argmax_labels,
    beam_search,
    exhaustive_search,
    best_circuits,
)

CLASSES = ["battery", "capacitor", "diode", "ground", "inductor", "led", "resistor"]
CORRECT = {0: "battery", 1: "resistor", 2: "resistor", 3: "ground"}
LOOP_SYMBOLS = [(40, 100, 40, 80), (200, 20, 100, 40), (420, 100, 40, 100), (200, 240, 60, 50)]


def loop_topology():
    mask = np.zeros((300, 500), dtype=np.uint8)
    mask[38:43, 58:443] = 255
    mask[258:263, 58:443] = 255
    mask[38:263, 58:63] = 255
    mask[38:263, 438:443] = 255

    for x, y, w, h in LOOP_SYMBOLS:
        mask[y:y + h, x:x + w] = 0

    topology, _ = build_topology(mask, LOOP_SYMBOLS)

    return topology


def chain_topology(count):
    mask = np.zeros((200, 1200), dtype=np.uint8)
    mask[98:103, 0:1190] = 255
    symbols = [(60 + 110 * i, 60, 40, 80) for i in range(count)]

    for x, y, w, h in symbols:
        mask[y:y + h, x:x + w] = 0

    topology, _ = build_topology(mask, symbols)

    return topology


def guesses(first, second, third, pa=0.8, pb=0.15, pc=0.05):
    return [(first, pa), (second, pb), (third, pc)]


def confident_candidates():
    return {
        0: guesses("battery", "capacitor", "resistor"),
        1: guesses("resistor", "inductor", "diode"),
        2: guesses("resistor", "inductor", "diode"),
        3: guesses("ground", "battery", "resistor"),
    }


def random_candidates(rng, count):
    candidates = {}

    for symbol_id in range(count):
        names = rng.choice(CLASSES, size=3, replace=False)
        probs = np.sort(rng.dirichlet([1, 1, 1]))[::-1]
        candidates[symbol_id] = [(str(name), float(p)) for name, p in zip(names, probs)]

    return candidates


def test_loop_topology_is_four_nets():
    topology = loop_topology()
    assert len(topology["nets"]) == 4
    circuit = apply_labels(topology, CORRECT)
    assert circuit["nodes"] == [0, 1, 2]
    assert circuit["facts"]["floating_nets"] == []
    assert circuit["facts"]["bad_terminal_count"] == []


def test_correct_top1_has_no_violations():
    best = beam_search(confident_candidates(), loop_topology())[0]
    assert best["labels"] == CORRECT
    assert best["violations"] == []
    assert best["penalty"] == 0.0


def test_fiche_example_battery_beats_capacitor():
    candidates = confident_candidates()
    candidates[0] = [("capacitor", 0.45), ("battery", 0.40), ("resistor", 0.15)]
    topology = loop_topology()
    assert argmax_labels(candidates)[0] == "capacitor"
    _, violations = penalty(apply_labels(topology, argmax_labels(candidates)))
    assert "no_source" in violations
    assert beam_search(candidates, topology)[0]["labels"][0] == "battery"


def test_demo_capacitor_first_is_fixed():
    candidates = confident_candidates()
    candidates[0] = [("capacitor", 0.61), ("battery", 0.25), ("resistor", 0.10)]
    best = best_circuits(candidates, loop_topology())[0]
    assert best["labels"] == CORRECT
    assert best["violations"] == []


def test_confident_mistake_needs_temperature():
    candidates = confident_candidates()
    candidates[0] = [("capacitor", 0.998), ("battery", 0.0015), ("resistor", 0.0005)]
    topology = loop_topology()
    cold = best_circuits(candidates, topology, temperature=1.0)[0]
    warm = best_circuits(candidates, topology, temperature=3.0)[0]
    assert cold["labels"][0] == "capacitor"
    assert warm["labels"][0] == "battery"


def test_missing_ground_is_recovered():
    candidates = confident_candidates()
    candidates[3] = [("resistor", 0.5), ("ground", 0.4), ("capacitor", 0.1)]
    topology = loop_topology()
    _, violations = penalty(apply_labels(topology, argmax_labels(candidates)))
    assert "no_ground" in violations
    assert beam_search(candidates, topology)[0]["labels"][3] == "ground"


def test_led_without_resistor_is_penalised():
    topology = loop_topology()
    _, bad = penalty(apply_labels(topology, {0: "battery", 1: "led", 2: "led", 3: "ground"}))
    _, good = penalty(apply_labels(topology, {0: "battery", 1: "led", 2: "resistor", 3: "ground"}))
    assert bad.count("diode_no_resistor") == 2
    assert "diode_no_resistor" not in good


def test_shorted_battery_is_penalised():
    mask = np.zeros((200, 300), dtype=np.uint8)
    mask[68:73, 50:99] = 255
    mask[18:23, 50:190] = 255
    mask[18:73, 50:54] = 255
    mask[18:73, 186:190] = 255
    mask[68:73, 141:190] = 255
    topology, _ = build_topology(mask, [(100, 50, 40, 40)], repair=False)
    _, violations = penalty(apply_labels(topology, {0: "battery"}))
    assert "shorted_source" in violations


def test_lambda_zero_equals_argmax():
    candidates = confident_candidates()
    candidates[0] = [("capacitor", 0.45), ("battery", 0.40), ("resistor", 0.15)]
    best = beam_search(candidates, loop_topology(), lam=0.0)[0]
    assert best["labels"] == argmax_labels(candidates)


def test_soften_temperature_one_is_identity():
    candidates = {0: [("battery", 0.7), ("capacitor", 0.2), ("resistor", 0.1)]}
    softened = soften(candidates, temperature=1.0)
    for (name_a, p_a), (name_b, p_b) in zip(candidates[0], softened[0]):
        assert name_a == name_b
        assert p_a == pytest.approx(p_b)


def test_soften_flattens_and_keeps_order():
    candidates = {0: [("battery", 0.7), ("capacitor", 0.2), ("resistor", 0.1)]}
    softened = soften(candidates, temperature=3.0)[0]
    assert sum(p for _, p in softened) == pytest.approx(1.0)
    assert [name for name, _ in softened] == ["battery", "capacitor", "resistor"]
    assert softened[0][1] < 0.7
    assert softened[0][1] > softened[1][1] > softened[2][1]


def test_soften_zero_probability_is_safe():
    softened = soften({0: [("battery", 1.0), ("capacitor", 0.0), ("resistor", 0.0)]}, temperature=2.0)[0]
    assert all(math.isfinite(math.log(p)) for _, p in softened)


def test_beam_matches_exhaustive_when_width_is_large():
    topology = loop_topology()
    rng = np.random.default_rng(0)

    for _ in range(15):
        candidates = random_candidates(rng, 4)
        beam = beam_search(candidates, topology, width=81, top_k=5)
        full = exhaustive_search(candidates, topology, top_k=5)
        assert [h["labels"] for h in beam] == [h["labels"] for h in full]
        assert [h["score"] for h in beam] == pytest.approx([h["score"] for h in full])


def test_small_beam_usually_finds_exhaustive_best():
    topology = loop_topology()
    rng = np.random.default_rng(1)
    agree = 0

    for _ in range(20):
        candidates = random_candidates(rng, 4)
        beam = beam_search(candidates, topology, width=10)[0]
        full = exhaustive_search(candidates, topology)[0]
        agree += beam["labels"] == full["labels"]

    assert agree >= 19


def test_output_is_deterministic():
    candidates = confident_candidates()
    topology = loop_topology()
    first = beam_search(candidates, topology, top_k=5)
    second = beam_search(candidates, topology, top_k=5)
    assert [h["labels"] for h in first] == [h["labels"] for h in second]
    assert [h["score"] for h in first] == [h["score"] for h in second]


def test_output_is_sorted_and_distinct():
    hypotheses = beam_search(confident_candidates(), loop_topology(), top_k=5)
    scores = [h["score"] for h in hypotheses]
    keys = [tuple(sorted(h["labels"].items())) for h in hypotheses]
    assert len(hypotheses) <= 5
    assert scores == sorted(scores, reverse=True)
    assert len(set(keys)) == len(keys)


def test_zero_probability_does_not_crash():
    candidates = confident_candidates()
    candidates[0] = [("battery", 1.0), ("capacitor", 0.0), ("resistor", 0.0)]
    hypotheses = beam_search(candidates, loop_topology(), top_k=5)
    assert all(math.isfinite(h["score"]) for h in hypotheses)


def test_hypothesis_carries_circuit():
    best = beam_search(confident_candidates(), loop_topology())[0]
    assert best["circuit"]["nodes"] == [0, 1, 2]
    assert [c["type"] for c in best["circuit"]["components"]] == ["battery", "resistor", "resistor", "ground"]


def test_ten_symbols_run_fast():
    import time

    topology = chain_topology(10)
    candidates = {i: guesses("resistor", "capacitor", "inductor") for i in range(10)}
    start = time.perf_counter()
    result = beam_search(candidates, topology, width=50)
    assert time.perf_counter() - start < 1.0
    assert len(result) >= 1


def test_fit_temperature_recovers_scale():
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 3, size=(4000, 7))
    z = logits / 2.0
    probs = np.exp(z - z.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    targets = np.array([rng.choice(7, p=row) for row in probs])
    assert fit_temperature(logits, targets) == pytest.approx(2.0, abs=0.4)