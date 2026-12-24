import math
from itertools import product

import numpy as np

from config import BEAM_WIDTH, TOP_K_CIRCUITS, LAMBDA, PENALTY_WEIGHTS, TEMPERATURE, PROB_FLOOR
from s2c.graph import apply_labels


def soften(candidates, temperature=TEMPERATURE):
    softened = {}

    for symbol_id, guesses in candidates.items():
        powered = [(name, max(p, PROB_FLOOR) ** (1.0 / temperature)) for name, p in guesses]
        total = sum(value for _, value in powered)
        softened[symbol_id] = [(name, value / total) for name, value in powered]

    return softened


def fit_temperature(logits, targets, grid=None):
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=int)
    grid = np.arange(0.5, 5.0001, 0.05) if grid is None else grid
    rows = np.arange(len(targets))
    best_temperature = 1.0
    best_loss = np.inf

    for temperature in grid:
        z = logits / temperature
        z = z - z.max(axis=1, keepdims=True)
        log_prob = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        loss = -log_prob[rows, targets].mean()

        if loss < best_loss:
            best_loss = loss
            best_temperature = float(temperature)

    return best_temperature


def penalty(circuit):
    components = circuit["components"]
    facts = circuit["facts"]
    types = [component["type"] for component in components]
    violations = []

    if "ground" not in types:
        violations.append("no_ground")

    if "battery" not in types:
        violations.append("no_source")

    for component in components:
        terminals = component["terminals"]
        if component["type"] == "battery" and len(terminals) == 2 and terminals[0] == terminals[1]:
            violations.append("shorted_source")

    violations.extend("floating_net" for _ in facts["floating_nets"])
    violations.extend("bad_terminal_count" for _ in facts["bad_terminal_count"])

    resistor_nodes = set()
    for component in components:
        if component["type"] == "resistor":
            resistor_nodes.update(component["terminals"])

    for component in components:
        if component["type"] in ("led", "diode") and not set(component["terminals"]) & resistor_nodes:
            violations.append("diode_no_resistor")

    total = sum(PENALTY_WEIGHTS[name] for name in violations)

    return total, violations


def argmax_labels(candidates):
    return {
        symbol_id: max(guesses, key=lambda guess: guess[1])[0]
        for symbol_id, guesses in candidates.items()
    }


def make_hypothesis(topology, labels, logprob, lam):
    circuit = apply_labels(topology, labels)
    total, violations = penalty(circuit)

    return {
        "labels": dict(labels),
        "score": logprob - lam * total,
        "logprob": logprob,
        "penalty": total,
        "violations": violations,
        "circuit": circuit
    }


def rank_key(hypothesis):
    return -hypothesis["score"], sorted(hypothesis["labels"].items())


def lookahead_score(candidates, topology, order, labels, logprob, lam):
    full = argmax_labels(candidates)
    full.update(labels)
    rest = sum(
        math.log(max(candidates[symbol_id][0][1], PROB_FLOOR))
        for symbol_id in order
        if symbol_id not in labels
    )
    total, _ = penalty(apply_labels(topology, full))

    return logprob + rest - lam * total


def beam_search(candidates, topology, width=BEAM_WIDTH, lam=LAMBDA, top_k=TOP_K_CIRCUITS):
    order = sorted(candidates)
    beam = [({}, 0.0)]

    for symbol_id in order:
        expanded = []

        for labels, logprob in beam:
            for name, p in candidates[symbol_id]:
                new_labels = dict(labels)
                new_labels[symbol_id] = name
                new_logprob = logprob + math.log(max(p, PROB_FLOOR))
                rank = lookahead_score(candidates, topology, order, new_labels, new_logprob, lam)
                expanded.append((new_labels, new_logprob, rank))

        expanded.sort(key=lambda item: (-item[2], sorted(item[0].items())))
        beam = [(labels, logprob) for labels, logprob, _ in expanded[:width]]

    hypotheses = [make_hypothesis(topology, labels, logprob, lam) for labels, logprob in beam]
    hypotheses.sort(key=rank_key)

    return hypotheses[:top_k]


def exhaustive_search(candidates, topology, lam=LAMBDA, top_k=TOP_K_CIRCUITS):
    order = sorted(candidates)
    hypotheses = []

    for combination in product(*(candidates[symbol_id] for symbol_id in order)):
        labels = {symbol_id: name for symbol_id, (name, _) in zip(order, combination)}
        logprob = sum(math.log(max(p, PROB_FLOOR)) for _, p in combination)
        hypotheses.append(make_hypothesis(topology, labels, logprob, lam))

    hypotheses.sort(key=rank_key)

    return hypotheses[:top_k]


def best_circuits(candidates, topology, temperature=TEMPERATURE, width=BEAM_WIDTH, lam=LAMBDA, top_k=TOP_K_CIRCUITS):
    return beam_search(soften(candidates, temperature), topology, width, lam, top_k)