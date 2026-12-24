import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from config import (NGSPICE_PATH, NGSPICE_TIMEOUT, VOLTAGE_TOL, VOLTAGE_ABS_TOL,
                    DIODE_IS, DIODE_N, LED_IS, LED_N, LED_RS, GMIN)

THERMAL_VOLTAGE = 0.02585
MAX_ITERATIONS = 400
CONVERGENCE_TOL = 1e-9
DIODE_PARAMS = {
    "diode": (DIODE_IS, DIODE_N, 0.0),
    "led": (LED_IS, LED_N, LED_RS)
}
BLOCKING = ("no_ground", "shorted_source", "source_conflict")
ERROR_WORDS = ("error", "singular", "no such", "unknown", "could not find", "unrecognized", "not parsed")
OUTPUT_LINE = re.compile(r"^\s*([A-Za-z_]*\(?[\w#.:]+\)?)\s*=\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*$")


def structural_issues(components):
    issues = []
    counts = {}
    batteries = []

    for component in components:
        for node in component["nodes"]:
            counts[node] = counts.get(node, 0) + 1

        if component["type"] == "battery":
            batteries.append(component)

    if 0 not in counts:
        issues.append(("no_ground", "No ground: node 0 is missing, so voltages have no reference."))

    if not batteries:
        issues.append(("no_source", "No voltage source: every node stays at 0 V."))

    for battery in batteries:
        first, second = battery["nodes"]

        if first == second:
            issues.append(("shorted_source", f"{battery['name']} is shorted: both terminals are on node {first}."))

    for index, first in enumerate(batteries):
        for second in batteries[index + 1:]:
            if set(first["nodes"]) != set(second["nodes"]) or first["nodes"][0] == first["nodes"][1]:
                continue

            same_direction = first["nodes"][0] == second["nodes"][0]
            effective = second["value"] if same_direction else -second["value"]

            if abs(first["value"] - effective) > 1e-12:
                issues.append(("source_conflict", f"{first['name']} and {second['name']} are in parallel with different voltages."))

    for node, count in sorted(counts.items()):
        if node != 0 and count == 1:
            issues.append(("floating", f"Node {node} is connected to only one terminal."))

    parent = {node: node for node in counts}

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for component in components:
        if component["type"] != "capacitor":
            first, second = component["nodes"]
            parent[find(first)] = find(second)

    if 0 in counts:
        for node in sorted(counts):
            if find(node) != find(0):
                issues.append(("no_dc_path", f"Node {node} has no DC path to ground (only capacitors reach it)."))

    return issues


def structural_errors(components):
    return [text for _, text in structural_issues(components)]


def pnjlim(new, old, vt, vcrit):
    if new > vcrit and abs(new - old) > 2 * vt:
        if old > 0:
            argument = 1 + (new - old) / vt
            new = old + vt * math.log(argument) if argument > 0 else vcrit
        else:
            new = vt * math.log(new / vt)

    return new


def diode_point(vd, saturation, vt):
    exponent = math.exp(min(vd / vt, 80.0))
    return saturation * (exponent - 1.0), saturation * exponent / vt + GMIN


def failure(errors, warnings=None):
    return {
        "ok": False,
        "errors": list(errors),
        "warnings": list(warnings or []),
        "converged": False,
        "voltages": {},
        "currents": {},
        "power": {},
        "dv": {}
    }


def solve_dc(components):
    issues = structural_issues(components)
    warnings = [text for code, text in issues if code not in BLOCKING]
    blocking = [text for code, text in issues if code in BLOCKING]

    if blocking:
        return failure(blocking, warnings)

    nodes = sorted({node for component in components for node in component["nodes"]} - {0})
    index = {node: position for position, node in enumerate(nodes)}
    branches = [c for c in components if c["type"] in ("battery", "inductor")]
    branch_index = {c["name"]: len(nodes) + position for position, c in enumerate(branches)}
    diodes = [c for c in components if c["type"] in DIODE_PARAMS]
    size = len(nodes) + len(branches)

    if size == 0:
        return failure(["The circuit has no nodes to solve."], warnings)

    def position(node):
        return index.get(node)

    base = np.zeros((size, size))
    rhs = np.zeros(size)

    for k in range(len(nodes)):
        base[k, k] += GMIN

    def stamp_conductance(matrix, first, second, g):
        a, b = position(first), position(second)

        if a is not None:
            matrix[a, a] += g
        if b is not None:
            matrix[b, b] += g
        if a is not None and b is not None:
            matrix[a, b] -= g
            matrix[b, a] -= g

    for component in components:
        kind = component["type"]
        first, second = component["nodes"]

        if kind == "resistor":
            if component["value"] <= 0:
                return failure([f"{component['name']} has a non-positive resistance."], warnings)

            stamp_conductance(base, first, second, 1.0 / component["value"])
        elif kind in ("battery", "inductor"):
            row = branch_index[component["name"]]
            a, b = position(first), position(second)

            if a is not None:
                base[a, row] += 1.0
                base[row, a] += 1.0
            if b is not None:
                base[b, row] -= 1.0
                base[row, b] -= 1.0

            rhs[row] = component["value"] if kind == "battery" else 0.0

    state = {c["name"]: 0.0 for c in diodes}
    vcrit = {c["name"]: THERMAL_VOLTAGE * DIODE_PARAMS[c["type"]][1] * math.log(
        THERMAL_VOLTAGE * DIODE_PARAMS[c["type"]][1] / (math.sqrt(2) * DIODE_PARAMS[c["type"]][0])) for c in diodes}
    solution = None
    converged = not diodes
    iterations = 1 if not diodes else MAX_ITERATIONS

    for _ in range(iterations):
        matrix = base.copy()
        vector = rhs.copy()
        companions = {}

        for component in diodes:
            saturation, emission, series = DIODE_PARAMS[component["type"]]
            vt = THERMAL_VOLTAGE * emission
            current, conductance = diode_point(state[component["name"]], saturation, vt)
            scale = 1.0 + conductance * series
            effective = conductance / scale
            equivalent = (current - conductance * state[component["name"]]) / scale
            first, second = component["nodes"]
            a, b = position(first), position(second)
            stamp_conductance(matrix, first, second, effective)

            if a is not None:
                vector[a] -= equivalent
            if b is not None:
                vector[b] += equivalent

            companions[component["name"]] = (effective, equivalent, series, vt)

        try:
            solution = np.linalg.solve(matrix, vector)
        except np.linalg.LinAlgError:
            return failure(["The circuit equations are singular: check for a loop of ideal sources or a missing connection."], warnings)

        if not diodes:
            break

        settled = True

        for component in diodes:
            effective, equivalent, series, vt = companions[component["name"]]
            first, second = component["nodes"]
            va = solution[position(first)] if position(first) is not None else 0.0
            vb = solution[position(second)] if position(second) is not None else 0.0
            current = effective * (va - vb) + equivalent
            target = (va - vb) - current * series
            limited = pnjlim(target, state[component["name"]], vt, vcrit[component["name"]])

            if abs(target - state[component["name"]]) > CONVERGENCE_TOL + 1e-7 * abs(target) or limited != target:
                settled = False

            state[component["name"]] = limited

        if settled:
            converged = True
            break

    if not converged:
        return failure(["The diode equations did not converge."], warnings)

    voltages = {0: 0.0}
    for node in nodes:
        voltages[node] = float(solution[index[node]])

    currents = {}
    power = {}
    dv = {}

    for component in components:
        name = component["name"]
        kind = component["type"]
        first, second = component["nodes"]
        drop = voltages[first] - voltages[second]

        if kind == "resistor":
            current = drop / component["value"]
        elif kind in ("battery", "inductor"):
            current = float(solution[branch_index[name]])
        elif kind in DIODE_PARAMS:
            effective, equivalent, _, _ = companions[name]
            current = float(effective * drop + equivalent)
        else:
            current = 0.0

        currents[name] = current
        dv[name] = drop
        power[name] = drop * current

    return {
        "ok": True,
        "errors": [],
        "warnings": warnings,
        "converged": True,
        "voltages": voltages,
        "currents": currents,
        "power": power,
        "dv": dv
    }


def prepare_netlist(netlist):
    lines = [line for line in netlist.splitlines() if line.strip().lower() not in (".op", ".end")]
    lines = [line for line in lines if line.strip()]
    lines.insert(0, "* sketch2circuit")
    lines.extend([".control", "op", "print all", "quit", ".endc", ".end"])

    return "\n".join(lines) + "\n"


def parse_ngspice_output(text):
    voltages = {0: 0.0}
    currents = {}

    for line in text.splitlines():
        match = OUTPUT_LINE.match(line)

        if not match:
            continue

        name = match.group(1).lower()
        value = float(match.group(2))

        if "#branch" in name:
            currents[name.split("#")[0].upper()] = value
        elif name.startswith("i(") and name.endswith(")"):
            currents[name[2:-1].upper()] = value
        else:
            node = name[2:-1] if name.startswith("v(") and name.endswith(")") else name

            if node.isdigit():
                voltages[int(node)] = value

    return voltages, currents


def ngspice_executable():
    if NGSPICE_PATH and Path(NGSPICE_PATH).exists():
        return str(NGSPICE_PATH)

    return shutil.which("ngspice_con") or shutil.which("ngspice")


def ngspice_failure(errors):
    return {"ok": False, "voltages": {}, "currents": {}, "errors": list(errors)}


def error_lines(text, limit=3):
    lines = [line.strip() for line in text.splitlines() if any(word in line.lower() for word in ERROR_WORDS)]

    return lines[:limit]


def run_ngspice(netlist):
    executable = ngspice_executable()

    if executable is None:
        return ngspice_failure([f"ngspice was not found (NGSPICE_PATH = {NGSPICE_PATH})."])

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "circuit.cir"
        path.write_text(prepare_netlist(netlist), encoding="utf-8")

        try:
            completed = subprocess.run([executable, "-b", str(path)], capture_output=True, text=True,
                                       timeout=NGSPICE_TIMEOUT, cwd=folder)
        except subprocess.TimeoutExpired:
            return ngspice_failure([f"ngspice did not finish within {NGSPICE_TIMEOUT} s."])
        except OSError as exc:
            return ngspice_failure([f"ngspice could not be started: {exc}"])

    output = (completed.stdout or "") + "\n" + (completed.stderr or "")
    voltages, currents = parse_ngspice_output(output)
    found_nodes = len(voltages) > 1
    flagged = error_lines(output)

    if completed.returncode != 0 or not found_nodes or any(line.lower().startswith("error") for line in flagged):
        messages = flagged or ["ngspice returned no node voltages."]

        return ngspice_failure(messages)

    return {"ok": True, "voltages": voltages, "currents": currents, "errors": []}


def ngspice_errors(netlist):
    if ngspice_executable() is None:
        return []

    return run_ngspice(netlist)["errors"]


def as_values(data):
    if isinstance(data, dict):
        return list(data.values())

    return list(data)


def voltages_match(found, truth, tol=VOLTAGE_TOL, abs_tol=VOLTAGE_ABS_TOL):
    first = sorted(as_values(found))
    second = sorted(as_values(truth))

    if len(first) != len(second):
        return False

    return all(abs(a - b) <= max(tol * abs(b), abs_tol) for a, b in zip(first, second))


def cross_check(components, netlist):
    python = solve_dc(components)
    spice = run_ngspice(netlist)
    match = voltages_match(python["voltages"], spice["voltages"]) if python["ok"] and spice["ok"] else None

    return {"python": python, "ngspice": spice, "match": match}


def bootstrap_interval(flags, resamples=10000, seed=0):
    flags = np.asarray(flags, dtype=float)

    if len(flags) == 0:
        return (0.0, 0.0)

    generator = np.random.default_rng(seed)
    draws = generator.choice(flags, size=(resamples, len(flags)), replace=True).mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])

    return (float(low), float(high))


def score_summary(results, resamples=10000, seed=0):
    total = len(results)
    simulates = [bool(item["simulates"]) for item in results]
    correct = [bool(item["correct"]) for item in results]

    return {
        "n": total,
        "simulates": sum(simulates),
        "correct": sum(correct),
        "simulates_pct": 100.0 * sum(simulates) / total if total else 0.0,
        "correct_pct": 100.0 * sum(correct) / total if total else 0.0,
        "simulates_ci": bootstrap_interval(simulates, resamples, seed),
        "correct_ci": bootstrap_interval(correct, resamples, seed)
    }