import math
import stat
import sys
from pathlib import Path

import pytest

import s2c.sim as sim
from s2c.sim import (solve_dc, structural_errors, structural_issues, voltages_match, prepare_netlist,
                     parse_ngspice_output, run_ngspice, ngspice_errors, score_summary, cross_check)

NGSPICE_MISSING = sim.ngspice_executable() is None

DIVIDER = [
    {"name": "V1", "type": "battery", "nodes": [2, 0], "value": 9.0},
    {"name": "R1", "type": "resistor", "nodes": [2, 1], "value": 1000.0},
    {"name": "R2", "type": "resistor", "nodes": [1, 0], "value": 2000.0}
]
DIVIDER_NETLIST = "* divider\nV1 2 0 DC 9\nR1 2 1 1000\nR2 1 0 2000\n.op\n.end"


def circuit(*items):
    return [{"name": n, "type": t, "nodes": list(nodes), "value": v} for n, t, nodes, v in items]


def test_divider_voltages():
    result = solve_dc(DIVIDER)

    assert result["ok"]
    assert sorted(result["voltages"].values()) == pytest.approx([0.0, 6.0, 9.0], abs=1e-6)


def test_divider_closed_form():
    result = solve_dc(DIVIDER)

    assert result["voltages"][1] == pytest.approx(9.0 * 2000 / 3000, abs=1e-6)


def test_battery_current_magnitude_and_sign():
    result = solve_dc(DIVIDER)

    assert abs(result["currents"]["V1"]) == pytest.approx(9 / 3000, rel=1e-6)
    assert result["currents"]["V1"] < 0
    assert result["power"]["V1"] < 0


def test_resistor_power():
    result = solve_dc(DIVIDER)

    for name, resistance in (("R1", 1000.0), ("R2", 2000.0)):
        assert result["power"][name] == pytest.approx(result["dv"][name] ** 2 / resistance, rel=1e-6)


def test_capacitor_blocks_dc():
    parts = circuit(("V1", "battery", (3, 0), 5.0), ("C1", "capacitor", (3, 1), 1e-6), ("R1", "resistor", (1, 0), 1000.0))
    result = solve_dc(parts)

    assert result["ok"]
    assert result["voltages"][1] == pytest.approx(0.0, abs=1e-6)
    assert result["currents"]["C1"] == 0.0


def test_inductor_is_a_wire():
    parts = circuit(("V1", "battery", (3, 0), 5.0), ("L1", "inductor", (3, 1), 1e-3), ("R1", "resistor", (1, 0), 1000.0))
    result = solve_dc(parts)

    assert result["voltages"][1] == pytest.approx(5.0, abs=1e-6)
    assert result["currents"]["L1"] == pytest.approx(5e-3, rel=1e-6)


def test_mesh_three_resistors():
    parts = circuit(("V1", "battery", (1, 0), 12.0), ("R1", "resistor", (1, 2), 100.0),
                    ("R2", "resistor", (2, 3), 200.0), ("R3", "resistor", (3, 0), 300.0))
    result = solve_dc(parts)

    assert result["voltages"][2] == pytest.approx(12.0 * 500 / 600, abs=1e-6)
    assert result["voltages"][3] == pytest.approx(12.0 * 300 / 600, abs=1e-6)


def test_no_ground():
    parts = circuit(("V1", "battery", (1, 2), 9.0), ("R1", "resistor", (1, 2), 100.0))

    assert any("ground" in text for text in structural_errors(parts))

    result = solve_dc(parts)

    assert not result["ok"]
    assert result["errors"]


def test_floating_node_named():
    parts = circuit(("V1", "battery", (1, 0), 9.0), ("R1", "resistor", (1, 2), 100.0))

    assert any("Node 2" in text for text in structural_errors(parts))
    assert solve_dc(parts)["ok"]


def test_shorted_battery():
    parts = circuit(("V1", "battery", (1, 1), 9.0), ("R1", "resistor", (1, 0), 100.0))
    codes = [code for code, _ in structural_issues(parts)]

    assert "shorted_source" in codes
    assert not solve_dc(parts)["ok"]


def test_parallel_batteries_conflict():
    parts = circuit(("V1", "battery", (1, 0), 9.0), ("V2", "battery", (1, 0), 5.0), ("R1", "resistor", (1, 0), 100.0))

    assert "source_conflict" in [code for code, _ in structural_issues(parts)]
    assert not solve_dc(parts)["ok"]


def test_opposite_polarity_batteries_conflict():
    parts = circuit(("V1", "battery", (1, 0), 9.0), ("V2", "battery", (0, 1), 9.0), ("R1", "resistor", (1, 0), 100.0))

    assert "source_conflict" in [code for code, _ in structural_issues(parts)]


def test_no_source_warns_but_solves():
    parts = circuit(("R1", "resistor", (1, 0), 100.0), ("R2", "resistor", (1, 0), 100.0))
    result = solve_dc(parts)

    assert result["ok"]
    assert any("voltage source" in text for text in result["warnings"])


def test_capacitor_only_node_warns():
    parts = circuit(("V1", "battery", (1, 0), 5.0), ("C1", "capacitor", (1, 2), 1e-6), ("C2", "capacitor", (2, 0), 1e-6))
    result = solve_dc(parts)

    assert result["ok"]
    assert any("DC path" in text for text in result["warnings"])


def test_led_circuit_is_self_consistent():
    parts = circuit(("V1", "battery", (2, 0), 9.0), ("R1", "resistor", (2, 1), 330.0), ("D1", "led", (1, 0), None))
    result = solve_dc(parts)
    forward = result["voltages"][1]
    current = result["currents"]["D1"]
    junction = forward - current * sim.LED_RS
    expected = sim.LED_IS * (math.exp(junction / (sim.THERMAL_VOLTAGE * sim.LED_N)) - 1)

    assert result["converged"]
    assert 1.4 < forward < 2.2
    assert current == pytest.approx((9.0 - forward) / 330.0, rel=1e-6)
    assert current == pytest.approx(expected, rel=1e-3)


def test_reversed_diode_blocks():
    parts = circuit(("V1", "battery", (2, 0), 9.0), ("R1", "resistor", (2, 1), 330.0), ("D1", "diode", (0, 1), None))
    result = solve_dc(parts)

    assert result["ok"]
    assert abs(result["currents"]["D1"]) < 1e-9
    assert result["voltages"][1] == pytest.approx(9.0, abs=1e-3)


def test_forward_silicon_diode_drop():
    parts = circuit(("V1", "battery", (2, 0), 5.0), ("R1", "resistor", (2, 1), 1000.0), ("D1", "diode", (1, 0), None))
    result = solve_dc(parts)

    assert 0.55 < result["voltages"][1] < 0.8


def test_voltages_match_tolerance():
    assert voltages_match([0, 6.0, 9.0], [0, 6.03, 9.0])
    assert not voltages_match([0, 6.0, 9.0], [0, 6.2, 9.0])


def test_voltages_match_abs_tolerance():
    assert voltages_match([0.0], [1e-9])


def test_voltages_match_permuted_nodes():
    assert voltages_match({0: 0, 1: 6.0, 2: 9.0}, {0: 0, 1: 9.0, 2: 6.0})


def test_voltages_match_different_length():
    assert not voltages_match([0, 1], [0, 1, 2])


def test_prepare_netlist():
    text = prepare_netlist(DIVIDER_NETLIST)
    lines = [line.strip().lower() for line in text.splitlines()]

    assert ".control" in lines
    assert "op" in lines
    assert "print all" in lines
    assert lines.count(".end") == 1
    assert ".op" not in lines
    assert lines[0].startswith("*")


def test_parse_both_output_styles():
    new_style = "Doing analysis at TEMP = 27.000000 and TNOM = 27.000000\nv1#branch = -3.00000e-03\n2 = 9.000000e+00\n1 = 6.000000e+00\n"
    old_style = "v(2) = 9\nv(1) = 6\ni(v1) = -3e-3\n"

    for text in (new_style, old_style):
        voltages, currents = parse_ngspice_output(text)

        assert voltages == {0: 0.0, 1: 6.0, 2: 9.0}
        assert currents == {"V1": -0.003}


def test_run_ngspice_missing(monkeypatch):
    monkeypatch.setattr(sim, "ngspice_executable", lambda: None)

    result = run_ngspice(DIVIDER_NETLIST)

    assert not result["ok"]
    assert "not found" in result["errors"][0]
    assert ngspice_errors(DIVIDER_NETLIST) == []


@pytest.mark.skipif(sys.platform.startswith("win"), reason="fake ngspice is a shell script")
def test_run_ngspice_with_fake_executable(tmp_path, monkeypatch):
    script = tmp_path / "fake_ngspice"
    script.write_text("#!/bin/sh\necho 'v1#branch = -3.0e-03'\necho '2 = 9.0e+00'\necho '1 = 6.0e+00'\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(sim, "ngspice_executable", lambda: str(script))

    result = run_ngspice(DIVIDER_NETLIST)

    assert result["ok"]
    assert result["voltages"] == {0: 0.0, 1: 6.0, 2: 9.0}


@pytest.mark.skipif(sys.platform.startswith("win"), reason="fake ngspice is a shell script")
def test_run_ngspice_reports_errors(tmp_path, monkeypatch):
    script = tmp_path / "fake_ngspice"
    script.write_text("#!/bin/sh\necho 'Error: unknown parameter abc on line 3'\necho 'circuit not parsed'\nexit 1\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(sim, "ngspice_executable", lambda: str(script))

    result = run_ngspice("R1 1 2 abc")

    assert not result["ok"]
    assert "abc" in result["errors"][0]
    assert len(result["errors"]) <= 3


@pytest.mark.skipif(sys.platform.startswith("win"), reason="fake ngspice is a shell script")
def test_ngspice_errors_feed_the_llm_retry(tmp_path, monkeypatch):
    from s2c.llm import generate

    script = tmp_path / "fake_ngspice"
    script.write_text("#!/bin/sh\necho 'Error: singular matrix'\nexit 1\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(sim, "ngspice_executable", lambda: str(script))
    topology = {"components": [
        {"symbol_id": 0, "type": "battery", "terminals": [2, 0], "value": None},
        {"symbol_id": 1, "type": "resistor", "terminals": [2, 1], "value": None},
        {"symbol_id": 2, "type": "resistor", "terminals": [1, 0], "value": None},
        {"symbol_id": 3, "type": "ground", "terminals": [0], "value": None}],
        "nodes": [0, 1, 2], "facts": {"shorted": [], "floating_nets": [], "bad_terminal_count": []}}
    prompts = []

    def fake_llm(messages):
        prompts.append(str(messages))

        return '{"netlist": "V1 2 0 DC 9\\nR1 2 1 1000\\nR2 1 0 2000\\n.op\\n.end", "explanation": "V1 drives R1 and R2.", "warnings": []}'

    result = generate(topology, {0: "9", 1: "1k", 2: "2k"}, llm_call=fake_llm, simulate=sim.ngspice_errors)

    assert result["source"] == "rule_based"
    assert len(prompts) >= 2
    assert "singular" in prompts[1]


@pytest.mark.skipif(NGSPICE_MISSING, reason="ngspice is not installed")
def test_ngspice_matches_python_on_divider():
    result = cross_check(DIVIDER, DIVIDER_NETLIST)

    assert result["ngspice"]["ok"], result["ngspice"]["errors"]
    assert result["match"] is True

    for node, volts in result["python"]["voltages"].items():
        assert result["ngspice"]["voltages"][node] == pytest.approx(volts, abs=1e-6)


@pytest.mark.skipif(NGSPICE_MISSING, reason="ngspice is not installed")
def test_ngspice_typo_is_reported():
    result = run_ngspice("* typo\nV1 2 0 DC 9\nR1 2 1 abc\nR2 1 0 2000\n.op\n.end")

    assert not result["ok"]
    assert 1 <= len(result["errors"]) <= 3


@pytest.mark.skipif(NGSPICE_MISSING, reason="ngspice is not installed")
def test_ngspice_led_agrees_with_python():
    parts = circuit(("V1", "battery", (2, 0), 9.0), ("R1", "resistor", (2, 1), 330.0), ("D1", "led", (1, 0), None))
    netlist = "* led\nV1 2 0 DC 9\nR1 2 1 330\nD1 1 0 LED\n.model LED D(IS=1e-18 N=1.8 RS=5)\n.op\n.end"
    result = cross_check(parts, netlist)

    assert result["match"] is True


def test_score_summary():
    results = [{"simulates": True, "correct": index < 17} for index in range(20)]
    summary = score_summary(results, resamples=2000)

    assert summary["n"] == 20
    assert summary["simulates"] == 20
    assert summary["correct"] == 17
    assert summary["correct_pct"] == pytest.approx(85.0)
    low, high = summary["correct_ci"]
    assert low < 0.85 < high


def test_score_summary_empty():
    assert score_summary([])["n"] == 0