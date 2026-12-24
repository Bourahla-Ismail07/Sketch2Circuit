import json
import re

import pytest

import s2c.report as report
import s2c.sim as sim

CIRCUIT = {"nodes": [0, 1, 2], "components": [
    {"symbol_id": 0, "type": "battery", "terminals": [2, 0], "value": None},
    {"symbol_id": 1, "type": "resistor", "terminals": [2, 1], "value": None},
    {"symbol_id": 2, "type": "resistor", "terminals": [1, 0], "value": None},
    {"symbol_id": 3, "type": "ground", "terminals": [0], "value": None}],
    "facts": {"shorted": [], "floating_nets": [], "bad_terminal_count": []}}
VALUES = {0: "9", 1: "1k", 2: "2k"}
NO_GROUND = {"nodes": [1, 2], "components": [
    {"symbol_id": 0, "type": "battery", "terminals": [1, 2], "value": None},
    {"symbol_id": 1, "type": "resistor", "terminals": [1, 2], "value": None}],
    "facts": {"shorted": [], "floating_nets": [], "bad_terminal_count": []}}


def good_llm(messages):
    return json.dumps({"netlist": "V1 2 0 DC 9\nR1 2 1 1000\nR2 1 0 2000\n.op\n.end",
                       "explanation": "V1 drives R1 and R2 in series, so R2 sets the middle node.", "warnings": []})


def test_report_with_llm(monkeypatch):
    monkeypatch.setattr(sim, "ngspice_executable", lambda: None)
    monkeypatch.setattr(report, "ngspice_executable", lambda: None)

    data = report.build_report(CIRCUIT, VALUES, llm_call=good_llm)

    assert data["ok"]
    assert data["source"] == "llm"
    assert data["solution"]["V"]["1"] == pytest.approx(6.0, abs=1e-6)
    assert data["ngspice"]["available"] is False
    assert [c["name"] for c in data["components"]] == ["V1", "R1", "R2"]


def test_report_without_llm_uses_rule_based(monkeypatch):
    monkeypatch.setattr(sim, "ngspice_executable", lambda: None)
    monkeypatch.setattr(report, "ngspice_executable", lambda: None)

    data = report.build_report(CIRCUIT, VALUES, use_llm=False)

    assert data["source"] == "rule_based"
    assert data["ok"]
    assert "V1" in data["explanation"]


def test_report_failure_keeps_components(monkeypatch):
    monkeypatch.setattr(sim, "ngspice_executable", lambda: None)
    monkeypatch.setattr(report, "ngspice_executable", lambda: None)

    data = report.build_report(NO_GROUND, {0: "9", 1: "1k"}, use_llm=False)

    assert not data["ok"]
    assert data["solution"] is None
    assert any("ground" in text for text in data["errors"])
    assert len(data["components"]) == 2


def test_render_html_injects_valid_json(monkeypatch):
    monkeypatch.setattr(report, "ngspice_executable", lambda: None)
    data = report.build_report(CIRCUIT, VALUES, use_llm=False)
    data["explanation"] = "tricky </script> text"

    html = report.render_html(data)
    match = re.search(r"const INJECTED = (.*?);\n", html, re.S)

    assert "</script> text" not in html
    assert json.loads(match.group(1).replace("<\\/", "</"))["ok"] is True
    assert report.PLACEHOLDER not in html