import json

import numpy as np
import pytest

from s2c.graph import build_topology, apply_labels
from s2c.llm import (
    LLMUnavailable,
    parse_value,
    normalize_circuit,
    rule_based_netlist,
    rule_based_warnings,
    parse_netlist,
    check_netlist,
    build_prompt,
    generate,
)

CORRECT = {0: "battery", 1: "resistor", 2: "resistor", 3: "ground"}
VALUES = {0: "9", 1: "1k", 2: "2k"}
LOOP_SYMBOLS = [(40, 100, 40, 80), (200, 20, 100, 40), (420, 100, 40, 100), (200, 240, 60, 50)]


def loop_circuit(labels):
    mask = np.zeros((300, 500), dtype=np.uint8)
    mask[38:43, 58:443] = 255
    mask[258:263, 58:443] = 255
    mask[38:263, 58:63] = 255
    mask[38:263, 438:443] = 255

    for x, y, w, h in LOOP_SYMBOLS:
        mask[y:y + h, x:x + w] = 0

    topology, _ = build_topology(mask, LOOP_SYMBOLS)

    return apply_labels(topology, labels)


def demo_components():
    return normalize_circuit(loop_circuit(CORRECT), VALUES)[0]


def answer(netlist, explanation="V1 drives R1 and R2 in series.", warnings=()):
    return json.dumps({"netlist": netlist, "explanation": explanation, "warnings": list(warnings)})


def scripted(*responses):
    calls = []
    queue = list(responses)

    def fake(messages):
        calls.append(messages)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    fake.calls = calls

    return fake


@pytest.mark.parametrize("text, expected", [
    ("1k", 1000.0), ("4.7K", 4700.0), ("100n", 1e-7), ("2.2meg", 2.2e6),
    ("10m", 0.01), ("9V", 9.0), ("1M", 0.001), ("5uF", 5e-6), ("1e3", 1000.0), ("2.2kohm", 2200.0),
])
def test_parse_value(text, expected):
    assert parse_value(text) == pytest.approx(expected)


@pytest.mark.parametrize("text", ["abc", "", "1x", "k"])
def test_parse_value_rejects_garbage(text):
    with pytest.raises(ValueError):
        parse_value(text)


def test_normalize_circuit_demo():
    components, notes = normalize_circuit(loop_circuit(CORRECT), VALUES)
    assert [c["name"] for c in components] == ["V1", "R1", "R2"]
    assert [c["value"] for c in components] == [9.0, 1000.0, 2000.0]
    assert all(len(c["nodes"]) == 2 for c in components)
    assert notes == []


def test_missing_value_uses_default_and_warns():
    components, notes = normalize_circuit(loop_circuit(CORRECT), {0: "9", 1: "1k"})
    assert components[2]["value"] == 1000.0
    assert any("R2" in note for note in notes)


def test_flipped_battery_reverses_nodes():
    circuit = loop_circuit(CORRECT)
    normal = normalize_circuit(circuit, VALUES)[0][0]["nodes"]
    flipped = normalize_circuit(circuit, VALUES, flipped={0})[0][0]["nodes"]
    assert flipped == normal[::-1]


def test_rule_based_netlist_demo():
    netlist = rule_based_netlist(demo_components())
    lines = netlist.splitlines()
    assert lines[1].startswith("V1 ")
    assert "DC 9" in lines[1]
    assert lines[-2:] == [".op", ".end"]
    assert sum(1 for line in lines if line[0] in "VRCLD") == 3
    assert netlist == rule_based_netlist(demo_components())


def test_rule_based_netlist_led_has_model():
    circuit = loop_circuit({0: "battery", 1: "resistor", 2: "led", 3: "ground"})
    components, _ = normalize_circuit(circuit, {0: "9", 1: "330"})
    netlist = rule_based_netlist(components)
    assert ".model LED" in netlist
    assert "D1 " in netlist


def test_rule_based_netlist_always_passes_checker():
    components = demo_components()
    assert check_netlist(rule_based_netlist(components), components) == []

    circuit = loop_circuit({0: "battery", 1: "resistor", 2: "led", 3: "ground"})
    components, _ = normalize_circuit(circuit, {0: "9", 1: "330"})
    assert check_netlist(rule_based_netlist(components), components) == []


def test_checker_reports_missing_component():
    components = demo_components()
    text = "\n".join(line for line in rule_based_netlist(components).splitlines() if not line.startswith("R2"))
    assert "R2 is missing" in check_netlist(text, components)


def test_checker_reports_wrong_nodes():
    components = demo_components()
    first, second = components[1]["nodes"]
    text = rule_based_netlist(components).replace(f"R1 {first} {second}", f"R1 {first} 9")
    errors = check_netlist(text, components)
    assert any(error.startswith("R1 should connect nodes") for error in errors)


def test_checker_reports_wrong_value():
    components = demo_components()
    text = rule_based_netlist(components).replace("R1 1 2 1000", "R1 1 2 1100")
    errors = check_netlist(text, components)
    assert any(error.startswith("R1 should have the value") for error in errors)


def test_checker_accepts_resistor_nodes_in_either_order():
    components = demo_components()
    first, second = components[1]["nodes"]
    text = rule_based_netlist(components).replace(f"R1 {first} {second}", f"R1 {second} {first}")
    assert check_netlist(text, components) == []


def test_checker_needs_end_and_ground():
    components = demo_components()
    text = rule_based_netlist(components).replace(".end", "")
    assert "the netlist must finish with .end" in check_netlist(text, components)


def test_checker_reports_extra_and_duplicate_lines():
    components = demo_components()
    text = rule_based_netlist(components).replace(".op", "R9 1 2 100\nR1 1 2 1000\n.op")
    errors = check_netlist(text, components)
    assert "R9 is not in the circuit, remove it" in errors
    assert "R1 is written twice" in errors


def test_parse_netlist_ignores_comments_and_directives():
    entries, problems = parse_netlist("* title\nV1 1 0 DC 9\nR1 1 0 1k\n.op\n.end")
    assert set(entries) == {"V1", "R1"}
    assert entries["R1"]["value"] == 1000.0
    assert problems == []


def test_generate_accepts_correct_llm_answer():
    components = demo_components()
    fake = scripted(answer(rule_based_netlist(components)))
    result = generate(loop_circuit(CORRECT), VALUES, llm_call=fake)
    assert result["source"] == "llm"
    assert result["attempts"] == 1
    assert result["explanation"] == "V1 drives R1 and R2 in series."


def test_generate_strips_code_fences():
    components = demo_components()
    fenced = "```spice\n" + rule_based_netlist(components) + "\n```"
    result = generate(loop_circuit(CORRECT), VALUES, llm_call=scripted(answer(fenced)))
    assert result["source"] == "llm"
    assert "```" not in result["netlist"]


def test_generate_retries_with_error_text():
    components = demo_components()
    good = rule_based_netlist(components)
    bad = "\n".join(line for line in good.splitlines() if not line.startswith("R2"))
    fake = scripted(answer(bad), answer(good))
    result = generate(loop_circuit(CORRECT), VALUES, llm_call=fake)
    assert result["source"] == "llm"
    assert result["attempts"] == 2
    assert "R2 is missing" in fake.calls[1][-1]["content"]


def test_generate_falls_back_when_llm_keeps_failing():
    components = demo_components()
    bad = "\n".join(line for line in rule_based_netlist(components).splitlines() if not line.startswith("R2"))
    result = generate(loop_circuit(CORRECT), VALUES, llm_call=scripted(answer(bad), answer(bad), answer(bad)))
    assert result["source"] == "rule_based"
    assert result["attempts"] == 3
    assert result["netlist"] == rule_based_netlist(components)
    assert any("rejected" in warning for warning in result["warnings"])


def test_generate_rejects_copied_explanation():
    components = demo_components()
    good = rule_based_netlist(components)
    copied = answer(good, explanation="V1 pushes current through R1 into the LED D1.")
    fake = scripted(copied, answer(good))
    result = generate(loop_circuit(CORRECT), VALUES, llm_call=fake)
    assert result["attempts"] == 2
    assert "R2" in fake.calls[1][-1]["content"]


def test_generate_rejects_invented_component_in_explanation():
    components = demo_components()
    good = rule_based_netlist(components)
    invented = answer(good, explanation="V1 powers R1 and R2 and the LED D1.")
    fake = scripted(invented, answer(good))
    result = generate(loop_circuit(CORRECT), VALUES, llm_call=fake)
    assert result["attempts"] == 2
    assert "D1" in fake.calls[1][-1]["content"]


def test_checker_rejects_unused_model_line():
    components = demo_components()
    text = rule_based_netlist(components).replace(".op", ".model LED D(IS=1e-18)\n.op")
    errors = check_netlist(text, components)
    assert any(error.startswith("remove the unused line") for error in errors)


def test_generate_survives_text_that_is_not_json():
    components = demo_components()
    fake = scripted("this is not json", answer(rule_based_netlist(components)))
    result = generate(loop_circuit(CORRECT), VALUES, llm_call=fake)
    assert result["source"] == "llm"
    assert result["attempts"] == 2


def test_generate_falls_back_when_ollama_is_down():
    fake = scripted(LLMUnavailable("connection refused"))
    result = generate(loop_circuit(CORRECT), VALUES, llm_call=fake)
    assert result["source"] == "rule_based"
    assert result["attempts"] == 1
    assert any("unavailable" in warning for warning in result["warnings"])


def test_generate_uses_simulator_feedback():
    components = demo_components()
    good = rule_based_netlist(components)
    fake = scripted(answer(good), answer(good))
    outcomes = [["ngspice: singular matrix"], []]
    result = generate(loop_circuit(CORRECT), VALUES, llm_call=fake, simulate=lambda text: outcomes.pop(0))
    assert result["source"] == "llm"
    assert result["attempts"] == 2
    assert "singular matrix" in fake.calls[1][-1]["content"]


def test_generate_merges_warnings_without_duplicates():
    partial = {0: "9", 1: "1k"}
    components = normalize_circuit(loop_circuit(CORRECT), partial)[0]
    fake = scripted(answer(rule_based_netlist(components), warnings=["Check the battery polarity."]))
    result = generate(loop_circuit(CORRECT), partial, llm_call=fake)
    assert "Check the battery polarity." in result["warnings"]
    assert any("R2" in warning for warning in result["warnings"])
    assert len(result["warnings"]) == len(set(result["warnings"]))


def test_rule_based_warnings_missing_ground_and_led():
    no_ground = loop_circuit({0: "battery", 1: "resistor", 2: "resistor", 3: "capacitor"})
    assert any("ground" in warning.lower() for warning in rule_based_warnings(no_ground))

    led_only = loop_circuit({0: "battery", 1: "led", 2: "led", 3: "ground"})
    assert any("resistor" in warning.lower() for warning in rule_based_warnings(led_only))


def test_prompt_lists_every_component():
    components = demo_components()
    content = build_prompt(components)[-1]["content"]
    for component in components:
        assert component["name"] in content


def ollama_ready():
    try:
        import ollama
        ollama.list()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not ollama_ready(), reason="Ollama is not running")
def test_real_ollama_on_demo_circuit():
    result = generate(loop_circuit(CORRECT), VALUES)
    components = demo_components()
    assert check_netlist(result["netlist"], components) == []
    assert result["attempts"] <= 3