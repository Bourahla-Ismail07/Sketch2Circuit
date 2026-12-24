import json
import re

from pydantic import BaseModel, ValidationError

from config import (LLM_MODEL, LLM_TEMPERATURE, LLM_SEED, LLM_MAX_RETRIES, LLM_TIMEOUT,
                    VALUE_TOL, LED_MODEL, DIODE_MODEL)
from s2c.optimize import penalty

PREFIX = {"battery": "V", "resistor": "R", "capacitor": "C", "inductor": "L", "diode": "D", "led": "D"}
DEFAULT_VALUE = {"battery": 9.0, "resistor": 1000.0, "capacitor": 1e-6, "inductor": 1e-3}
MODEL_NAME = {"diode": "DMOD", "led": "LED"}
MODEL_LINE = {"DMOD": DIODE_MODEL, "LED": LED_MODEL}
SCALE = {"t": 1e12, "g": 1e9, "meg": 1e6, "k": 1e3, "m": 1e-3, "u": 1e-6, "µ": 1e-6, "n": 1e-9, "p": 1e-12, "f": 1e-15}
VALUE_PATTERN = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)\s*(meg|[tgkmunpfµ])?\s*(?:v|a|f|h|ohms?|Ω|hz)?$")
WARNING_TEXT = {
    "no_ground": "No ground symbol: node 0 is missing.",
    "no_source": "No voltage source in the circuit.",
    "shorted_source": "A battery is shorted: both of its terminals are on the same node.",
    "floating_net": "A node is connected to only one terminal.",
    "bad_terminal_count": "A component does not have the expected number of terminals.",
    "diode_no_resistor": "A diode or LED has no resistor next to it: it needs a series resistor."
}
SYSTEM_PROMPT = (
    "You write SPICE netlists for ngspice. You receive a list of components with their nodes and values. "
    "Write exactly one line per component, with the same name, the same nodes and the same value. "
    "Do not add, drop, merge or rename components. Node 0 is ground. "
    "Batteries are written 'V1 n1 n2 DC value'. Diodes and LEDs are written 'D1 anode cathode MODEL'. "
    "Add the required .model lines, then '.op' and '.end'. "
    "Answer only with JSON that has the keys netlist, explanation and warnings. "
    "The explanation is two or three plain sentences about THIS circuit and it must mention every component by its name. "
    "The warnings are a list of short sentences.\n\n"
    "Example input: [{\"name\": \"V1\", \"type\": \"battery\", \"nodes\": [1, 0], \"value\": 5}, "
    "{\"name\": \"R1\", \"type\": \"resistor\", \"nodes\": [1, 2], \"value\": 220}, "
    "{\"name\": \"D1\", \"type\": \"led\", \"nodes\": [2, 0], \"value\": \"LED\"}]\n"
    "Example answer: {\"netlist\": \"* led\\nV1 1 0 DC 5\\nR1 1 2 220\\nD1 2 0 LED\\n"
    ".model LED D(IS=1e-18 N=1.8 RS=5)\\n.op\\n.end\", "
    "\"explanation\": \"V1 pushes current through R1, which limits it, into the LED D1 and back to ground.\", "
    "\"warnings\": []}"
)


class LLMAnswer(BaseModel):
    netlist: str
    explanation: str
    warnings: list[str]


class LLMUnavailable(Exception):
    pass


def parse_value(text):
    match = VALUE_PATTERN.match(str(text).strip().lower())

    if not match:
        raise ValueError(f"Cannot read the value: {text!r}")

    number, suffix = match.groups()

    return float(number) * (SCALE[suffix] if suffix else 1.0)


def format_number(value):
    return format(value, ".12g")


def normalize_circuit(circuit, values, flipped=None):
    values = values or {}
    flipped = flipped or set()
    counters = {}
    components = []
    notes = []

    for component in sorted(circuit["components"], key=lambda item: item["symbol_id"]):
        kind = component["type"]
        if kind == "ground":
            continue

        symbol_id = component["symbol_id"]
        counters[PREFIX[kind]] = counters.get(PREFIX[kind], 0) + 1
        name = f"{PREFIX[kind]}{counters[PREFIX[kind]]}"
        nodes = list(component["terminals"])

        if len(nodes) != 2:
            notes.append(f"{name}: expected 2 terminals but found {len(nodes)}, line skipped.")
            continue

        if symbol_id in flipped and kind in ("battery", "diode", "led"):
            nodes.reverse()

        value = None
        if kind in DEFAULT_VALUE:
            text = values.get(symbol_id)
            if text is None or str(text).strip() == "":
                value = DEFAULT_VALUE[kind]
                notes.append(f"{name}: value missing, assumed {format_number(value)}.")
            else:
                value = parse_value(text)

        components.append({
            "name": name,
            "symbol_id": symbol_id,
            "type": kind,
            "nodes": nodes,
            "value": value
        })

    return components, notes


def component_line(component):
    name = component["name"]
    first, second = component["nodes"]

    if component["type"] in MODEL_NAME:
        return f"{name} {first} {second} {MODEL_NAME[component['type']]}"

    prefix = "DC " if component["type"] == "battery" else ""

    return f"{name} {first} {second} {prefix}{format_number(component['value'])}"


def used_models(components):
    return sorted({MODEL_NAME[c["type"]] for c in components if c["type"] in MODEL_NAME})


def rule_based_netlist(components):
    lines = ["* Sketch2Circuit"]
    lines.extend(component_line(component) for component in components)
    lines.extend(MODEL_LINE[model] for model in used_models(components))
    lines.extend([".op", ".end"])

    return "\n".join(lines)


def rule_based_explanation(components):
    parts = []

    for component in components:
        first, second = component["nodes"]
        if component["value"] is None:
            parts.append(f"{component['name']} ({component['type']}) between nodes {first} and {second}")
        else:
            parts.append(
                f"{component['name']} ({component['type']}, {format_number(component['value'])}) "
                f"between nodes {first} and {second}"
            )

    return "The circuit contains " + "; ".join(parts) + ". Node 0 is ground."


def rule_based_warnings(circuit):
    _, violations = penalty(circuit)
    warnings = []

    for violation in violations:
        text = WARNING_TEXT[violation]
        if text not in warnings:
            warnings.append(text)

    return warnings


def check_explanation(explanation, components):
    names = {component["name"] for component in components}
    errors = []

    missing = [
        name
        for name in sorted(names)
        if not re.search(rf"\b{name}\b", explanation, re.IGNORECASE)
    ]
    if missing:
        errors.append(f"the explanation must mention {', '.join(missing)} by name")

    mentioned = {token.upper() for token in re.findall(r"\b[VRCLD]\d+\b", explanation, re.IGNORECASE)}
    invented = sorted(mentioned - names)
    if invented:
        errors.append(f"the explanation mentions {', '.join(invented)}, which is not in the circuit")

    return errors


def merge_warnings(*groups):
    merged = []

    for group in groups:
        for item in group:
            if item not in merged:
                merged.append(item)

    return merged


def build_prompt(components, error=None):
    listing = [
        {
            "name": c["name"],
            "type": c["type"],
            "nodes": c["nodes"],
            "value": MODEL_NAME[c["type"]] if c["type"] in MODEL_NAME else c["value"]
        }
        for c in components
    ]
    content = "Components:\n" + json.dumps(listing)

    models = [MODEL_LINE[model] for model in used_models(components)]
    if models:
        content += "\nRequired model lines:\n" + "\n".join(models)

    if error:
        content += f"\nYour previous netlist was rejected: {error}. Fix it and answer again."

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content}
    ]


def call_llm(messages):
    try:
        import ollama
        client = ollama.Client(timeout=LLM_TIMEOUT)
        response = client.chat(
            model=LLM_MODEL,
            messages=messages,
            format=LLMAnswer.model_json_schema(),
            options={"temperature": LLM_TEMPERATURE, "seed": LLM_SEED}
        )
    except Exception as exc:
        raise LLMUnavailable(str(exc)) from exc

    return response["message"]["content"]


def clean_netlist(text):
    lines = [line.rstrip() for line in text.strip().splitlines() if not line.strip().startswith("```")]

    return "\n".join(lines).strip()


def parse_netlist(text):
    entries = {}
    problems = []

    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("*") or line.startswith("."):
            continue

        tokens = line.split()
        name = tokens[0].upper()

        if len(tokens) < 4:
            problems.append(f"{name}: line has too few fields")
            continue

        if name in entries:
            problems.append(f"{name} is written twice")
            continue

        if name.startswith("D"):
            value = tokens[3].upper()
        else:
            try:
                value = parse_value(tokens[-1])
            except ValueError:
                problems.append(f"{name}: cannot read the value {tokens[-1]!r}")
                value = None

        entries[name] = {"nodes": tokens[1:3], "value": value}

    return entries, problems


def check_netlist(netlist, components):
    entries, errors = parse_netlist(netlist)
    expected = {component["name"]: component for component in components}

    for name in sorted(set(expected) - set(entries)):
        errors.append(f"{name} is missing")

    for name in sorted(set(entries) - set(expected)):
        errors.append(f"{name} is not in the circuit, remove it")

    for name in sorted(set(expected) & set(entries)):
        component = expected[name]
        want = [str(node) for node in component["nodes"]]
        got = entries[name]["nodes"]
        same = sorted(want) == sorted(got) if component["type"] in ("resistor", "capacitor", "inductor") else want == got

        if not same:
            errors.append(f"{name} should connect nodes {' '.join(want)} but you wrote {' '.join(got)}")

        if component["type"] in MODEL_NAME:
            if entries[name]["value"] != MODEL_NAME[component["type"]]:
                errors.append(f"{name} should use the model {MODEL_NAME[component['type']]}")
        elif entries[name]["value"] is not None:
            want_value, got_value = component["value"], entries[name]["value"]
            if abs(got_value - want_value) > VALUE_TOL * max(abs(want_value), 1e-30):
                errors.append(
                    f"{name} should have the value {format_number(want_value)} "
                    f"but you wrote {format_number(got_value)}"
                )

    lowered = [line.strip().lower() for line in netlist.splitlines()]

    for model in used_models(components):
        if not any(line.startswith(f".model {model.lower()}") for line in lowered):
            errors.append(f"the line '{MODEL_LINE[model]}' is missing")

    for line in lowered:
        if line.startswith(".model"):
            tokens = line.split()
            if len(tokens) > 1 and tokens[1].upper() not in used_models(components):
                errors.append(f"remove the unused line '{line}'")

    if ".end" not in lowered:
        errors.append("the netlist must finish with .end")

    if components and not any("0" in entry["nodes"] for entry in entries.values()):
        errors.append("the netlist must use node 0 as ground")

    return errors


def generate(circuit, values, flipped=None, llm_call=call_llm, simulate=None):
    components, notes = normalize_circuit(circuit, values, flipped)
    base_warnings = merge_warnings(notes, rule_based_warnings(circuit))
    error = None
    reason = None
    attempts = 0

    for attempt in range(1, LLM_MAX_RETRIES + 2):
        attempts = attempt

        try:
            raw = llm_call(build_prompt(components, error))
        except LLMUnavailable as exc:
            reason = f"The language model is unavailable ({exc}); the rule-based writer was used."
            break

        try:
            answer = LLMAnswer.model_validate_json(raw)
        except ValidationError:
            error = "the answer was not valid JSON with the keys netlist, explanation and warnings"
            continue

        netlist = clean_netlist(answer.netlist)
        errors = check_netlist(netlist, components) + check_explanation(answer.explanation, components)

        if not errors and simulate is not None:
            errors = list(simulate(netlist))

        if not errors:
            return {
                "netlist": netlist,
                "explanation": answer.explanation,
                "warnings": merge_warnings(base_warnings, answer.warnings),
                "source": "llm",
                "attempts": attempt
            }

        error = "; ".join(errors)

    if reason is None:
        reason = f"The language model netlist was rejected after {attempts} attempts ({error}); the rule-based writer was used."

    return {
        "netlist": rule_based_netlist(components),
        "explanation": rule_based_explanation(components),
        "warnings": merge_warnings(base_warnings, [reason]),
        "source": "rule_based",
        "attempts": attempts
    }