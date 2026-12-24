import json
from pathlib import Path

from s2c.llm import generate, normalize_circuit, call_llm
from s2c.sim import solve_dc, run_ngspice, ngspice_executable, voltages_match, ngspice_errors

PLACEHOLDER = "/*__DATA__*/null"
DOCUMENT_HEAD = '<!doctype html>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1">\n'
TEMPLATE = Path(__file__).resolve().parent.parent / "web" / "circuit_view.html"


def solution_payload(result):
    return {
        "V": {str(node): volts for node, volts in result["voltages"].items()},
        "I": result["currents"],
        "P": result["power"],
        "dv": result["dv"]
    }


def ngspice_payload(python_result, netlist):
    if ngspice_executable() is None:
        return {"available": False, "ok": False, "match": None, "errors": []}

    spice = run_ngspice(netlist)
    match = None

    if spice["ok"] and python_result["ok"]:
        match = voltages_match(python_result["voltages"], spice["voltages"])

    return {"available": True, "ok": spice["ok"], "match": match, "errors": spice["errors"]}


def build_report(circuit, values, flipped=None, use_llm=True, llm_call=None, use_ngspice=True):
    components, _ = normalize_circuit(circuit, values, flipped)
    simulate = ngspice_errors if use_ngspice else None

    if use_llm:
        written = generate(circuit, values, flipped, llm_call=llm_call or call_llm, simulate=simulate)
    else:
        written = generate(circuit, values, flipped, llm_call=unavailable, simulate=simulate)

    python_result = solve_dc(components)
    errors = list(python_result["errors"])
    warnings = [w for w in written["warnings"] if "turned off in the interface" not in w]
    warnings += [w for w in python_result["warnings"] if w not in warnings]

    return {
        "ok": python_result["ok"],
        "errors": errors,
        "warnings": warnings,
        "components": components,
        "solution": solution_payload(python_result) if python_result["ok"] else None,
        "explanation": written["explanation"],
        "netlist": written["netlist"],
        "source": written["source"],
        "attempts": written["attempts"],
        "ngspice": ngspice_payload(python_result, written["netlist"]) if use_ngspice else {"available": False, "ok": False, "match": None, "errors": []}
    }


def unavailable(messages):
    from s2c.llm import LLMUnavailable

    raise LLMUnavailable("turned off in the interface")


def render_html(data, template_path=TEMPLATE):
    template = Path(template_path).read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, default=float).replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")

    return DOCUMENT_HEAD + template.replace(PLACEHOLDER, payload, 1)