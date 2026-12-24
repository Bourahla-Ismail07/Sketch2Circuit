import json
import tempfile
from pathlib import Path

import cv2
import streamlit as st
import streamlit.components.v1 as components

import config
from s2c.llm import normalize_circuit
from s2c.report import build_report, render_html

KIND = getattr(config, "BEST_MODEL", "resnet18_ft")
DEMO_IMAGE = Path("data/test_01.png")
DEFAULT_TEXT = {"battery": "9", "resistor": "1k", "capacitor": "1u", "inductor": "1m"}
DEFAULT_TEXT_KINDS = tuple(DEFAULT_TEXT)
FLIPPABLE = ("battery", "diode", "led")
VIEW_BASE_HEIGHT = 1120
VIEW_ROW_HEIGHT = 38

st.set_page_config(page_title="Sketch2Circuit", layout="wide")


@st.cache_resource(show_spinner="Loading the classifier...")
def load_model(kind):
    import torch
    from s2c.cnn import build_model, DEVICE

    path = Path(config.MODELS_DIR) / f"{kind}.pt"

    if not path.exists():
        return None

    checkpoint = torch.load(path, map_location=DEVICE)
    model, _ = build_model(kind)
    model.load_state_dict(checkpoint["state"] if "state" in checkpoint else checkpoint)

    return model.to(DEVICE).eval()


@st.cache_data(show_spinner="Reading the sketch...")
def run_pipeline(image_bytes, suffix, kind):
    from s2c.cnn import predict_top3
    from s2c.graph import build_topology
    from s2c.optimize import best_circuits
    from s2c.preprocess import preprocess

    model = load_model(kind)

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"sketch{suffix}"
        path.write_bytes(image_bytes)
        result = preprocess(str(path))

    if not result.symbols:
        return {"error": "No symbols were found in the image."}

    top3 = predict_top3(model, [symbol.crop for symbol in result.symbols])
    candidates = {symbol.id: guesses for symbol, guesses in zip(result.symbols, top3)}
    topology, stats = build_topology(result.wire_mask, result.symbols)
    hypotheses = best_circuits(candidates, topology)

    return {
        "gray": result.gray,
        "boxes": {symbol.id: symbol.bbox for symbol in result.symbols},
        "candidates": candidates,
        "hypotheses": hypotheses,
        "stats": stats
    }


def show_html(html, height):
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:
        components.html(html, height=height, scrolling=True)


def overlay_image(gray, boxes, labels):
    canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    for symbol_id, (x, y, w, h) in boxes.items():
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (220, 40, 60), 2)
        cv2.putText(canvas, f"{symbol_id}: {labels.get(symbol_id, '?')}", (x, max(14, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 40, 60), 2)

    return canvas


def hypothesis_title(index, hypothesis):
    kinds = [c["type"] for c in sorted(hypothesis["circuit"]["components"], key=lambda c: c["symbol_id"])]
    problems = ", ".join(hypothesis["violations"]) if hypothesis["violations"] else "no problems"

    return f"{index + 1}. {' - '.join(kinds)}   (score {hypothesis['score']:.2f}, {problems})"


def value_inputs(circuit, index):
    components, _ = normalize_circuit(circuit, {})
    values = {}
    flipped = set()

    with st.form(f"values_{index}"):
        columns = st.columns(min(4, max(1, len(components))))

        for position, component in enumerate(components):
            column = columns[position % len(columns)]
            symbol_id = component["symbol_id"]
            kind = component["type"]

            if kind in DEFAULT_TEXT_KINDS:
                values[symbol_id] = column.text_input(f"{component['name']} ({kind})", DEFAULT_TEXT[kind],
                                                       key=f"v_{index}_{symbol_id}")

            if kind in FLIPPABLE:
                if column.checkbox(f"Flip {component['name']}", key=f"f_{index}_{symbol_id}"):
                    flipped.add(symbol_id)

        st.form_submit_button("Run simulation", type="primary")

    return values, flipped



@st.cache_data(show_spinner="Writing the netlist and simulating...")
def cached_report(circuit_json, values_json, flipped, use_llm):
    circuit = json.loads(circuit_json)
    values = {int(key): value for key, value in json.loads(values_json).items()}

    return build_report(circuit, values, set(flipped), use_llm=use_llm)


def show_report(circuit, values, flipped, use_llm):
    try:
        data = cached_report(json.dumps(circuit, default=int), json.dumps(values), tuple(sorted(flipped)), use_llm)
    except ValueError as exc:
        st.error(f"A value could not be read: {exc}")
        return

    height = VIEW_BASE_HEIGHT + VIEW_ROW_HEIGHT * len(data["components"])
    show_html(render_html(data), height)

    with st.expander("SPICE netlist"):
        st.code(data["netlist"], language="text")
        st.download_button("Download netlist", data["netlist"], file_name="circuit.cir")


def main():
    st.title("Sketch2Circuit")

    with st.sidebar:
        use_llm = st.toggle("Write the explanation with the local LLM", value=True)
        st.caption(f"Classifier: {KIND} | LLM: {config.LLM_MODEL}")

    upload = st.file_uploader("Circuit sketch", type=["png", "jpg", "jpeg"])
    use_demo = False

    if upload is None and DEMO_IMAGE.exists():
        use_demo = st.checkbox(f"Use the demo sketch ({DEMO_IMAGE.name})")

    if upload is not None:
        image_bytes, suffix = upload.getvalue(), Path(upload.name).suffix or ".png"
    elif use_demo:
        image_bytes, suffix = DEMO_IMAGE.read_bytes(), DEMO_IMAGE.suffix
    else:
        st.info("Upload a photo of a hand-drawn circuit to start.")
        return

    if load_model(KIND) is None:
        st.error(f"Model file not found: {Path(config.MODELS_DIR) / (KIND + '.pt')}")
        return

    result = run_pipeline(image_bytes, suffix, KIND)

    if "error" in result:
        st.error(result["error"])
        return

    hypotheses = result["hypotheses"]

    if not hypotheses:
        st.error("No circuit hypothesis could be built from this sketch.")
        return

    choice = st.radio("Reading of the sketch", range(len(hypotheses)), index=0,
                      format_func=lambda i: hypothesis_title(i, hypotheses[i]))
    chosen = hypotheses[choice]

    values, flipped = value_inputs(chosen["circuit"], choice)
    show_report(chosen["circuit"], values, flipped, use_llm)

    with st.expander("What the pipeline saw"):
        st.image(overlay_image(result["gray"], result["boxes"], chosen["labels"]))
        rows = [{"symbol": symbol_id, "top 1": f"{guesses[0][0]} {guesses[0][1]:.2f}",
                 "top 2": f"{guesses[1][0]} {guesses[1][1]:.2f}", "top 3": f"{guesses[2][0]} {guesses[2][1]:.2f}"}
                for symbol_id, guesses in sorted(result["candidates"].items())]
        st.dataframe(rows, hide_index=True)
        st.caption(f"Wire repair: {result['stats']}")


main()