<p align="center">
  <img src="assets/S2C_logo.png" alt="Sketch2Circuit" width="720">
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ResNet18-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-preprocessing-5C3EE8?logo=opencv&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white">
  <img alt="ngspice" src="https://img.shields.io/badge/ngspice-cross--check-2f6bff">
</p>

**Sketch2Circuit** turns a photo of a hand-drawn circuit into a circuit that runs. It reads the symbols, repairs the wires, picks the most likely *valid* circuit, writes the SPICE netlist and an explanation with a local LLM, simulates it, and shows the result as an animated circuit with node voltages and a table.

## Why

Students and engineers sketch on paper, then lose time redrawing in simulation software. Mistakes such as a missing ground only show up after the redraw, and a beginner often cannot tell why a circuit does not work.

Sketch2Circuit digitizes the sketch, chooses the most plausible valid reading when the classifier is unsure, explains the circuit in plain words, and checks it with a simulator.

## How it works

```
photo -> preprocess -> CNN top-3 -> graph + wire repair -> best valid circuit -> LLM netlist -> simulation -> viewer
          (m1)          (m2)             (m3)                 (m4)                (m5)           (m6)        (app)
```

| Step | Module | What it does |
|---|---|---|
| m1 | `s2c/preprocess.py` | Deskew, background normalization, binarization, symbol detection, 224x224 crops, wire mask |
| m2 | `s2c/cnn.py` | ResNet18 (transfer learning) on 7 symbol classes, returns the top-3 guesses per symbol |
| m3 | `s2c/graph.py` | Skeletonizes wires, repairs small gaps with a minimum-cost matching, builds the circuit graph |
| m4 | `s2c/optimize.py` | Scores whole circuits instead of single symbols: log-probabilities minus a rule-violation penalty, beam search over the top-3 lists |
| m5 | `s2c/llm.py` | A local LLM (Ollama) writes the netlist, explanation and warnings. The output is validated, retried, and replaced by a rule-based writer if it fails |
| m6 | `s2c/sim.py` | Own DC solver (modified nodal analysis, Newton for diodes) cross-checked against ngspice |
| app | `app.py`, `s2c/report.py`, `web/circuit_view.html` | Upload a sketch, pick a reading, edit values, see the animated circuit, the explanation and the voltage table |

**Why top-3 and a search?** Taking each symbol's best guess can give an impossible circuit. Example: the CNN reads a symbol as capacitor (0.45) or battery (0.40), and the loop has no other source. The "no source" penalty pushes the choice to battery, which is correct.

## Results so far

Measured on drafters held out of training (test = drafters 3 and 6 of the CGHD dataset), ResNet18 with fine-tuned last block:

| Metric | Value |
|---|---|
| Test macro-F1 | 0.70 |
| Ground recall (after synthetic squiggle grounds) | 0.92 (was 0.17) |
| Top-3 accuracy, every class | 0.89 or higher |
| Best circuit on the demo sketch | correct, no rule violations |

Weak spots: LED is often read as diode (top-1 0.42), capacitor 0.57, inductor 0.54. The top-3 list and the circuit search recover most of these; LED vs diode is settled at the netlist stage.

## Install (Windows PowerShell)

```powershell
git clone https://github.com/Bourahla-Ismail07/Sketch2Circuit
cd Sketch2Circuit
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Local LLM** (any small model that follows JSON; `qwen3:4b` is what the project was tested with):

```powershell
ollama pull qwen3:4b
```

**ngspice** (optional, for the independent cross-check): extract the Windows 64-bit build to `C:\Spice64`, or set `NGSPICE_PATH` in `config.py`. Without it the app uses its own solver.

**Model weights**: train with `notebooks/train_cnn.ipynb` (Kaggle GPU) and put the result at `models/resnet18_ft.pt`.

## Run

```powershell
streamlit run app.py
```

Upload a photo of a hand-drawn circuit, check the proposed reading, edit the component values if needed, and press **Run simulation**.

## Data

- **CGHD**: public hand-drawn circuit diagrams with bounding boxes (CC BY 3.0). The split is by drafter, so the test set contains handwriting the model has never seen: train 2, 4, 5, 7 / validation 1, 8 / test 3, 6.
- **Synthetic symbols** (`notebooks/make_synthetic.py`) for the weakest classes: battery, capacitor, ground (including squiggle grounds), resistor.
- **20 own test sketches** with hand-written ground-truth netlists, scored by comparing sorted node voltages within 1 %, so the result does not depend on node numbering.

```powershell
python notebooks/make_dataset.py
python notebooks/make_synthetic.py
python notebooks/eval_model.py
```

## Tests

```powershell
python -m pytest tests -q
```

The tests that need ngspice are skipped when it is not installed.

## Project layout

```
app.py                  Streamlit app
config.py               all thresholds and paths
s2c/                    preprocess, cnn, graph, optimize, llm, sim, report
web/circuit_view.html   animated circuit, explanation and voltage table
notebooks/              dataset building, training, evaluation, demos
tests/                  pytest suites for every module
docs/modules.md         module status and data flow
assets/                 logo
```

## Limits

- Simple circuits only: crossing wires without a junction dot are not handled.
- Seven symbol classes: battery, resistor, capacitor, inductor, diode, LED, ground.
- DC operating point only (no transient or AC).
- The local LLM can still be wrong; the netlist is checked against the circuit graph and the rule-based writer takes over after repeated failures.

## Next

- Component-value search in the E24 series for a target such as `Vout = 5 V`.
- Evaluation on the 20 own sketches (simulates / correct, with a bootstrap confidence interval).

## Credits

Dataset: CGHD, hand-drawn circuit diagrams, CC BY 3.0. Tools: OpenCV, PyTorch, NetworkX, SciPy, Ollama, ngspice, Streamlit.