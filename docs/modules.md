
## Status of the pipeline modules

| Module | File | Branch | What it does | Tests |
|---|---|---|---|---|
| m1 | `s2c/preprocess.py` | feat/preprocess | Resize, deskew, binarize, find and crop symbols, wire mask. `absorb_small_boxes` removes boxes on wire corners. | `tests/test_preprocess.py` |
| m2 | `s2c/cnn.py` | feat/cnn | ResNet18 fine-tuned on 7 symbol classes, top-3 output. Synthetic squiggle grounds raised ground recall to 0.92. | `tests/test_cnn.py` |
| m3 | `s2c/graph.py` | feat/graph | Skeleton nets, wire-gap repair (max-weight matching), `build_topology` and `apply_labels`. | `tests/test_graph.py` |
| m4 | `s2c/optimize.py` | feat/optimize | Temperature softening (T = 1.65), constraint penalties, beam search with look-ahead, top-3 circuits. | `tests/test_optimize.py` |
| m5 | `s2c/llm.py` | feat/llm | Netlist and explanation from a local LLM (Ollama, qwen3:4b), validated, with retries and a rule-based fallback. | `tests/test_llm.py` |
| m6 | `s2c/sim.py` | feat/sim | Own MNA DC solver (diodes by Newton), ngspice batch runner, cross-check, bootstrap scoring. | `tests/test_sim.py` |
| UI | `app.py`, `s2c/report.py`, `web/circuit_view.html` | feat/app | Upload a sketch, pick a reading, edit values, see the animated circuit, explanation and voltage table. | `tests/test_report.py` |

### Data flow

sketch image -> `preprocess` (symbols, wire mask) -> `cnn.predict_top3` -> `graph.build_topology` -> `optimize.best_circuits` -> `llm.generate` (netlist and explanation) -> `sim.solve_dc` and `sim.run_ngspice` -> `report.build_report` -> `web/circuit_view.html`.

### Run

```powershell
python -m pytest tests -q
streamlit run app.py
```

ngspice is optional. Set `NGSPICE_PATH` in `config.py`; without it the built-in solver is used.
