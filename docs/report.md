# Sketch2Circuit: project report

*From a hand-drawn circuit photo to the best valid, simulated circuit.*
Computer vision, AI and optimization project, December 2026.

## Abstract

Sketch2Circuit turns a photo of a hand-drawn circuit into a circuit that runs. Image processing cleans the photo and cuts it into symbols and wires. A CNN recognizes each symbol and keeps its top three guesses. Small wire gaps are repaired and a graph of connections is built. An optimizer then chooses the best valid circuit among all combinations of guesses, instead of trusting each guess alone. A local language model writes the SPICE netlist, a plain-language explanation and warnings. The circuit is simulated by our own DC solver and cross-checked with ngspice, and the result is shown in an animated viewer.

## 1. Context and problem

Students and engineers sketch circuits on paper and then lose time redrawing them in simulation software. Mistakes such as a missing ground are found only after the redraw, and a beginner often cannot tell why a circuit does not work.

Consequences: time lost on redrawing, errors found late, and learners left without feedback.

## 2. Objectives

| Goal | Meaning |
|---|---|
| Digitize | The sketch becomes a netlist automatically |
| Choose | The program picks the most likely *valid* circuit when the CNN is unsure; the user only confirms |
| Explain | A local LLM describes the circuit and warns about common errors |
| Verify | A simulator checks the answer |

Scope: simple series, parallel and mixed circuits with a single source. Component values are typed by the user. No op-amps, transistors or crossing wires without a junction dot.

## 3. Data

- **CGHD**, a public dataset of hand-drawn circuit diagrams with bounding boxes (CC BY 3.0). Symbols are cut from the annotated boxes into seven classes: battery, resistor, capacitor, inductor, diode, LED, ground.
- **Split by drafter**, not by image, so the test set contains handwriting the model has never seen: train drafters 2, 4, 5, 7, validation 1 and 8, test 3 and 6.
- **Synthetic symbols** for the weakest classes: ground 250, capacitor 150, resistor 150, battery 120. They include squiggle-style grounds.
- **20 own test sketches** with hand-written ground-truth netlists, used for the final circuit-level evaluation.

## 4. Method

The pipeline has six modules, each a Python file with its own tests.

```
photo -> preprocess -> CNN top-3 -> graph + gap repair -> best circuit -> LLM netlist -> simulation -> viewer
          m1            m2              m3                  m4              m5             m6
```

### 4.1 Preprocessing (`s2c/preprocess.py`)

The photo is resized, deskewed and normalized against uneven lighting, then binarized (Otsu on the normalized image). Symbols are found by ink density, nearby fragments are merged, and each symbol is cropped to 224 x 224. Small boxes close to a large symbol are absorbed into it; the remaining small boxes are dropped. This removed the false boxes that appeared on wire corners. The wire mask is what is left after the symbols are removed.

### 4.2 Symbol classifier (`s2c/cnn.py`)

ResNet18 with transfer learning: only the last block and the final layer are trained, the last block with a learning rate ten times lower. Training uses a class-weighted cross-entropy and augmentation (rotation, stroke thickness, blur, noise). The model returns its **three** most probable classes per symbol, with probabilities.

### 4.3 Wire graph and gap repair (`s2c/graph.py`)

Wire pixels are skeletonized; touching pixels form a connected piece, and pieces become electrical nodes. A symbol is attached to a node where its terminal touches the wire. The wire touching a ground symbol is node 0.

Hand-drawn wires often have small breaks. Loose ends are joined in pairs of minimum total cost:

```
cost(a, b) = distance(a, b) + beta * angle(a, b),   pairs farther than d_max are rejected
```

The fiche proposed the Hungarian algorithm. Loose ends form a single set, not two sets to be assigned to each other, and our first Hungarian version with a mutual-pair filter found no pair at all. We therefore use NetworkX's maximum-weight matching, which handles a single set directly.

### 4.4 Best valid circuit (`s2c/optimize.py`)

Choosing the best label per symbol can give an impossible circuit. We score whole circuits:

```
score(y) = sum_i log p_i(y_i) - lambda * penalty(circuit(y))
```

The penalty counts rule violations: no ground, no source, shorted source, floating net, wrong terminal count, and a diode or LED without a series resistor. The CNN probabilities are first softened with a temperature fitted on validation logits (T = 1.65), because the network is over-confident. Beam search keeps the best partial answers at each step. A first version that pruned on log-probability alone agreed with an exhaustive search in only 12 of 20 test cases; adding a look-ahead term to the ranking raised this to 20 of 20.

Example: the CNN reads a symbol as capacitor (0.45) or battery (0.40) and the loop has no other source. The "no source" penalty settles the choice on battery.

### 4.5 Netlist and explanation (`s2c/llm.py`)

The circuit is first normalized: stable component names (V1, R1, ...), node numbers, user values. A local model (Ollama, `qwen3:4b`) receives only this data and must answer with JSON containing the netlist, an explanation and warnings. The answer is checked against the circuit: same components, same nodes, same values, every component named in the explanation, no invented names, no unused `.model` lines. A failed check is sent back to the model with the reason, up to two times; after that a deterministic rule-based writer produces the netlist, so the pipeline never stops on a bad answer.

One early model (`llama3.2:3b`) copied the example in the prompt instead of describing the circuit. The prompt example was changed, the explanation check was added, and the model was switched to `qwen3:4b`.

### 4.6 Simulation (`s2c/sim.py`)

Our solver uses modified nodal analysis: Kirchhoff's current law at each node with Ohm's law gives a linear system for node voltages.

```
G v = i,    G_kk = sum 1/R at node k,    G_kl = -1/R between k and l
```

Batteries and inductors (a short at DC) add one unknown current each, capacitors are open. Diodes and LEDs are nonlinear and are solved with Newton iterations and junction-voltage limiting, including the LED's series resistance. Structural checks run first, so the user gets a sentence ("no ground", "node 3 is connected to only one terminal") instead of a singular-matrix error.

ngspice runs as a batch subprocess on the same netlist. Both solvers must agree on every node voltage within 1 %. Comparing sorted voltages, not netlist text, makes the check independent of node numbering.

### 4.7 Interface (`app.py`, `web/circuit_view.html`)

A Streamlit app: upload a sketch, choose among the best three readings, edit the values, run. The result is an animated circuit (wire colour is voltage, moving dots are current, the LED glows), then the explanation, then a table of volts, current and power per part.

![Viewer output: 9 V battery, 330 ohm resistor, LED](../assets/viewer_led.png)

## 5. Results so far

**Symbol classifier** (test set, drafters 3 and 6):

| Measure | Value |
|---|---|
| Macro-F1 | 0.70 |
| Top-3 accuracy, every class | 0.89 or higher |
| Ground recall | 0.92 (0.17 before synthetic squiggle grounds) |
| Weakest top-1 recalls | LED 0.42, inductor 0.54, capacitor 0.57 |

Grounds were the largest error: 119 test ground crops were misclassified, most likely because the training data held too few squiggle-style grounds. Adding synthetic squiggle grounds raised ground recall from 0.17 to 0.92. LED is mostly confused with diode; this is resolved at the netlist stage, since both are written as diodes with different models.

**Circuit search.** On the demo sketch the best circuit is correct and has no violations (score -0.49); the second reading swaps battery and ground (-3.79) and the third reads a resistor as a diode (-6.07). The wide score gaps show the penalty working.

**Simulation.** The solver reproduces closed-form results (9 V, 1 kOhm, 2 kOhm divider gives 6 V and 3 mA) and passes its unit tests, including capacitor, inductor, mesh, diode and LED cases. Tests that need ngspice run when it is installed.

**LLM.** With `qwen3:4b` the demo circuit is written in a single attempt with a valid netlist and an explanation that names every component.

## 6. Still to do

- Component-value search in the E24 series for a target such as Vout = 5 V.
- Circuit-level evaluation on the 20 own sketches: *simulates* and *correct* (all node voltages within 1 % of the ground-truth simulation), reported as counts with bootstrap confidence intervals, plus the comparisons: argmax vs beam search, with vs without gap repair, LLM vs rule-based writer.

## 7. Limits

Simple circuits only; seven symbol classes; DC operating point only; crossing wires without a dot are not handled; values are typed by the user; the small test set (20 sketches) means results are reported as counts and intervals, not as precise percentages.

## 8. Conclusion

The project shows that a recognition error does not have to become a circuit error. Keeping the top three guesses and searching over whole circuits with simple electrical rules recovers most mistakes of a modest classifier, a local language model makes the result readable, and two independent solvers make it trustworthy. The remaining work is the value search and the final measurement on the own sketches.

## References

- CGHD, a public ground-truth dataset for handwritten circuit diagrams (CC BY 3.0).
- ResNet18 and torchvision, PyTorch.
- OpenCV, NetworkX, SciPy, NumPy.
- ngspice, SPICE circuit simulator.
- Ollama, local language models.
- Streamlit.
