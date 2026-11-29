# results/

Measured and generated results of the released design. Every number in the top-level README and
in `paper_figures/` comes from a file in this folder (or from `docs/accuracy_analysis.txt`).

| Folder | Contents | How obtained |
|---|---|---|
| [`board_run/`](board_run/) | Console output of the 22-record board test, 9 Oct 2026 | measured on the PYNQ-Z2 |
| [`evaluation/`](evaluation/) | Bit-exact INT8 evaluations (patient-adaptive and inter-patient), detector report, logs | software (identical to the hardware arithmetic) |
| [`models/`](models/) | Trained float models, training log, INT8 export of the inter-patient model | training / quantisation |
| [`implementation/`](implementation/) | Vivado post-route utilisation, timing and power reports of the released design | Vivado 2025.1 (power is an estimate) |
| [`design_space/`](design_space/) | Ten stand-alone builds of the hardware design-space study | Vivado (post-route, 50 MHz) |
