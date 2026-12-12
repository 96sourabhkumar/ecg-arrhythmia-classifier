# paper_figures/

Publication-ready figures for an IEEE-style paper, regenerated from the repository data by

```bash
python paper_figures/make_figures.py
```

| Folder / file | Contents |
|---|---|
| `pdf/` | Vector PDF of every figure, fonts embedded (use these in LaTeX / Word) |
| `png/` | 600 dpi PNG of every figure |
| `data/` | The numbers behind the figures as CSV, plus `all_numbers.json` |
| `FIGURE_CAPTIONS.md` | For each figure: title, a caption ready to paste, the source files and how the data were obtained |
| `make_figures.py` | The script (Python 3, NumPy, Matplotlib) |

Style: single-column figures are 3.5 in wide and double-column figures 7.16 in, serif type at
7-8 pt, colour-blind-safe palette, no titles inside the images (captions belong in the paper).
Accuracy plots use dot charts rather than bars because their axes do not start at zero.

| # | File | Width | Shows |
|---|---|---|---|
| 1 | `fig01_system_architecture` | double | PS/PL partition and AXI register traffic |
| 2 | `fig02_ecgnet_architecture` | double | Layers and tensor shapes of the CNN |
| 3 | `fig03_accuracy_per_record_onboard` | double | On-board accuracy of each of the 22 test records |
| 4 | `fig04_confusion_matrix_onboard` | single | Confusion matrix (row %, counts) |
| 5 | `fig05_per_class_sensitivity_f1` | single | Per-class sensitivity and F1, patient-adaptive vs inter-patient |
| 6 | `fig06_accuracy_progression` | double | Accuracy gained by each PS correction, and the final board result |
| 7 | `fig07_accuracy_loss_analysis_v6` | single | Where the baseline lost accuracy (window position vs RR) |
| 8 | `fig08_qrs_detection_quality` | double | Detection Se/PPV before/after post-processing; per-record detector performance |
| 9 | `fig09_per_record_accuracy_by_version` | double | Per-record accuracy of baseline, post-processed and final systems |
| 10 | `fig10_bit_exact_verification_onboard` | double | Beats per record and 100 % agreement with the reference model |
| 11 | `fig11_cnn_latency_onboard` | double | CNN latency per beat on the board vs RTL simulation |
| 12 | `fig12_quantization_effect` | single | Float vs INT8 accuracy |
| 13 | `fig13_realtime_margin` | single | Inference time vs time between heartbeats |
| 14 | `fig14_fpga_resource_utilization` | single | LUT/FF/BRAM/DSP use of the XC7Z020 |
| 15 | `fig15_resource_breakdown_by_module` | double | LUTs and flip-flops per hardware module |
| 16 | `fig16_power_estimate` | double | On-chip power breakdown (estimate) and accelerator power of three designs |
| 17 | `fig17_design_space_exploration` | double | LUT/FF/DSP/power of ten builds; shared vs separate multipliers |
| 18 | `fig18_timing_slack` | double | Timing slack at 50 MHz for every build |
| 19 | `fig19_board_design_comparison` | double | Resources of the three board designs |
| 20 | `fig20_training_curve` | single | Validation accuracy and macro-F1 per epoch |
| 21 | `fig21_model_selection` | double | Training-configuration sweep and seed variation |
