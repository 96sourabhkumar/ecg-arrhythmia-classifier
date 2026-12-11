"""
make_figures.py -- publication figures for the ECG arrhythmia classifier on the PYNQ-Z2.

    python paper_figures/make_figures.py        (from the repository root, or from anywhere)

Reads only files already in the repository (results/, docs/) and writes
    paper_figures/pdf/figNN_*.pdf     vector, fonts embedded (TrueType), for LaTeX/Word
    paper_figures/png/figNN_*.png     600 dpi raster of the same figure
    paper_figures/data/*.csv, all_numbers.json   the numbers behind every figure
    paper_figures/FIGURE_CAPTIONS.md  suggested caption, data source and provenance per figure
Style: IEEE two-column -- single column 3.5 in, double column 7.16 in, serif (Times-like) 8 pt.
Figures carry no in-image titles; the caption goes in the paper.  Numbers that come from the
written analysis rather than a machine-readable file are marked SRC_ANALYSIS below.
Needs: Python 3, numpy, matplotlib (>= 3.5).
"""
import os, re, csv, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
PDF, PNG, DATA = (os.path.join(HERE, d) for d in ('pdf', 'png', 'data'))
for d in (PDF, PNG, DATA): os.makedirs(d, exist_ok=True)
J = lambda *p: os.path.join(ROOT, *p)
F_BOARD = J('results', 'board_run', 'board_test_results_2026-10-09.txt')
F_PA = J('results', 'evaluation', 'weights_PA_test.json')
F_DS2 = J('results', 'evaluation', 'inter_patient_int8_DS2.json')
F_QRS = J('results', 'evaluation', 'qrs_detector_report.csv')
F_TRAIN = J('results', 'models', 'training_patient_adaptive.json')
F_UTIL, F_HIER, F_TIM, F_PWR = (J('results', 'implementation', f) for f in
                                ('utilization.rpt', 'utilization_hierarchical.rpt', 'timing_summary.rpt', 'power.rpt'))
F_V6LOOP = J('results', 'earlier_builds', 'detector_loop_v6_summary.txt')
F_UTIL6, F_TIM6 = J('results', 'earlier_builds', 'board_top_v6_util.rpt'), J('results', 'earlier_builds', 'board_top_v6_timing.rpt')
F_PWR6 = J('results', 'earlier_builds', 'board_top_v6_power.rpt')
F_UTILC, F_TIMC, F_PWRC = (J('results', 'earlier_builds', f) for f in ('build_c_board_top_util.rpt', 'build_c_board_top_timing.rpt', 'build_c_board_top_power.rpt'))
DSE = J('results', 'design_space')
SRC_ANALYSIS = 'docs/accuracy_analysis.txt'
rel = lambda p: os.path.relpath(p, ROOT).replace('\\', '/')

# ------------------------------------------------------------------ style (IEEE)
W1, W2 = 3.5, 7.16
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'Nimbus Roman', 'STIXGeneral', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'xtick.labelsize': 7,
    'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
    'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'lines.linewidth': 1.2,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'axes.grid.axis': 'y',
    'grid.linewidth': 0.4, 'grid.color': '#d9d9d9', 'axes.axisbelow': True, 'legend.frameon': False,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 600, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
    'figure.dpi': 150, 'hatch.linewidth': 0.5})
# categorical slots (validated reference palette, first three = all-pairs safe) + neutral
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
GRAY, DARK, INK2 = '#9a9893', '#3d3c39', '#52514e'
CLS = ['N', 'S', 'V', 'F', 'Q']
FIGS = []


def panel(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, f'({s})', transform=ax.transAxes, ha='right', va='bottom', fontsize=8, fontweight='bold')


def save(fig, name, title, caption, source, how):
    fig.savefig(os.path.join(PDF, name + '.pdf')); fig.savefig(os.path.join(PNG, name + '.png'))
    plt.close(fig); FIGS.append((name, title, caption, source, how))


def wcsv(name, header, rows):
    with open(os.path.join(DATA, name), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def barlabels(ax, bars, vals, fmt, dy=0.0, fs=6.5, **kw):
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + dy if b.get_height() >= 0 else dy,
                fmt.format(v), ha='center', va='bottom', fontsize=fs, color=DARK, **kw)


def dot_labels(ax, xs, ys, fmt, dy=0.35, fs=6.0, va='bottom', **kw):
    for x, y in zip(xs, ys):
        ax.text(x, y + dy if va == 'bottom' else y - dy, fmt.format(y), ha='center', va=va, fontsize=fs, color=DARK, **kw)


# ------------------------------------------------------------------ parsers
def _row(path, label):
    rx = re.compile(r'^\|\s*' + re.escape(label) + r'\s*\*?\s*\|')
    for line in open(path, encoding='utf-8', errors='ignore'):
        if rx.match(line): return [x.strip() for x in line.strip().strip('|').split('|')]


def used(p, l): c = _row(p, l); return float(c[1].replace('<', '')) if c else None
def avail(p, l): c = _row(p, l); return float(c[4]) if c else None


def wns(p, col=0):
    L = open(p, encoding='utf-8', errors='ignore').read().splitlines()
    for i, l in enumerate(L):
        if l.strip().startswith('WNS(ns)'): return float(L[i + 2].split()[col])


def power(p):
    t = open(p, encoding='utf-8', errors='ignore').read(); d = {}
    for k, lab in [('total', 'Total On-Chip Power (W)'), ('dynamic', 'Dynamic (W)'), ('static', 'Device Static (W)'),
                   ('tj', 'Junction Temperature (C)')]:
        m = re.search(r'\|\s*' + re.escape(lab) + r'\s*\|\s*([0-9.]+)', t); d[k] = float(m.group(1)) if m else None
    m = re.search(r'\|\s*Confidence Level\s*\|\s*(\w+)', t); d['confidence'] = m.group(1) if m else None
    m = re.search(r'\|\s*PS7\s*\|\s*([0-9.]+)', t); d['ps7'] = float(m.group(1)) if m else None
    m = re.search(r'\|\s*(board_top\w*_0|ecg_accel_top_0)\s*\|\s*([0-9.]+)', t); d['accel'] = float(m.group(2)) if m else None
    m = re.search(r'\|\s*ps7_0_axi_periph\s*\|\s*([0-9.]+)', t); d['axi'] = float(m.group(1)) if m else None
    return d


def hier(p):
    rows, st = [], []
    for line in open(p, encoding='utf-8', errors='ignore'):
        if not line.startswith('|') or 'Instance' in line: continue
        c = line.rstrip('\n').strip().strip('|').split('|')
        if len(c) < 10: continue
        ind = len(c[0]) - len(c[0].lstrip(' '))
        try: v = [float(x) for x in c[2:10]]
        except ValueError: continue
        while st and st[-1][0] >= ind: st.pop()
        st.append((ind, c[0].strip())); rows.append(('/'.join(s[1] for s in st), v))
    return rows


def board_log(p):
    t = open(p, encoding='utf-8', errors='ignore').read(); dec = json.JSONDecoder(); i = 0; recs = {}
    while True:
        j = t.find('{', i)
        if j < 0: break
        try: o, e = dec.raw_decode(t, j)
        except ValueError: i = j + 1; continue
        if isinstance(o, dict) and 'record' in o: recs[o['record']] = o
        i = e
    a = re.search(r'minutes 5-30.*?:\s*(\d+)/(\d+)', t); b = re.search(r'whole records.*?:\s*(\d+)/(\d+)', t)
    c = re.search(r'beats classified on FPGA:\s*(\d+)', t)
    return recs, (int(a.group(1)), int(a.group(2))), (int(b.group(1)), int(b.group(2))), int(c.group(1))


frac = lambda s: tuple(map(int, s.split('/')))

# ================================================================== data
recs, (pa_ok, pa_n), (wr_ok, wr_n), fpga_beats = board_log(F_BOARD)
R = sorted(recs, key=int); xi = np.arange(len(R))
PA, DS2, TR = (json.load(open(f)) for f in (F_PA, F_DS2, F_TRAIN))
acc = np.array([100 * recs[r]['acc_vs_labels_min5_30'] for r in R]); nb = [recs[r]['labelled_min5_30'] for r in R]
lat = np.array([recs[r]['cnn_latency_ms_mean'] for r in R])
v6 = {}
for l in open(F_V6LOOP):
    m = re.match(r'\s+(\d{3})\s+(\d+)\s+[+-]?[0-9.]+\s+\+-\s+[0-9.]+\s+([0-9.]+)', l)
    if m: v6[m.group(1)] = 100 * float(m.group(3))
wcsv('board_per_record.csv', ['record', 'beats_on_fpga', 'hw_peaks_match', 'cleaned_peaks_match', 'class_vs_golden',
     'rr_vs_golden', 'beats_min5_30', 'accuracy_min5_30_pct', 'beats_whole_record', 'accuracy_whole_record_pct',
     'cnn_latency_mean_ms', 'PASS'],
     [[r, recs[r]['beats'], recs[r]['hw_peaks_match'], recs[r]['cleaned_peaks_match'], recs[r]['class_vs_golden'],
       recs[r]['rr_vs_golden'], recs[r]['labelled_min5_30'], round(100 * recs[r]['acc_vs_labels_min5_30'], 2),
       recs[r]['labelled'], round(100 * recs[r]['acc_vs_labels'], 2), round(recs[r]['cnn_latency_ms_mean'], 3),
       recs[r]['PASS']] for r in R])


# ================================================================== diagrams
def box(ax, x, y, w, h, title, lines=(), fc='white', ec=DARK, lw=0.7, tfs=7.2, lfs=6.2, lh=0.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.08', fc=fc, ec=ec, lw=lw))
    th = 0.26 + lh * len(lines); top = y + h / 2 + th / 2
    ax.text(x + w / 2, top, title, ha='center', va='top', fontsize=tfs, fontweight='bold', color='#0b0b0b')
    for i, s in enumerate(lines):
        ax.text(x + w / 2, top - 0.27 - lh * i, s, ha='center', va='top', fontsize=lfs, color=INK2)


def arrow(ax, x0, y0, x1, y1, label=None, color=DARK, lfs=6):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=7, lw=0.7, color=color,
                                 shrinkA=0, shrinkB=0))
    if label:
        ax.text((x0 + x1) / 2, max(y0, y1) + 0.06, label, ha='center', va='bottom', fontsize=lfs, color=INK2, linespacing=1.1)


fig, ax = plt.subplots(figsize=(W2, 3.1)); ax.set_xlim(0, 14.3); ax.set_ylim(0, 6.2); ax.axis('off')
ax.add_patch(FancyBboxPatch((0.05, 0.05), 5.5, 6.05, boxstyle='round,pad=0,rounding_size=0.12', fc='#f3f6fb', ec=GRAY, lw=0.6))
ax.add_patch(FancyBboxPatch((8.0, 0.05), 6.2, 6.05, boxstyle='round,pad=0,rounding_size=0.12', fc='#f2faf6', ec=GRAY, lw=0.6))
ax.text(2.8, 5.95, 'Processing system (ARM Cortex-A9)', ha='center', va='top', fontsize=7.4, fontweight='bold')
ax.text(11.1, 5.95, 'Programmable logic (XC7Z020, 50 MHz)', ha='center', va='top', fontsize=7.4, fontweight='bold')
ys = [4.3, 2.95, 1.6, 0.25]; H = 1.0
box(ax, 0.35, ys[0], 4.9, H, 'Sample streaming', ['360 Hz MIT-BIH MLII -> 180 Hz (halfband)', 'one 12-bit sample per register write'])
box(ax, 0.35, ys[1], 4.9, H, 'Peak post-processing', ['position refinement, duplicate and', 'T-wave rejection, searchback'])
box(ax, 0.35, ys[2], 4.9, H, 'Beat window and RR features', ['256-sample window, z-normalised, INT8;', 'four integer RR features in one word'])
box(ax, 0.35, ys[3], 4.9, H, 'Classification control', ['start CNN, poll status, read class', '(N, S, V, F, Q)'])
box(ax, 8.3, ys[0], 5.6, H, 'Pan-Tompkins filter chain', ['low-pass, high-pass, derivative, square', '(shared DSP), moving-window integrator'])
box(ax, 8.3, ys[1], 5.6, H, 'Adaptive-threshold peak detector', ['R-peak = max |band-pass| near MWI peak;', 'indices queued in a FIFO'])
box(ax, 8.3, ys[2], 5.6, H, 'Beat buffer and RR select', ['256 x INT8 beat RAM; CFG = 1 selects', 'the PS-computed RR word'])
box(ax, 8.3, ys[3], 5.6, H, 'INT8 1D-CNN accelerator', ['4 conv + GAP + RR branch + 2 FC,', '609,816 cycles = 12.2 ms per beat'])
step = ys[0] - ys[1]
for y in ys[:-1]:
    arrow(ax, 2.8, y, 2.8, y - step + H)
for y in (ys[0], ys[2]):
    arrow(ax, 11.1, y, 11.1, y - step + H)
c = lambda y: y + H / 2
arrow(ax, 5.25, c(ys[0]), 8.3, c(ys[0]), 'SAMPLE_IN (0x20)')
arrow(ax, 8.3, c(ys[1]), 5.25, c(ys[1]), 'PEAK_POP (0x08)')
arrow(ax, 5.25, c(ys[2]), 8.3, c(ys[2]), 'BEAT_DATA (0x1C)\nRR_PS (0x38)')
arrow(ax, 8.3, c(ys[3]), 5.25, c(ys[3]), 'CLASS_OUT (0x0C)')
ax.text(6.775, 5.95, 'AXI4-Lite', ha='center', va='top', fontsize=7.2, fontweight='bold', color=DARK)
ax.text(6.775, 5.62, 'base 0x43C10000', ha='center', va='top', fontsize=6.2, color=INK2)
save(fig, 'fig01_system_architecture', 'System architecture and hardware/software partition',
     'Hardware/software partition of the arrhythmia classifier on the PYNQ-Z2. The programmable logic runs the '
     'Pan-Tompkins QRS detector and the INT8 CNN; the ARM processing system streams the ECG, corrects the detected '
     'R-peak positions, computes the RR features and controls classification. All traffic uses memory-mapped AXI4-Lite '
     'registers (no DMA).', 'hardware/rtl/, software/pynq_driver.py, software/pynq_mmio.py', 'design diagram')

bw, gap = 1.5, 0.42; X = lambda i: 0.1 + i * (bw + gap)
fig, ax = plt.subplots(figsize=(W2, 2.35)); ax.set_xlim(0, X(8) - gap + 0.25); ax.set_ylim(0, 4.3); ax.axis('off')
yt, ht, yb, hb = 2.45, 1.55, 0.2, 1.45
top = [('Input', ['1 x 256', 'INT8']), ('Conv 1', ['k = 5, 8 ch', 'ReLU, pool 2', '8 x 128']),
       ('Conv 2', ['k = 5, 16 ch', 'ReLU, pool 2', '16 x 64']), ('Conv 3', ['k = 3, 32 ch', 'ReLU, pool 2', '32 x 32']),
       ('Conv 4', ['k = 3, 32 ch', 'ReLU, pool 2', '32 x 16']), ('GAP', ['global average', 'pooling, 32'])]
for i, (tt, ls) in enumerate(top):
    box(ax, X(i), yt, bw, ht, tt, ls, fc='#eef4fc' if tt.startswith('Conv') else 'white', tfs=6.8, lfs=6.0)
    if i: arrow(ax, X(i) - gap, yt + ht / 2, X(i), yt + ht / 2)
bot = [(0, 'RR input', ['4 features', '(pre, post,', 'local, global)'], 'white'), (1, 'FC 4->16', ['ReLU'], '#fdf1ec'),
       (2, 'FC 16->16', ['ReLU'], '#fdf1ec'), (5, 'Concat', ['32 + 16 = 48'], 'white'),
       (6, 'FC 48->40', ['ReLU'], '#fdf1ec'), (7, 'FC 40->5', ['argmax:', 'N, S, V, F, Q'], '#fdf1ec')]
for i, tt, ls, fc in bot: box(ax, X(i), yb, bw, hb, tt, ls, fc=fc, tfs=6.8, lfs=6.0)
yc = yb + hb / 2
for a, b in ((0, 1), (1, 2), (5, 6), (6, 7)): arrow(ax, X(a) + bw, yc, X(b), yc)
arrow(ax, X(2) + bw, yc, X(5), yc)
arrow(ax, X(5) + bw / 2, yt, X(5) + bw / 2, yb + hb)
ax.text((X(6) + X(7) + bw) / 2, yt + ht - 0.05, '8,101 parameters\n7,728 INT8 weights + 165 biases\n(BatchNorm folded)\n'
        'INT8 activations,\n24-bit accumulators', ha='center', va='top', fontsize=6.3,
        color=INK2, linespacing=1.25)
save(fig, 'fig02_ecgnet_architecture', 'ECGNet: the quantised 1D-CNN implemented in hardware',
     'ECGNet, the 1D-CNN executed by the accelerator. Four convolution blocks (ReLU and 2:1 max-pooling) reduce the '
     '256-sample beat window to 32 x 16 activations, global average pooling gives 32 features, and an RR branch turns '
     'four RR-interval features into 16 more. Two fully connected layers produce the five AAMI classes. BatchNorm is '
     'folded into the weights before INT8 quantisation.', 'software/ecgnet.py, hardware/rtl/cnn/cnn_accelerator.v', 'design diagram')

# ================================================================== accuracy on the board
fig, ax = plt.subplots(figsize=(W2, 2.2)); ax.grid(axis='x', visible=True, lw=0.3, color='#eeeeee')
ax.axhline(100 * pa_ok / pa_n, color=GRAY, lw=0.8, ls='--', label=f'Overall: {100*pa_ok/pa_n:.2f}% ({pa_ok:,} of {pa_n:,} beats)')
ax.plot(xi, acc, 'o', ms=4.5, color=BLUE, label='Per record', zorder=3)
dot_labels(ax, xi, acc, '{:.1f}', dy=0.45, fs=5.8)
ax.set_xticks(xi); ax.set_xticklabels(R); ax.set_xlim(-0.6, len(R) - 0.4); ax.set_ylim(86, 101.5)
ax.set_xlabel('MIT-BIH record (DS2)'); ax.set_ylabel('Accuracy (%)')
ax.legend(loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=2, handlelength=2.0)
save(fig, 'fig03_accuracy_per_record_onboard', 'On-board classification accuracy per test record',
     f'Beat classification accuracy measured on the PYNQ-Z2 for each of the 22 DS2 records (patient-adaptive protocol, '
     f'minutes 5-30 of each record, {pa_n:,} beats). Dashed line: overall accuracy {100*pa_ok/pa_n:.2f}%. The lowest '
     'records are 213 (many fusion beats) and 222 (atrial flutter and nodal rhythm).', rel(F_BOARD), 'measured on the FPGA')

cm = np.array(PA['cm']); norm = 100 * cm / np.maximum(cm.sum(1, keepdims=True), 1)
fig, ax = plt.subplots(figsize=(W1, 2.75))
ax.imshow(norm, cmap='Blues', vmin=0, vmax=100); ax.grid(False)
for i in range(5):
    for j in range(5):
        ax.text(j, i, f'{norm[i, j]:.1f}\n({cm[i, j]:,})', ha='center', va='center', fontsize=5.8,
                color='white' if norm[i, j] > 55 else '#0b0b0b')
ax.set_xticks(range(5)); ax.set_xticklabels(CLS); ax.set_yticks(range(5))
ax.set_yticklabels([f'{c}  (n={cm[k].sum():,})' for k, c in enumerate(CLS)])
ax.set_xlabel('Predicted class'); ax.set_ylabel('Annotated class')
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
save(fig, 'fig04_confusion_matrix_onboard', 'Confusion matrix of the deployed classifier',
     f'Confusion matrix on the patient-adaptive test set ({PA["n"]:,} beats): row-normalised percentage with the beat '
     f'count in brackets. Accuracy {100*PA["acc"]:.2f}%, macro-F1 (N, S, V, F) {PA["mf1"]:.3f}. The FPGA output is '
     'bit-exact with the INT8 reference model on all 49,027 board beats, so this matrix is also the board\'s.',
     rel(F_PA), 'INT8 reference model, identical to the board output')
wcsv('confusion_matrix_patient_adaptive.csv', ['true\\pred'] + CLS, [[c] + list(map(int, cm[i])) for i, c in enumerate(CLS)])
wcsv('confusion_matrix_inter_patient.csv', ['true\\pred'] + CLS, [[c] + list(map(int, np.array(DS2['cm'])[i])) for i, c in enumerate(CLS)])

fig, axs = plt.subplots(2, 1, figsize=(W1, 3.5), sharex=True)
x4 = np.arange(4); w = 0.38
for ax, key, lab, s in [(axs[0], 'se', 'Sensitivity (%)', 'a'), (axs[1], 'f1', 'F1 score', 'b')]:
    a_, b_ = np.array(PA[key][:4]), np.array(DS2[key][:4])
    b1 = ax.bar(x4 - w / 2, a_, w, color=BLUE, label='Patient-adaptive (board)')
    b2 = ax.bar(x4 + w / 2, b_, w, color=ORANGE, label='Inter-patient (INT8 software)')
    f = '{:.1f}' if key == 'se' else '{:.2f}'
    barlabels(ax, b1, a_, f, dy=1 if key == 'se' else 0.01, fs=5.8); barlabels(ax, b2, b_, f, dy=1 if key == 'se' else 0.01, fs=5.8)
    ax.set_ylabel(lab); ax.set_ylim(0, 112 if key == 'se' else 1.12); panel(ax, s)
axs[1].set_xticks(x4); axs[1].set_xticklabels(['N', 'S', 'V', 'F'])
axs[1].set_xlabel('AAMI class')
axs[0].legend(loc='upper center', bbox_to_anchor=(0.5, 1.32), ncol=2, handlelength=1.2, columnspacing=1.0)
fig.tight_layout(h_pad=0.6)
save(fig, 'fig05_per_class_sensitivity_f1', 'Per-class sensitivity and F1 score',
     'Per-class sensitivity (a) and F1 score (b) for the deployed patient-adaptive model (measured on the board) and '
     'the inter-patient model (bit-exact INT8 software, never run on the board). Class Q (5 beats) is omitted. Fusion '
     'beats (F) are almost never recognised without patient adaptation (sensitivity 1.8%).',
     rel(F_PA) + ', ' + rel(F_DS2), 'INT8 reference model (= board for patient-adaptive)')
wcsv('per_class_metrics.csv', ['protocol', 'class', 'sensitivity_pct', 'f1', 'n_true'],
     [[p, c, round(D['se'][i], 2), round(D['f1'][i], 4), int(np.array(D['cm'])[i].sum())]
      for p, D in (('patient_adaptive', PA), ('inter_patient', DS2)) for i, c in enumerate(CLS)])

# SRC_ANALYSIS: docs/accuracy_analysis.txt sections 2 and 3
prog = [('v6 baseline\n(raw HW peaks)', 86.60, 83.40, GRAY), ('+ peak position\nrefinement', 89.73, 86.91, ORANGE),
        ('+ RR from refined\npeaks', 93.46, 90.52, ORANGE), ('+ dedupe, T-wave\nreject, searchback', 94.54, 92.97, ORANGE),
        ('INT8\nbit-exact', 94.60, 92.95, ORANGE), ('Patient-adaptive\nmodel (board)', 97.05, 95.48, BLUE)]
fig, ax = plt.subplots(figsize=(W2, 2.3)); x6 = np.arange(len(prog))
ax.plot(x6[:5], [p[1] for p in prog[:5]], '-', color=ORANGE, lw=0.8, zorder=2)
ax.plot(x6[:5], [p[2] for p in prog[:5]], ':', color=ORANGE, lw=0.8, zorder=2)
for i, p_ in enumerate(prog):
    ax.plot(i, p_[1], 'o', ms=5.5, color=p_[3], zorder=3)
    ax.plot(i, p_[2], 's', ms=5, mfc='white', mec=p_[3], mew=1.0, zorder=3)
    ax.text(i, p_[1] + 0.55, f'{p_[1]:.2f}', ha='center', va='bottom', fontsize=6.4, color=DARK)
    ax.text(i, p_[2] - 0.55, f'{p_[2]:.2f}', ha='center', va='top', fontsize=6.0, color=INK2)
ax.axvline(4.5, color=GRAY, lw=0.6, ls=':')
ax.text(2.0, 99.6, 'Inter-patient protocol (DS1 -> DS2)', ha='center', va='top', fontsize=6.8, color=INK2)
ax.text(5.0, 99.6, 'Patient-adaptive', ha='center', va='top', fontsize=6.8, color=INK2)
ax.set_xticks(x6); ax.set_xticklabels([p[0] for p in prog], fontsize=6.6); ax.set_xlim(-0.4, 5.6); ax.set_ylim(82, 100)
ax.set_ylabel('Accuracy (%)')
h = [plt.Line2D([], [], marker='o', ls='', color=DARK, ms=5), plt.Line2D([], [], marker='s', ls='', mfc='white', mec=DARK, ms=5)]
ax.legend(h, ['Accuracy (detected, annotated beats)', 'Strict accuracy (missed beats counted as errors)'],
          loc='lower right', handlelength=1.0)
save(fig, 'fig06_accuracy_progression', 'Accuracy gained by each processing step',
     'Effect of each processing-system correction on the deployed v6 network (inter-patient protocol, 22 DS2 records, '
     'same weights throughout; software evaluation, the INT8 value is bit-exact with the hardware), and the final '
     'patient-adaptive model measured on the board. Hatched bars count every annotated beat the detector missed as an error.',
     SRC_ANALYSIS, 'software (gray, orange) and measured on the FPGA (blue)')
wcsv('accuracy_progression.csv', ['step', 'accuracy_pct', 'strict_accuracy_pct'], [[p[0].replace('\n', ' '), p[1], p[2]] for p in prog])

lb = [('Annotated\nwindow + RR', 95.64, BLUE), ('Annotated window\ndetector RR', 91.01, ORANGE),
      ('Detector window\nannotated RR', 92.73, ORANGE), ('Detector window\n+ RR (v6)', 86.60, GRAY)]
fig, ax = plt.subplots(figsize=(W1, 2.2))
for i, (_, v, c_) in enumerate(lb): ax.plot(i, v, 'o', ms=6, color=c_, zorder=3)
dot_labels(ax, range(4), [v for _, v, _ in lb], '{:.2f}', dy=0.5, fs=6.6)
ax.set_xticks(range(4)); ax.set_xticklabels([l for l, _, _ in lb], fontsize=6.2); ax.set_xlim(-0.5, 3.5); ax.set_ylim(84, 98)
ax.set_ylabel('Accuracy (%)')
save(fig, 'fig07_accuracy_loss_analysis_v6', 'Where the baseline system lost accuracy',
     'Accuracy of the v6 network (float, 22 DS2 records) when the beat window position and the RR features come from '
     'the cardiologist annotations or from the hardware detector. Detector-derived RR features cost 4.6 points and '
     'misplaced windows 2.9 points, which motivated the peak post-processing on the processing system.',
     SRC_ANALYSIS, 'software (float)')

# ================================================================== detection
q = list(csv.DictReader(open(F_QRS))); recq = [r['record'] for r in q]
se_q = np.array([float(r['Se%']) for r in q]); ppv_q = np.array([float(r['PPV%']) for r in q])
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.3), gridspec_kw={'width_ratios': [1, 3.1]})
ax = axs[0]
for i, (bef, aft) in enumerate([(96.84, 98.24), (93.05, 99.52)]):
    ax.annotate('', xy=(i, aft), xytext=(i, bef), arrowprops=dict(arrowstyle='-|>', color=DARK, lw=0.7, mutation_scale=7))
    ax.plot(i, bef, 'o', ms=5.5, color=GRAY, zorder=3); ax.plot(i, aft, 'o', ms=5.5, color=BLUE, zorder=3)
    ax.text(i + 0.12, bef, f'{bef:.2f}', va='center', fontsize=6.3, color=DARK); ax.text(i + 0.12, aft, f'{aft:.2f}', va='center', fontsize=6.3, color=DARK)
ax.set_xticks([0, 1]); ax.set_xticklabels(['Sensitivity', 'Positive\npredictivity']); ax.set_xlim(-0.5, 1.6); ax.set_ylim(92, 100.6)
ax.set_ylabel('Detection performance (%)')
ax.legend([plt.Line2D([], [], marker='o', ls='', color=GRAY, ms=5), plt.Line2D([], [], marker='o', ls='', color=BLUE, ms=5)],
          ['Hardware detector', '+ PS post-processing'], loc='lower left', handlelength=1.0, fontsize=6.3); panel(ax, 'a')
ax = axs[1]; xq = np.arange(len(q))
ax.plot(xq, se_q, '-o', ms=2.6, lw=0.8, color=BLUE, label='Sensitivity')
ax.plot(xq, ppv_q, '-s', ms=2.6, lw=0.8, color=ORANGE, label='Positive predictivity')
for i, r in enumerate(recq):
    v = min(se_q[i], ppv_q[i])
    if v < 90: ax.annotate(r, (i, v), xytext=(4 if r != '113' else -15, -2), textcoords='offset points', fontsize=6, color=DARK)
ax.set_xticks(xq); ax.set_xticklabels(recq, rotation=90, fontsize=5.6); ax.set_xlim(-0.8, len(q) - 0.2); ax.set_ylim(25, 104)
ax.set_xlabel('MIT-BIH record (DS1 and DS2)'); ax.set_ylabel('Detection performance (%)'); ax.legend(loc='lower left', handlelength=1.4); panel(ax, 'b')
fig.tight_layout(w_pad=1.2)
save(fig, 'fig08_qrs_detection_quality', 'QRS detection quality before and after post-processing',
     '(a) Beat-detection sensitivity and positive predictivity on DS2 for the hardware Pan-Tompkins detector alone and '
     'after the processing-system corrections (parameters tuned on DS1 only). (b) Per-record results of the hardware '
     'detector alone on all 44 records: record 228 loses beats after the adaptive threshold over-adapts, and records 113 '
     'and 117 double-count tall T-waves.', SRC_ANALYSIS + ', ' + rel(F_QRS), 'software (bit-exact model of the RTL detector)')
wcsv('qrs_detector_per_record.csv', list(q[0].keys()), [list(r.values()) for r in q])

v6a = np.array([v6.get(r, np.nan) for r in R]); v7i = np.array([100 * DS2['per_record'][r]['acc'] for r in R])
fig, ax = plt.subplots(figsize=(W2, 2.3)); ax.grid(axis='x', visible=True, lw=0.3, color='#eeeeee')
ax.plot(xi - 0.18, v6a, 's', ms=3.6, color=GRAY, label='v6 baseline, inter-patient (86.60%)')
ax.plot(xi, v7i, '^', ms=3.8, color=ORANGE, label='With PS post-processing, inter-patient (94.60%)')
ax.plot(xi + 0.18, acc, 'o', ms=3.8, color=BLUE, label='Patient-adaptive, measured on board (97.05%)')
ax.set_xticks(xi); ax.set_xticklabels(R); ax.set_xlim(-0.6, len(R) - 0.4); ax.set_ylim(58, 101.5)
ax.set_xlabel('MIT-BIH record (DS2)'); ax.set_ylabel('Accuracy (%)')
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.0, columnspacing=1.2)
save(fig, 'fig09_per_record_accuracy_by_version', 'Per-record accuracy of the three system versions',
     'Per-record accuracy of the v6 baseline, the system with processing-system post-processing (both inter-patient, '
     'software) and the patient-adaptive model measured on the board (minutes 5-30 only). The largest gains are on '
     'records where the hardware detector failed (117, 212, 228, 232, 234).',
     rel(F_V6LOOP) + ', ' + rel(F_DS2) + ', ' + rel(F_BOARD), 'software and measured on the FPGA')
wcsv('per_record_accuracy_by_version.csv', ['record', 'v6_inter_patient_pct', 'postprocessed_inter_patient_pct', 'patient_adaptive_board_pct'],
     [[r, round(a, 2), round(b, 2), round(c, 2)] for r, a, b, c in zip(R, v6a, v7i, acc)])

# ================================================================== bit-exact, latency, real time
checks = ['HW R-peaks', 'Post-processed peaks', 'RR feature word', 'CNN class']
M = np.array([[1.0 if recs[r]['hw_peaks_match'] else 0, 1.0 if recs[r]['cleaned_peaks_match'] else 0,
               frac(recs[r]['rr_vs_golden'])[0] / frac(recs[r]['rr_vs_golden'])[1],
               frac(recs[r]['class_vs_golden'])[0] / frac(recs[r]['class_vs_golden'])[1]] for r in R]).T
fig, axs = plt.subplots(2, 1, figsize=(W2, 2.9), gridspec_kw={'height_ratios': [1.5, 1]}, sharex=True)
beats = [recs[r]['beats'] for r in R]
bb = axs[0].bar(xi, beats, 0.72, color=BLUE); barlabels(axs[0], bb, beats, '{:,}', dy=30, fs=5.4)
axs[0].set_ylabel('Beats classified\non the FPGA'); axs[0].set_ylim(0, max(beats) * 1.17); panel(axs[0], 'a')
axs[1].imshow(M, aspect='auto', cmap=matplotlib.colors.ListedColormap(['#e34948', '#cfe3f8']), vmin=0, vmax=1)
for i in range(4):
    for j in range(len(R)):
        axs[1].text(j, i, '100' if M[i, j] == 1 else f'{100*M[i,j]:.1f}', ha='center', va='center', fontsize=5.4, color='#0b0b0b')
axs[1].set_yticks(range(4)); axs[1].set_yticklabels(checks, fontsize=6.4); axs[1].grid(False)
for s in axs[1].spines.values(): s.set_visible(False)
axs[1].tick_params(length=0); panel(axs[1], 'b', y=1.03)
axs[1].set_xticks(xi); axs[1].set_xticklabels(R); axs[1].set_xlabel('MIT-BIH record (DS2)')
fig.tight_layout(h_pad=0.5)
save(fig, 'fig10_bit_exact_verification_onboard', 'Bit-exact agreement between the FPGA and the reference model',
     f'(a) Beats classified by the FPGA per record ({fpga_beats:,} in total). (b) Percentage of beats for which the '
     'board output equals the Python reference model, for the hardware R-peaks, the post-processed peaks, the RR '
     'feature word read back from the PL and the CNN class. All 88 entries are 100%.', rel(F_BOARD), 'measured on the FPGA')

fig, ax = plt.subplots(figsize=(W2, 2.0)); ax.grid(axis='x', visible=True, lw=0.3, color='#eeeeee')
ax.plot(xi, lat, 'o', ms=4.2, color=BLUE, label='Measured on board (per-record mean, includes Python polling)', zorder=3)
ax.axhline(12.196, color=ORANGE, lw=1.0, ls='--', label='RTL simulation: 609,816 cycles at 50 MHz = 12.196 ms')
ax.set_xticks(xi); ax.set_xticklabels(R); ax.set_xlim(-0.6, len(R) - 0.4); ax.set_ylim(12.0, 12.95)
ax.set_xlabel('MIT-BIH record (DS2)'); ax.set_ylabel('CNN latency per beat (ms)')
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.6)
save(fig, 'fig11_cnn_latency_onboard', 'CNN inference latency per beat',
     f'Time from the CNN start command to the done flag, averaged per record on the board (mean {lat.mean():.2f} ms, '
     f'range {lat.min():.2f}-{lat.max():.2f} ms). The board value includes AXI polling from Python; the dashed line is '
     'the cycle count from RTL simulation.', rel(F_BOARD) + ', docs/development_log.md (cycle count)',
     'measured on the FPGA and RTL simulation')

grp = [('Patient-adaptive\n(minutes 5-30)', 97.11, 97.05), ('Inter-patient\n(DS2)', 94.54, 94.60)]
fig, ax = plt.subplots(figsize=(W1, 2.1)); x2 = np.arange(2)
for i, (_, fl, q8) in enumerate(grp):
    ax.plot([i - 0.12, i + 0.12], [fl, q8], '-', color=GRAY, lw=0.7, zorder=2)
    ax.plot(i - 0.12, fl, 'o', ms=6, color=GRAY, zorder=3); ax.plot(i + 0.12, q8, 'o', ms=6, color=BLUE, zorder=3)
    ax.text(i - 0.2, fl, f'{fl:.2f}', ha='right', va='center', fontsize=6.6, color=DARK)
    ax.text(i + 0.2, q8, f'{q8:.2f}', ha='left', va='center', fontsize=6.6, color=DARK)
ax.set_xticks(x2); ax.set_xticklabels([g[0] for g in grp]); ax.set_xlim(-0.6, 1.6); ax.set_ylim(93.5, 98.2); ax.set_ylabel('Accuracy (%)')
ax.legend([plt.Line2D([], [], marker='o', ls='', color=GRAY, ms=5), plt.Line2D([], [], marker='o', ls='', color=BLUE, ms=5)],
          ['Float (PyTorch)', 'INT8, bit-exact with the FPGA'], loc='upper right', handlelength=1.0)
save(fig, 'fig12_quantization_effect', 'Accuracy of the float and INT8 models',
     'Accuracy of the floating-point and the INT8 models on the same beats. Quantisation changes accuracy by less than '
     '0.1 percentage point under both protocols.', SRC_ANALYSIS, 'software')

bud = [('CNN, one beat\n(RTL sim.)', 12.196, BLUE), ('CNN, one beat\n(board)', float(lat.mean()), BLUE),
       ('Beat interval\nat 200 bpm', 300.0, GRAY), ('Beat interval\nat 60 bpm', 1000.0, GRAY)]
fig, ax = plt.subplots(figsize=(W1, 2.1))
bb = ax.bar(range(4), [b[1] for b in bud], 0.6, color=[b[2] for b in bud]); ax.set_yscale('log')
for b, (_, v, _) in zip(bb, bud): ax.text(b.get_x() + b.get_width() / 2, v * 1.12, f'{v:.1f} ms', ha='center', fontsize=6.5, color=DARK)
ax.set_xticks(range(4)); ax.set_xticklabels([b[0] for b in bud], fontsize=6.4); ax.set_ylim(5, 3000); ax.set_ylabel('Time (ms, log scale)')
save(fig, 'fig13_realtime_margin', 'Real-time margin of the classifier',
     f'CNN time per beat compared with the time between heartbeats. Even at 200 beats/min the classifier is about '
     f'{300/lat.mean():.0f} times faster than required. The board test replays recorded signals; no analogue ECG front end was built.',
     rel(F_BOARD), 'measured on the FPGA and RTL simulation')

# ================================================================== FPGA implementation
res = [('Slice LUTs', 'Slice LUTs'), ('LUT as logic', 'LUT as Logic'), ('LUT as memory', 'LUT as Memory'),
       ('Flip-flops', 'Slice Registers'), ('Block RAM tiles', 'Block RAM Tile'), ('DSP48E1 slices', 'DSPs')]
U = [(n, used(F_UTIL, l), avail(F_UTIL, l)) for n, l in res]
fig, ax = plt.subplots(figsize=(W1, 1.9)); ax.grid(axis='x'); ax.grid(axis='y', visible=False)
pct = [100 * u / a for _, u, a in U]; yy = np.arange(len(U))[::-1]
ax.barh(yy, pct, 0.62, color=BLUE)
for y, (n, u, a), p in zip(yy, U, pct): ax.text(p + 0.3, y, f'{u:,g} / {a:,.0f}  ({p:.1f}%)', va='center', fontsize=6.3, color=DARK)
ax.set_yticks(yy); ax.set_yticklabels([n for n, _, _ in U]); ax.set_xlim(0, 22); ax.set_xlabel('Utilisation of the XC7Z020 (%)')
save(fig, 'fig14_fpga_resource_utilization', 'FPGA resource utilisation',
     'Post-route resource utilisation of the complete design (accelerator, AXI interconnect and PS interface) on the '
     'Zynq XC7Z020 of the PYNQ-Z2. The two DSP slices are the shared multiplier and the FC-engine address multiply.',
     rel(F_UTIL), 'Vivado report (post-route)')
wcsv('fpga_utilization.csv', ['resource', 'used', 'available', 'percent'], [[n, u, a, round(100 * u / a, 2)] for n, u, a in U])

H = hier(F_HIER)
def hv(rx):
    for p, v in H:
        if re.search(rx, p): return v
mods = [('AXI interconnect (Xilinx IP)', r'system_i/ps7_0_axi_periph$'), ('AXI-Lite register block', r'/u_axi$'),
        ('Top-level glue logic', r'inst/\(inst\)$'), ('CNN control + on-chip memories', r'/u_cnn/\(u_cnn\)$'),
        ('Conv1D engine', r'/u_cnn/u_cv$'), ('FC engine', r'/u_cnn/u_fc$'), ('Pan-Tompkins filters', r'/u_fe/u_fe$'),
        ('Peak detector', r'/u_th$'), ('RR feature engine', r'/u_rr$'), ('Shared multiplier', r'/u_shared_mult$'),
        ('FIFOs (peak, RR)', None)]
MV = []
for n, rx in mods:
    v = [a + b for a, b in zip(hv(r'/u_peak_q$'), hv(r'/u_rr_q$'))] if rx is None else hv(rx)
    if n == 'Top-level glue logic': v = [a + b for a, b in zip(v, hv(r'/u_fe/\(u_fe\)$'))]
    MV.append((n, v))
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.6), sharey=True)
yy = np.arange(len(MV))[::-1]
for ax in axs: ax.grid(axis='x'); ax.grid(axis='y', visible=False)
axs[0].barh(yy, [v[0] - v[2] for _, v in MV], 0.62, color=BLUE, label='Logic LUTs')
axs[0].barh(yy, [v[2] for _, v in MV], 0.62, left=[v[0] - v[2] for _, v in MV], color='#a9c9ef', label='LUTs as distributed RAM')
for y, (_, v) in zip(yy, MV): axs[0].text(v[0] + 30, y, f'{v[0]:.0f}', va='center', fontsize=6, color=DARK)
axs[0].set_yticks(yy); axs[0].set_yticklabels([n for n, _ in MV], fontsize=6.6); axs[0].set_xlim(0, 3200)
axs[0].set_xlabel('LUTs'); axs[0].legend(loc='lower right', handlelength=1.0); panel(axs[0], 'a')
axs[1].barh(yy, [v[4] for _, v in MV], 0.62, color=AQUA)
for y, (_, v) in zip(yy, MV):
    extra = []
    if v[5] or v[6]: extra.append('BRAM: ' + ', '.join(f'{n:.0f}x{k}' for n, k in ((v[5], '36K'), (v[6], '18K')) if n))
    if v[7]: extra.append(f'{v[7]:.0f} DSP')
    axs[1].text(v[4] + 30, y, f'{v[4]:.0f}' + ('  (' + ', '.join(extra) + ')' if extra else ''), va='center', fontsize=6, color=DARK)
axs[1].set_xlim(0, 2600); axs[1].set_xlabel('Flip-flops'); panel(axs[1], 'b')
fig.tight_layout(w_pad=1.0)
save(fig, 'fig15_resource_breakdown_by_module', 'Resource use of each hardware module',
     'Post-route LUTs (a) and flip-flops (b) per module, with block RAM and DSP usage. Of the 6,146 LUTs, 2,020 implement '
     'the CNN weight and activation memories as distributed RAM; the filter chain (dominated by the 32-tap moving-window '
     'integrator) is the largest flip-flop user.', rel(F_HIER), 'Vivado report (post-route)')
wcsv('resource_breakdown_by_module.csv', ['module', 'LUTs', 'logic_LUTs', 'LUTRAM', 'SRL', 'FFs', 'RAMB36', 'RAMB18', 'DSP'],
     [[n] + [int(x) for x in v] for n, v in MV])

p7, p6, pc = power(F_PWR), power(F_PWR6), power(F_PWRC)
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.0), gridspec_kw={'width_ratios': [1.25, 1]})
ax = axs[0]; ax.grid(axis='x'); ax.grid(axis='y', visible=False)
parts = [('Processing system (PS7)', p7['ps7'], GRAY), ('Device static', p7['static'], '#c9c7c1'),
         ('ECG accelerator (PL)', p7['accel'], BLUE), ('AXI interconnect', p7['axi'], AQUA)]
yy = np.arange(4)[::-1]
ax.barh(yy, [p[1] for p in parts], 0.6, color=[p[2] for p in parts])
for y, (n, v, _) in zip(yy, parts): ax.text(v + 0.02, y, f'{1000*v:.0f} mW ({100*v/p7["total"]:.1f}%)', va='center', fontsize=6.3, color=DARK)
ax.set_yticks(yy); ax.set_yticklabels([p[0] for p in parts], fontsize=6.6); ax.set_xlim(0, 1.75)
ax.set_xlabel(f'Power (W); total on-chip {p7["total"]:.3f} W'); panel(ax, 'a')
ax = axs[1]; dsg = [('128-sample\ndesign', pc), ('v6\nboard', p6), ('Released\n(v7)', p7)]
bb = ax.bar(range(3), [1000 * d[1]['accel'] for d in dsg], 0.55, color=[GRAY, GRAY, BLUE])
barlabels(ax, bb, [1000 * d[1]['accel'] for d in dsg], '{:.0f} mW', dy=0.4, fs=6.5)
ax.set_xticks(range(3)); ax.set_xticklabels([d[0] for d in dsg], fontsize=6.6); ax.set_ylim(0, 35)
ax.set_ylabel('Accelerator power (mW)'); panel(ax, 'b')
fig.tight_layout(w_pad=1.2)
save(fig, 'fig16_power_estimate', 'Estimated on-chip power',
     f'(a) Vivado post-route power estimate of the released design (vectorless, confidence {p7["confidence"]}, junction '
     f'{p7["tj"]} C): the ARM processing system dominates and the accelerator draws about {1000*p7["accel"]:.0f} mW. '
     '(b) Accelerator power of the three board designs built during the project. These are tool estimates, not '
     'bench measurements.', rel(F_PWR) + ', ' + rel(F_PWR6) + ', ' + rel(F_PWRC), 'Vivado estimate (not measured)')
wcsv('power_estimate.csv', ['item', 'watts'], [['total_on_chip', p7['total']], ['dynamic', p7['dynamic']], ['device_static', p7['static']],
     ['PS7', p7['ps7']], ['ECG_accelerator', p7['accel']], ['AXI_interconnect', p7['axi']], ['junction_temp_C', p7['tj']]])

BUILDS = [('A', 'A_frontend', 'QRS front end'), ('B', 'B_cnn', 'CNN (128-sample)'), ('AB', 'AB_frontend_cnn_unshared', 'A + B, separate multipliers'),
          ('ABN', 'ABN_frontend_cnn_unshared_narrow', 'A + B, narrow widths'), ('BN', 'BN_cnn_narrow', 'CNN, narrow widths'),
          ('C', 'C_frontend_cnn_shared_multiplier', 'A + B, one shared multiplier'), ('FA', 'FA_frontend_arithmetic', 'front-end arithmetic only'),
          ('FN', 'FN_frontend_narrow', 'front end, narrow widths'), ('RR', 'RR_rr_feature_engine', 'RR feature engine'), ('SQ', 'SQ_squarer', 'squarer')]
BR = []
for k, d, desc in BUILDS:
    u = os.path.join(DSE, d, 'utilization.rpt'); pw = power(os.path.join(DSE, d, 'power.rpt'))
    BR.append([k, desc, used(u, 'Slice LUTs'), used(u, 'Slice Registers'), used(u, 'Block RAM Tile'), used(u, 'DSPs'),
               wns(os.path.join(DSE, d, 'timing.rpt')), pw['total'], pw['dynamic']])
wcsv('design_space_exploration.csv', ['build', 'description', 'LUTs', 'FFs', 'BRAM_tiles', 'DSPs', 'WNS_ns_50MHz', 'total_power_W', 'dynamic_power_W'], BR)
fig, axs = plt.subplots(2, 2, figsize=(W2, 3.6)); lab = [b[0] for b in BR]
for ax, idx, yl, s in [(axs[0, 0], 2, 'LUTs', 'a'), (axs[0, 1], 3, 'Flip-flops', 'b'), (axs[1, 0], 5, 'DSP48E1 slices', 'c'),
                       (axs[1, 1], 8, 'Dynamic power (mW)', 'd')]:
    vals = [b[idx] * (1000 if idx == 8 else 1) for b in BR]
    bb = ax.bar(lab, vals, 0.66, color=[BLUE if b[0] in ('AB', 'C') else GRAY for b in BR])
    barlabels(ax, bb, vals, '{:g}' if idx != 8 else '{:.0f}', dy=max(vals) * 0.015, fs=5.8)
    ax.set_ylim(0, max(vals) * 1.17); ax.set_ylabel(yl); ax.tick_params(axis='x', labelsize=6.6); panel(ax, s)
fig.tight_layout(h_pad=0.8, w_pad=1.2)
save(fig, 'fig17_design_space_exploration', 'Hardware design-space exploration',
     'Post-route LUTs (a), flip-flops (b), DSP slices (c) and estimated dynamic power (d) of ten stand-alone builds at '
     '50 MHz. ' + '; '.join(f'{b[0]}: {b[1]}' for b in BR) + '. Highlighted: sharing one multiplier between the QRS '
     'squarer and the CNN (C) against separate multipliers (AB) reduces DSPs from 8 to 1, LUTs by 27% and flip-flops by 37%.',
     'results/design_space/*/{utilization,timing,power}.rpt', 'Vivado reports (post-route); power is an estimate')

BV = [('128-sample design (board)', F_UTILC, F_TIMC), ('v6 (board)', F_UTIL6, F_TIM6), ('Released v7 (board)', F_UTIL, F_TIM)]
BVR = [[n, used(u, 'Slice LUTs'), used(u, 'Slice Registers'), used(u, 'Block RAM Tile'), used(u, 'DSPs'), wns(t), wns(t, 4)] for n, u, t in BV]
wcsv('board_design_comparison.csv', ['design', 'LUTs', 'FFs', 'BRAM_tiles', 'DSPs', 'WNS_ns', 'WHS_ns'], BVR)
alln = [(b[0], b[6], False) for b in BR] + [('128-smp\nboard', BVR[0][5], False), ('v6\nboard', BVR[1][5], False), ('v7\nboard', BVR[2][5], True)]
fig, ax = plt.subplots(figsize=(W2, 2.1))
bb = ax.bar(range(len(alln)), [a[1] for a in alln], 0.66, color=[BLUE if a[2] else GRAY for a in alln])
for b, (_, v, _) in zip(bb, alln):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.2, f'{v:.2f}', ha='center', va='bottom', fontsize=5.8, color=DARK)
ax.set_xticks(range(len(alln))); ax.set_xticklabels([a[0] for a in alln], fontsize=6.4); ax.set_ylim(0, 13.8)
ax.axvline(9.5, color=GRAY, lw=0.6, ls=':'); ax.set_ylabel('Worst negative slack (ns)')
ax.text(4.5, 13.6, 'Stand-alone builds (design-space study)', ha='center', va='top', fontsize=6.6, color=INK2)
ax.text(11.0, 13.6, 'Complete board designs', ha='center', va='top', fontsize=6.6, color=INK2)
save(fig, 'fig18_timing_slack', 'Timing slack at 50 MHz',
     f'Worst negative slack at the 20 ns (50 MHz) clock for every build; positive slack means timing is met. The released '
     f'design closes with {BVR[2][5]:.3f} ns of slack (hold slack {BVR[2][6]:.3f} ns).',
     'results/design_space/*/timing.rpt, ' + rel(F_TIM) + ', ' + rel(F_TIM6) + ', ' + rel(F_TIMC), 'Vivado reports (post-route)')

fig, axs = plt.subplots(1, 4, figsize=(W2, 1.9))
for ax, idx, yl, s in [(axs[0], 1, 'LUTs', 'a'), (axs[1], 2, 'Flip-flops', 'b'), (axs[2], 3, 'BRAM tiles', 'c'), (axs[3], 4, 'DSP slices', 'd')]:
    vals = [b[idx] for b in BVR]
    bb = ax.bar(range(3), vals, 0.6, color=[GRAY, GRAY, BLUE]); barlabels(ax, bb, vals, '{:,g}', dy=max(vals) * 0.02, fs=6)
    ax.set_xticks(range(3)); ax.set_xticklabels(['128-smp', 'v6', 'v7'], fontsize=6.6); ax.set_ylim(0, max(vals) * 1.2)
    ax.set_ylabel(yl); panel(ax, s, x=-0.05)
    if idx == 4: ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
fig.tight_layout(w_pad=0.9)
save(fig, 'fig19_board_design_comparison', 'Resources of the three board designs',
     'Post-route resources of the complete board designs: the first 128-sample design, the v6 design (256-sample window, '
     'RR branch) and the released v7 design (adds the processing-system RR register). v7 needs '
     f'{BVR[2][1]-BVR[1][1]:+.0f} LUTs and {BVR[2][2]-BVR[1][2]:+.0f} flip-flops relative to v6.',
     rel(F_UTILC) + ', ' + rel(F_UTIL6) + ', ' + rel(F_UTIL), 'Vivado reports (post-route)')

# ================================================================== training and model selection
hist = np.array(TR['hist'])
fig, axs = plt.subplots(2, 1, figsize=(W1, 2.9), sharex=True)
axs[0].plot(hist[:, 0], 100 * hist[:, 1], '-o', ms=2.6, color=BLUE); axs[0].set_ylabel('Validation\naccuracy (%)')
axs[1].plot(hist[:, 0], hist[:, 2], '-s', ms=2.6, color=ORANGE); axs[1].set_ylabel('Validation\nmacro-F1')
for ax, s in zip(axs, 'ab'):
    ax.axvline(TR['epoch'], color=DARK, lw=0.6, ls='--'); panel(ax, s)
axs[0].text(TR['epoch'] - 0.3, 95.3, f'selected epoch {TR["epoch"]}', ha='right', fontsize=6.4, color=DARK)
axs[1].set_xlabel('Epoch'); axs[1].set_xticks(range(0, len(hist), 2))
fig.tight_layout(h_pad=0.5)
save(fig, 'fig20_training_curve', 'Training curve of the deployed model',
     f'Validation accuracy (a) and macro-F1 (b) per epoch on the held-out validation minute (minute 4-5 of each DS2 '
     f'record). The model of epoch {TR["epoch"]} (validation accuracy {100*TR["val_acc"]:.2f}%) was selected; the test '
     f'minutes were scored once afterwards (float test accuracy {100*TR["test_acc"]:.2f}%).', rel(F_TRAIN), 'software (training log)')
wcsv('training_curve.csv', ['epoch', 'val_accuracy', 'val_macro_f1'], [[int(a), round(b, 5), round(c, 5)] for a, b, c in hist])

# SRC_ANALYSIS: docs/accuracy_analysis.txt section 3 (config sweep, seeds)
sweep = [('Fine-tune\nv6 model', 96.83, 95.23), ('wpow 0.5\n20 ep', 98.45, 96.85), ('wpow 0.5\n30 ep', 98.76, 97.12),
         ('wpow 1.0\ncap 20', 94.79, 92.53), ('wpow 0.35\n20 ep', 98.82, 97.18), ('wpow 0.5\nlocal x4\n(selected)', 98.88, 97.11)]
seeds = [97.11, 96.45, 97.15]
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.2), gridspec_kw={'width_ratios': [2.6, 1]})
x6 = np.arange(len(sweep))
axs[0].plot(x6 - 0.1, [s[1] for s in sweep], 's', ms=4.5, color=GRAY, label='Validation (used for selection)')
axs[0].plot(x6 + 0.1, [s[2] for s in sweep], 'o', ms=4.5, color=BLUE, label='Test (reported once)')
for i, s_ in enumerate(sweep):
    axs[0].text(i - 0.1, s_[1] + 0.3, f'{s_[1]:.2f}', ha='center', va='bottom', fontsize=5.8, color=INK2)
    axs[0].text(i + 0.1, s_[2] - 0.3, f'{s_[2]:.2f}', ha='center', va='top', fontsize=5.8, color=DARK)
axs[0].set_xticks(x6); axs[0].set_xticklabels([s[0] for s in sweep], fontsize=6.2); axs[0].set_xlim(-0.5, 5.5); axs[0].set_ylim(91, 100.6)
axs[0].set_ylabel('Float accuracy (%)'); axs[0].legend(loc='lower right', handlelength=1.0); panel(axs[0], 'a')
axs[1].plot(range(3), seeds, 'o', ms=5.5, color=BLUE, zorder=3); dot_labels(axs[1], range(3), seeds, '{:.2f}', dy=0.06, fs=6.2)
axs[1].axhline(np.mean(seeds), color=GRAY, lw=0.7, ls='--')
axs[1].text(2.4, np.mean(seeds) - 0.05, f'mean {np.mean(seeds):.2f}\n+/- {np.std(seeds, ddof=1):.2f}', ha='right', va='top', fontsize=6.2, color=DARK)
axs[1].set_xticks(range(3)); axs[1].set_xticklabels(['seed 0', 'seed 1', 'seed 2']); axs[1].set_xlim(-0.5, 2.5); axs[1].set_ylim(96.0, 97.5)
axs[1].set_ylabel('Float test accuracy (%)'); panel(axs[1], 'b')
fig.tight_layout(w_pad=1.2)
save(fig, 'fig21_model_selection', 'Model selection and seed variation',
     '(a) Training configurations compared for the patient-adaptive model (wpow: class-weight exponent; local x4: the '
     'adaptation beats repeated four times). Selection used validation accuracy only. (b) Test accuracy of the selected '
     'configuration over three random seeds (96.90 +/- 0.39%); the deployed model is seed 0.',
     SRC_ANALYSIS, 'software (float)')

# ================================================================== key numbers + captions
KEY = [
 ('On-board accuracy, patient-adaptive test (minutes 5-30)', f'{100*pa_ok/pa_n:.2f}% ({pa_ok:,}/{pa_n:,} beats)', 'measured on the FPGA'),
 ('On-board accuracy, whole records', f'{100*wr_ok/wr_n:.2f}% ({wr_ok:,}/{wr_n:,})', 'measured on the FPGA (includes adaptation minutes)'),
 ('Strict accuracy / macro-F1, patient-adaptive', f'{100*PA["strict"]:.2f}% / {PA["mf1"]:.3f}', 'INT8 reference (= board)'),
 ('Accuracy, inter-patient (DS1 -> DS2)', f'{100*DS2["acc"]:.2f}% (strict {100*DS2["strict"]:.2f}%, macro-F1 {DS2["mf1"]:.3f})', 'INT8 software; not run on the board'),
 ('Board beats bit-exact with the reference model', f'{fpga_beats:,} / {fpga_beats:,}, 22/22 records', 'measured on the FPGA'),
 ('CNN latency per beat', f'12.196 ms simulated; {lat.mean():.2f} ms board mean', 'RTL simulation / measured'),
 ('Clock; worst negative / hold slack', f'50 MHz; +{BVR[2][5]:.3f} ns / +{BVR[2][6]:.3f} ns', 'Vivado post-route'),
 ('LUTs / FFs / BRAM / DSP', f'{U[0][1]:,.0f} / {U[3][1]:,.0f} / {U[4][1]:g} / {U[5][1]:.0f}', 'Vivado post-route'),
 ('Power: total on-chip / PS7 / accelerator', f'{p7["total"]:.3f} W / {p7["ps7"]:.3f} W / {p7["accel"]:.3f} W', f'Vivado estimate ({p7["confidence"]})'),
 ('Model size', '8,101 parameters (7,728 weights + 165 biases stored)', 'design')]
wcsv('key_numbers.csv', ['quantity', 'value', 'how_obtained'], KEY)
json.dump({'key_numbers': [dict(zip(('quantity', 'value', 'how_obtained'), k)) for k in KEY],
           'board_per_record': {r: recs[r] for r in R}, 'confusion_patient_adaptive': PA['cm'], 'confusion_inter_patient': DS2['cm'],
           'design_space': BR, 'board_designs': BVR, 'power': p7}, open(os.path.join(DATA, 'all_numbers.json'), 'w'), indent=1, default=str)
with open(os.path.join(HERE, 'FIGURE_CAPTIONS.md'), 'w', encoding='utf-8') as f:
    f.write('# Figure captions\n\nGenerated by `make_figures.py`. Each entry gives a short title, a caption you can paste '
            'into the paper, the repository files the numbers come from, and how the numbers were obtained. '
            'Every figure exists as `pdf/<name>.pdf` (vector) and `png/<name>.png` (600 dpi).\n\n')
    for i, (n, t, c, s, h) in enumerate(FIGS, 1):
        f.write(f'## Fig. {i}. {t}\n\n`{n}`\n\n**Caption.** {c}\n\n- Data: `{s}`\n- Obtained by: {h}\n\n')
print(f'{len(FIGS)} figures written to {HERE}')
