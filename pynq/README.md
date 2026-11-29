# pynq/

Everything needed to run the classifier on a PYNQ-Z2 board.

| Item | Contents |
|---|---|
| `overlay/ecg_accel.bit`, `overlay/ecg_accel.hwh` | Bitstream and hardware handoff of the released design (the files used for the 9 Oct 2026 board run) |
| `test_vectors/record_<N>.npz` | Golden expectations for the 22 DS2 records |
| `make_pynq_package.py` | Builds `ecg_accel_pynq_package.zip` with exactly the files the board needs |
| `results/` | Created on the board by `board_test.py` (not tracked) |

## Running the board test

Prerequisites: a PYNQ-Z2 with a PYNQ image (Python 3 with NumPy and the `pynq` package) and
Jupyter access. The PYNQ image version used for the reported run was not recorded.

1. On the PC: `python pynq/make_pynq_package.py`
2. In Jupyter on the board, upload `pynq/ecg_accel_pynq_package.zip` to a folder, then in a notebook:

```python
!unzip -o ecg_accel_pynq_package.zip
import os, sys
os.chdir('ecg_accel/software'); sys.path.insert(0, '.')
from pynq import Overlay
ol = Overlay('../pynq/overlay/ecg_accel.bit')
import board_test as T          # prints "board_test 1.0.0: driver ... LOOKAHEAD=32 OK"
res = T.run_all(realtime=False) # all 22 records, about 50 minutes; records=[113, 202] for a 4-minute check
import board_summary as S; S.summary()
```

Expected output: `ALL PASS`, 49,027 beats bit-exact, on-board accuracy 39,613 / 40,816 = 97.05 %
on minutes 5-30. `realtime=True` paces the samples at the true 180 Hz instead (30 minutes per record).

What happens per beat (see `software/pynq_driver.py`): the PS writes each 180 Hz sample to
SAMPLE_IN, pops detected R-peaks, corrects them, waits until the beat is final, writes the
256-sample INT8 window and the RR word, sets START and reads CLASS_OUT.
