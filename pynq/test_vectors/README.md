# pynq/test_vectors/

One file per MIT-BIH DS2 record (22 files, about 2.6 MB each), written by
`software/make_board_vectors.py` and read by `software/board_test.py`.

| Array | Meaning |
|---|---|
| `x180` | the whole record decimated to 180 Hz, exactly as the driver streams it |
| `hw_peaks` | R-peaks the hardware detector must report (bit-exact golden model) |
| `peaks` | peaks after PS post-processing |
| `beat_k` | index of each classified beat in `peaks` |
| `rr_word` | 32-bit RR feature word the PL must latch for each beat |
| `cls_gold` | class the INT8 CNN must return for each beat |
| `label` | annotated AAMI class (0-4), or -1 for a detection with no matching annotation |

Derived from the MIT-BIH Arrhythmia Database (ODC-By 1.0).
