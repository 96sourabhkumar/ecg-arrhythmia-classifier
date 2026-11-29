"""
make_pynq_package.py -- bundle everything the PYNQ-Z2 needs into one zip.

    python pynq/make_pynq_package.py          ->  pynq/ecg_accel_pynq_package.zip

The zip keeps the repository layout (so the relative paths inside the scripts still work):
    ecg_accel/software/   config.py, qrs/, peak_postprocessing.py, pynq_mmio.py,
                          pynq_driver.py, board_test.py, board_summary.py
    ecg_accel/hardware/weights/quant_params.json
    ecg_accel/pynq/overlay/ecg_accel.bit, ecg_accel.hwh
    ecg_accel/pynq/test_vectors/record_*.npz
See pynq/README.md for the notebook commands.
"""
import os, glob, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
FILES = ['software/config.py', 'software/qrs/pan_tompkins.py', 'software/qrs/rr_features.py',
         'software/peak_postprocessing.py', 'software/pynq_mmio.py', 'software/pynq_driver.py',
         'software/board_test.py', 'software/board_summary.py', 'hardware/weights/quant_params.json',
         'pynq/overlay/ecg_accel.bit', 'pynq/overlay/ecg_accel.hwh']
FILES += [os.path.relpath(p, ROOT).replace('\\', '/') for p in sorted(glob.glob(os.path.join(HERE, 'test_vectors', 'record_*.npz')))]
out = os.path.join(HERE, 'ecg_accel_pynq_package.zip')
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in FILES:
        z.write(os.path.join(ROOT, f), 'ecg_accel/' + f)
print(f'wrote {out} ({len(FILES)} files)')
