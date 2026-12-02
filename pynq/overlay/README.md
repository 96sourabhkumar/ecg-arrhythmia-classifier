# pynq/overlay/

`ecg_accel.bit` (bitstream, 4.0 MB) and `ecg_accel.hwh` (hardware handoff). PYNQ's `Overlay()`
needs both, with the same base name, in the same folder. They are byte-identical to the files
used in the 9 Oct 2026 board run (built with Vivado 2025.1; WNS +5.478 ns at 50 MHz).
`fpga/vivado/build.tcl` overwrites them when the design is rebuilt.
