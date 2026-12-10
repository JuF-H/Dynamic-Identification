# External Robot Data CSV Specification

Use `src.dataset_io.load_csv_dataset(csv_path, is_raw_1khz=...)` to load your real robot logs:
1. **Raw 1 kHz hardware log (`is_raw_1khz=True`)**: Columns `time, q1..q6, current1..current6` (or `tau1..tau6`). Automatically runs 6 Hz 4th-order zero-phase Butterworth filtering, central-difference differentiation, Table III gain/gear conversion, and 10x downsampling.
2. **Preprocessed 100 Hz log (`is_raw_1khz=False`)**: Columns `time, q1..q6, dq1..dq6, ddq1..ddq6, tau1..tau6`.
