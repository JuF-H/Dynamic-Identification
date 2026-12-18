# External Experimental CSV Interface

Place real robot CSV logs in this directory and load them with `src.data_generator.load_csv_trajectory`.

## Standard Column Specification
- Required columns: `time, q1, q2, q3, q4, q5, q6, tau1, tau2, tau3, tau4, tau5, tau6` (SI units: `s`, `rad`, `Nm`).
- Optional columns: `dq1..dq6` (`rad/s`), `ddq1..ddq6` (`rad/s^2`). If omitted, `load_csv_trajectory` automatically applies frequency-domain Fourier filtering (`is_training=True`) or central differencing (`is_training=False`).
