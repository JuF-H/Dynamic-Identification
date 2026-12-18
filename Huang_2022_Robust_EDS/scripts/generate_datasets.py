"""
Generate and cache high-fidelity synthetic benchmark datasets for Horizontal Base (Case 1, 3, 4)
and Tilted Base (Case 2), plus export an external CSV template & format specification.
"""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_generator import (
    ProcessedTrajectoryGroup,
    REAL_HORIZONTAL_FLOOR_GRAVITY_DIR,
    generate_case2_tilted_constant_vel_validation,
    generate_excitation_and_validation_suite,
)
from src.regressor_eds_bds import build_base_reduction
from src.robot_kinematics import (
    GRAVITY_DIR_HORIZONTAL,
    GRAVITY_DIR_TILTED,
    build_hsr_br609_config,
)


def _pack_groups(groups: list[ProcessedTrajectoryGroup], include_raw_cycles: bool) -> dict[str, np.ndarray]:
    packed = {
        "t": groups[0].t,
        "q_clean": np.stack([g.q_clean for g in groups], axis=0),
        "dq_clean": np.stack([g.dq_clean for g in groups], axis=0),
        "ddq_clean": np.stack([g.ddq_clean for g in groups], axis=0),
        "q_recon": np.stack([g.q_recon for g in groups], axis=0),
        "dq_recon": np.stack([g.dq_recon for g in groups], axis=0),
        "ddq_recon": np.stack([g.ddq_recon for g in groups], axis=0),
        "tau_used": np.stack([g.tau_used for g in groups], axis=0),
    }
    if include_raw_cycles and groups[0].tau_raw_cycles is not None:
        packed["tau_raw_cycles"] = np.stack([g.tau_raw_cycles for g in groups], axis=0).astype(np.float32)
    return packed


def unpack_groups(npz_data: np.lib.npyio.NpzFile, prefix: str) -> list[ProcessedTrajectoryGroup]:
    t = npz_data[f"{prefix}_t"]
    q_clean = npz_data[f"{prefix}_q_clean"]
    dq_clean = npz_data[f"{prefix}_dq_clean"]
    ddq_clean = npz_data[f"{prefix}_ddq_clean"]
    q_recon = npz_data[f"{prefix}_q_recon"]
    dq_recon = npz_data[f"{prefix}_dq_recon"]
    ddq_recon = npz_data[f"{prefix}_ddq_recon"]
    tau_used = npz_data[f"{prefix}_tau_used"]
    has_raw = f"{prefix}_tau_raw_cycles" in npz_data

    groups: list[ProcessedTrajectoryGroup] = []
    for idx in range(q_clean.shape[0]):
        groups.append(
            ProcessedTrajectoryGroup(
                t=t,
                q_clean=q_clean[idx],
                dq_clean=dq_clean[idx],
                ddq_clean=ddq_clean[idx],
                q_recon=q_recon[idx],
                dq_recon=dq_recon[idx],
                ddq_recon=ddq_recon[idx],
                tau_used=tau_used[idx],
                tau_raw_cycles=npz_data[f"{prefix}_tau_raw_cycles"][idx].astype(float) if has_raw else None,
                q_raw_cycles=None,
            )
        )
    return groups


def generate_all_datasets(force: bool = False) -> tuple[Path, Path]:
    syn_dir = PROJECT_ROOT / "data" / "synthetic"
    csv_dir = PROJECT_ROOT / "data" / "external_csv"
    syn_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)

    horiz_path = syn_dir / "horizontal_suite.npz"
    tilted_path = syn_dir / "tilted_suite.npz"

    if not force and horiz_path.exists() and tilted_path.exists():
        print(f"[Dataset] Using cached datasets in {syn_dir}")
        return horiz_path, tilted_path

    cfg = build_hsr_br609_config()
    eds_red = build_base_reduction(cfg, mode="EDS", selection_strategy="pivoted_within_link")

    print("[Dataset] Designing 6 Fourier excitation trajectories & generating Horizontal suite...")
    train_h, val_h, exc_specs, val_specs = generate_excitation_and_validation_suite(
        cfg,
        eds_red,
        gravity_dir=REAL_HORIZONTAL_FLOOR_GRAVITY_DIR,
        dt=0.001,
        period_tf=6.0,
        n_cycles=10,
        include_unmodeled=True,
        seed=2022,
    )

    payload_h: dict[str, np.ndarray] = {}
    for k, v in _pack_groups(train_h, include_raw_cycles=True).items():
        payload_h[f"train_{k}"] = v
    for k, v in _pack_groups(val_h, include_raw_cycles=False).items():
        payload_h[f"val_{k}"] = v
    np.savez_compressed(horiz_path, **payload_h)
    print(f"[Dataset] Saved horizontal suite -> {horiz_path}")

    print("[Dataset] Generating Tilted-Base suite [-0.2200, 0, -0.9755]^T g...")
    train_t, _, _, _ = generate_excitation_and_validation_suite(
        cfg,
        eds_red,
        gravity_dir=GRAVITY_DIR_TILTED,
        dt=0.001,
        period_tf=6.0,
        n_cycles=10,
        include_unmodeled=True,
        seed=2024,
        excitation_specs=exc_specs,
        validation_specs=val_specs,
    )
    t_c2, grp_c2, sl_c2 = generate_case2_tilted_constant_vel_validation(
        cfg, gravity_dir_tilted=GRAVITY_DIR_TILTED, dt=0.005, seed=2026
    )

    payload_t: dict[str, np.ndarray] = {}
    for k, v in _pack_groups(train_t, include_raw_cycles=False).items():
        payload_t[f"train_{k}"] = v
    for k, v in _pack_groups([grp_c2], include_raw_cycles=False).items():
        payload_t[f"c2val_{k}"] = v
    payload_t["c2_slice"] = np.array([sl_c2.start, sl_c2.stop], dtype=int)
    np.savez_compressed(tilted_path, **payload_t)
    print(f"[Dataset] Saved tilted suite -> {tilted_path}")

    # Export a standard external CSV sample & format guide
    vt1 = val_h[0]
    header = ",".join(
        ["time"]
        + [f"q{i}" for i in range(1, 7)]
        + [f"dq{i}" for i in range(1, 7)]
        + [f"ddq{i}" for i in range(1, 7)]
        + [f"tau{i}" for i in range(1, 7)]
    )
    sample_mat = np.column_stack(
        [vt1.t[:500], vt1.q_recon[:500], vt1.dq_recon[:500], vt1.ddq_recon[:500], vt1.tau_used[:500]]
    )
    np.savetxt(
        csv_dir / "vt1_sample_template.csv",
        sample_mat,
        delimiter=",",
        header=header,
        comments="",
        fmt="%.8f",
    )
    readme_csv = (
        "# External Experimental CSV Interface\n\n"
        "Place real robot CSV logs in this directory and load them with `src.data_generator.load_csv_trajectory`.\n\n"
        "## Standard Column Specification\n"
        "- Required columns: `time, q1, q2, q3, q4, q5, q6, tau1, tau2, tau3, tau4, tau5, tau6` (SI units: `s`, `rad`, `Nm`).\n"
        "- Optional columns: `dq1..dq6` (`rad/s`), `ddq1..ddq6` (`rad/s^2`). If omitted, `load_csv_trajectory` automatically "
        "applies frequency-domain Fourier filtering (`is_training=True`) or central differencing (`is_training=False`).\n"
    )
    (csv_dir / "README_CSV_FORMAT.md").write_text(readme_csv, encoding="utf-8")

    return horiz_path, tilted_path


if __name__ == "__main__":
    generate_all_datasets(force=True)
