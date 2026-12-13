"""End-to-End Integration & Cross-Mode Compatibility Tests for Robot_ID_Benchmark_Web."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd

WEB_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = WEB_ROOT.parent
for _p in (str(WORKSPACE_ROOT), str(WEB_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.exporter import (
    archive_benchmark_results,
    build_global_leaderboard_df,
    build_predictions_export_df,
)
from core.registry import AlgorithmRegistry
from core.robot_config import RobotConfig, load_all_builtin_robot_configs
from core.validator import load_and_validate_csv, parse_and_validate_dataframe
from ui.state_manager import ensure_builtin_standard_csv_cache


def test_robot_configs_and_bidirectional_torque_current_conversion(tmp_path: Path) -> None:
    """Verify all built-in YAML configs load cleanly and current <-> torque inversion is exact."""
    cfgs = load_all_builtin_robot_configs(WEB_ROOT / "configs")
    assert {"foxbot_a05_2", "ur5_standard", "custom_lab_robot_6dof"}.issubset(set(cfgs.keys()))

    for rid, rcfg in cfgs.items():
        rng = np.random.default_rng(42)
        i_orig = rng.uniform(-3.5, 3.5, size=(50, rcfg.dof))
        tau_conv = rcfg.current_to_torque(i_orig)
        i_back = rcfg.torque_to_current(tau_conv)
        np.testing.assert_allclose(i_back, i_orig, rtol=1e-10, atol=1e-10)

        # Roundtrip YAML save & load (verifying inertia_origin_kgm2 key)
        saved = rcfg.save_file(tmp_path / f"{rid}.yaml")
        assert "inertia_origin_kgm2" in saved.read_text(encoding="utf-8")
        assert "inertia_ origin_kgm2" not in saved.read_text(encoding="utf-8")
        reloaded = RobotConfig.load_file(saved)
        assert reloaded.robot_id == rcfg.robot_id


def test_algorithm_discovery_and_default_han2020_variant() -> None:
    """Verify auto-discovery finds both Han 2020 and Ahmadieh 2023, and Han 2020 defaults to method_2_bpfc."""
    AlgorithmRegistry.discover_all(WORKSPACE_ROOT, WEB_ROOT)
    assert not AlgorithmRegistry.get_load_errors()
    ids = {cls.algo_id for cls in AlgorithmRegistry.list_algorithms()}
    assert "han_2020_iterative_dynamic" in ids
    assert "ahmadieh_2023_wls_mlp_static" in ids

    han_cls = AlgorithmRegistry.get("han_2020_iterative_dynamic")
    assert han_cls.get_default_params()["method_variant"] == "method_2_bpfc"


def test_dynamic_dataset_end_to_end_cross_mode_both_algorithms(tmp_path: Path) -> None:
    """Run BOTH Han 2020 (dynamic) and Ahmadieh 2023 (static WLS degrading safely to equal weights)
    side-by-side on Foxbot dynamic trajectory dataset without crashing, plus export verification.
    """
    AlgorithmRegistry.discover_all(WORKSPACE_ROOT, WEB_ROOT)
    cfgs = load_all_builtin_robot_configs(WEB_ROOT / "configs")
    foxbot = cfgs["foxbot_a05_2"]

    han_train_csv = (
        WORKSPACE_ROOT / "Han_2020_Dynamic_ID" / "data" / "synthetic" / "train_criterion3_5000pts.csv"
    )
    ds_full, rep = load_and_validate_csv(han_train_csv, foxbot)
    assert rep.is_valid and ds_full is not None
    # Use 600 train + 200 test points for fast integration test
    tr_ds = ds_full.subset(np.arange(0, 600), "_tr")
    te_ds = ds_full.subset(np.arange(600, 800), "_te")
    assert not tr_ds.has_repeated_pose_clusters

    han_algo = AlgorithmRegistry.get("han_2020_iterative_dynamic")()
    han_fit = han_algo.fit(tr_ds, foxbot, {"method_variant": "method_2_bpfc", "max_iter_l3": 10})
    han_pred = han_algo.predict(te_ds, foxbot)
    assert np.all(np.isfinite(han_pred.tau_pred))
    assert np.all(np.isfinite(han_pred.current_pred))
    assert han_pred.metrics_torque.mean_r2 > 0.90

    # Cross-mode: run Ahmadieh 2023 on dynamic data (no repeated pose_ids) -> WLS must safely fallback to equal weights!
    ahm_algo = AlgorithmRegistry.get("ahmadieh_2023_wls_mlp_static")()
    ahm_fit = ahm_algo.fit(
        tr_ds,
        foxbot,
        {
            "stage1_method": "WLS",
            "enable_stage2_mlp": True,
            "mlp_input_joints": "all",  # Verify configurable full-joint MLP input!
            "mlp_hidden_layers": "12-8",
            "lm_epochs": 30,
        },
    )
    assert ahm_fit.identified_params["mlp_input_joints_1based"] == [1, 2, 3, 4, 5, 6]
    assert any("等权重" in w for w in ahm_fit.warnings)
    ahm_pred = ahm_algo.predict(te_ds, foxbot)
    assert np.all(np.isfinite(ahm_pred.tau_pred))
    assert np.all(np.isfinite(ahm_pred.current_pred))

    runs = [
        {"run_label": "Han 2020 (BPFC)", "params": {}, "fit_summary": han_fit, "pred_result": han_pred},
        {"run_label": "Ahmadieh 2023", "params": {}, "fit_summary": ahm_fit, "pred_result": ahm_pred},
    ]
    df_lb = build_global_leaderboard_df(runs, domain="torque")
    assert len(df_lb) == 2
    df_exp = build_predictions_export_df(te_ds, runs)
    assert len(df_exp) == 200
    arc_dir = archive_benchmark_results(tmp_path, foxbot, tr_ds, te_ds, runs)
    assert (arc_dir / "benchmark_report.md").exists()
    assert (arc_dir / "predictions_and_residuals.csv").exists()


def test_static_ur5_dataset_both_algorithms_and_custom_robot() -> None:
    """Run BOTH Ahmadieh 2023 and Han 2020 (safely degrading on static zero-velocity data) on UR5 static dataset."""
    AlgorithmRegistry.discover_all(WORKSPACE_ROOT, WEB_ROOT)
    catalog = ensure_builtin_standard_csv_cache()
    cfgs = load_all_builtin_robot_configs(WEB_ROOT / "configs")
    ur5 = cfgs["ur5_standard"]

    ur5_csv = catalog["ur5_nottingham_static_real"]["train_csv"]
    ds_ur5, rep = load_and_validate_csv(ur5_csv, ur5)
    assert rep.is_valid and ds_ur5 is not None
    assert ds_ur5.data_mode == "static"
    assert ds_ur5.has_repeated_pose_clusters

    sub_ds = ds_ur5.subset(np.arange(0, min(800, ds_ur5.n_samples)))
    tr_ds, te_ds = sub_ds.split_train_test(train_ratio=0.75, seed=42)

    ahm_algo = AlgorithmRegistry.get("ahmadieh_2023_wls_mlp_static")()
    ahm_fit = ahm_algo.fit(
        tr_ds,
        ur5,
        {"stage1_method": "WLS", "mlp_input_joints": "2,3,4,5", "lm_epochs": 40},
    )
    assert ahm_fit.identified_params["mlp_input_joints_1based"] == [2, 3, 4, 5]
    ahm_pred = ahm_algo.predict(te_ds, ur5)
    assert ahm_pred.metrics_current.mean_rmse < 0.20

    # Cross-mode: feed static dataset into Han 2020 dynamic identifier -> friendly advisory, no crash!
    han_algo = AlgorithmRegistry.get("han_2020_iterative_dynamic")()
    han_fit = han_algo.fit(tr_ds, ur5, {"method_variant": "method_2_bpfc"})
    assert any("静态/零速数据" in w for w in han_fit.warnings)
    han_pred = han_algo.predict(te_ds, ur5)
    assert np.all(np.isfinite(han_pred.current_pred))


def test_streamlit_headless_apptest_smoke() -> None:
    """Headless smoke check of app.py using Streamlit's official AppTest harness."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(WEB_ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Streamlit app raised an exception on startup: {at.exception}"
