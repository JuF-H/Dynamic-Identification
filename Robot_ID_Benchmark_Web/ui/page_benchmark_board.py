"""Page 3: Multi-Algorithm Benchmark Execution, Quantitative Leaderboard, Interactive Plotly Comparison, and Export."""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from core.data_models import StandardRobotDataset
from core.exporter import (
    archive_benchmark_results,
    build_global_leaderboard_df,
    build_markdown_report,
    build_per_joint_comparison_df,
    build_predictions_export_df,
)
from core.registry import AlgorithmRegistry
from .state_manager import RESULTS_DIR, get_active_robot_config

ALGO_PALETTE = [
    "#E63946",
    "#1D3557",
    "#2A9D8F",
    "#F4A261",
    "#7B2CBF",
    "#D90429",
    "#0077B6",
]


def _render_cross_mode_precheck_banners(
    train_ds: StandardRobotDataset,
    enabled_queue: List[Dict[str, Any]],
) -> None:
    """Display friendly cross-mode compatibility advisories before and after execution."""
    robot_cfg = get_active_robot_config()
    notes: List[str] = []
    for item in enabled_queue:
        algo_cls = AlgorithmRegistry.get(item["algo_id"])
        inst = algo_cls()
        notes.extend(inst.check_dataset_compatibility(train_ds, robot_cfg))
        if (
            item["algo_id"] == "han_2020_iterative_dynamic"
            and item["params"].get("method_variant") == "method_4"
        ):
            notes.append(
                f"[{item['run_label']}] 当前选中了 `method_4`（全步内环 LMI-SDP），单次运行预计需要 35~90 秒，请耐心等待进度条完成。"
            )
    if notes:
        with st.expander("💡 跨模式运行与配置兼容性友好提示", expanded=True):
            for n_txt in dict.fromkeys(notes):
                st.info(n_txt)


def _plot_overlay_predictions(
    test_ds: StandardRobotDataset,
    runs: List[Dict[str, Any]],
    domain: str,
) -> None:
    unit = "N·m" if domain == "torque" else "A"
    y_true = test_ds.tau if domain == "torque" else test_ds.current
    dof = test_ds.dof

    c1, c2, c3 = st.columns([2, 2, 2])
    with c1:
        joint_sel = st.selectbox(
            "选择查看模式 / 关节",
            options=["all_grid"] + [j for j in range(dof)],
            format_func=lambda v: "全部关节网格总览 (All Joints Grid)" if v == "all_grid" else f"单关节精细排查 — Joint {v+1}",
            key="overlay_joint_sel",
        )
    with c2:
        x_mode = st.selectbox(
            "横轴坐标",
            options=["time", "index"],
            index=1 if test_ds.data_mode == "static" else 0,
            format_func=lambda m: "时间 Time (s)" if m == "time" else "样本序号 Sample Index",
            key="overlay_x_mode",
        )
    with c3:
        max_pts = st.slider(
            "绘图抽稀上限点数 (框选局部可任意缩放细节)",
            min_value=500,
            max_value=max(1000, min(20000, test_ds.n_samples)),
            value=min(5000, max(500, test_ds.n_samples)),
            step=500,
            key="overlay_max_pts",
        )

    step = max(1, test_ds.n_samples // max_pts)
    x_arr = test_ds.time[::step] if x_mode == "time" else np.arange(test_ds.n_samples)[::step]
    x_label = "Time (s)" if x_mode == "time" else "Sample Index"

    if joint_sel != "all_grid":
        j = int(joint_sel)
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            row_heights=[0.62, 0.38],
            vertical_spacing=0.07,
            subplot_titles=[
                f"Joint {j+1}: 实测真实值 vs. 各算法预测曲线 ({unit})",
                f"Joint {j+1}: 各算法预测残差 e = y_meas - y_pred ({unit})",
            ],
        )
        fig.add_trace(
            go.Scatter(
                x=x_arr,
                y=y_true[::step, j],
                mode="lines",
                name="Measured Ground Truth",
                line=dict(color="#222222", width=2.2),
            ),
            row=1,
            col=1,
        )
        for r_idx, item in enumerate(runs):
            color = ALGO_PALETTE[r_idx % len(ALGO_PALETTE)]
            pred = item["pred_result"]
            yp = pred.tau_pred if domain == "torque" else pred.current_pred
            yr = pred.tau_residual if domain == "torque" else pred.current_residual
            fig.add_trace(
                go.Scatter(
                    x=x_arr,
                    y=yp[::step, j],
                    mode="lines",
                    name=item["run_label"],
                    line=dict(color=color, width=1.6, dash="solid"),
                    legendgroup=f"grp_{r_idx}",
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=x_arr,
                    y=yr[::step, j],
                    mode="lines",
                    name=f"{item['run_label']} (Residual)",
                    line=dict(color=color, width=1.3),
                    legendgroup=f"grp_{r_idx}",
                    showlegend=False,
                ),
                row=2,
                col=1,
            )

        fig.update_layout(
            height=640,
            hovermode="x unified",
            margin=dict(l=50, r=20, t=45, b=45),
            legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="left", x=0.0),
        )
        fig.update_yaxes(title_text=f"Signal ({unit})", row=1, col=1)
        fig.update_yaxes(title_text=f"Residual ({unit})", row=2, col=1)
        fig.update_xaxes(title_text=x_label, row=2, col=1)
        st.plotly_chart(fig, use_container_width=True)
    else:
        n_cols = 2 if dof >= 2 else 1
        n_rows = (dof + n_cols - 1) // n_cols
        fig = make_subplots(
            rows=n_rows,
            cols=n_cols,
            shared_xaxes=True,
            subplot_titles=[f"Joint {j+1} ({unit})" for j in range(dof)],
            vertical_spacing=0.08,
        )
        for j in range(dof):
            r = j // n_cols + 1
            c = j % n_cols + 1
            fig.add_trace(
                go.Scatter(
                    x=x_arr,
                    y=y_true[::step, j],
                    mode="lines",
                    name="Measured",
                    line=dict(color="#222222", width=1.8),
                    legendgroup="gt",
                    showlegend=(j == 0),
                ),
                row=r,
                col=c,
            )
            for r_idx, item in enumerate(runs):
                color = ALGO_PALETTE[r_idx % len(ALGO_PALETTE)]
                pred = item["pred_result"]
                yp = pred.tau_pred if domain == "torque" else pred.current_pred
                fig.add_trace(
                    go.Scatter(
                        x=x_arr,
                        y=yp[::step, j],
                        mode="lines",
                        name=item["run_label"],
                        line=dict(color=color, width=1.3),
                        legendgroup=f"alg_{r_idx}",
                        showlegend=(j == 0),
                    ),
                    row=r,
                    col=c,
                )
        fig.update_layout(
            height=250 * n_rows,
            margin=dict(l=45, r=20, t=55, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0.0),
        )
        fig.update_xaxes(title_text=x_label, row=n_rows)
        st.plotly_chart(fig, use_container_width=True)


def _plot_residual_comparison(
    test_ds: StandardRobotDataset,
    runs: List[Dict[str, Any]],
    domain: str,
) -> None:
    unit = "N·m" if domain == "torque" else "A"
    dof = test_ds.dof

    n_cols = 2 if dof >= 2 else 1
    n_rows = (dof + n_cols - 1) // n_cols
    step = max(1, test_ds.n_samples // 4000)
    x_arr = test_ds.time[::step] if test_ds.data_mode == "dynamic" else np.arange(test_ds.n_samples)[::step]

    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        shared_xaxes=True,
        subplot_titles=[f"Joint {j+1} Residual ({unit})" for j in range(dof)],
        vertical_spacing=0.08,
    )
    for j in range(dof):
        r = j // n_cols + 1
        c = j % n_cols + 1
        for r_idx, item in enumerate(runs):
            color = ALGO_PALETTE[r_idx % len(ALGO_PALETTE)]
            pred = item["pred_result"]
            yr = pred.tau_residual if domain == "torque" else pred.current_residual
            fig.add_trace(
                go.Scatter(
                    x=x_arr,
                    y=yr[::step, j],
                    mode="lines",
                    name=item["run_label"],
                    line=dict(color=color, width=1.2),
                    legendgroup=f"res_{r_idx}",
                    showlegend=(j == 0),
                ),
                row=r,
                col=c,
            )
    fig.update_layout(
        height=240 * n_rows,
        margin=dict(l=45, r=20, t=55, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0.0),
    )
    st.plotly_chart(fig, use_container_width=True)


def _plot_joint_metric_bars(
    dof: int,
    runs: List[Dict[str, Any]],
    domain: str,
) -> None:
    unit = "N·m" if domain == "torque" else "A"
    joints_lbl = [f"Joint {j+1}" for j in range(dof)]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=[f"各关节 RMSE 对比 ({unit})", f"各关节最大绝对误差 Max Error 对比 ({unit})"],
    )
    for r_idx, item in enumerate(runs):
        color = ALGO_PALETTE[r_idx % len(ALGO_PALETTE)]
        m = item["pred_result"].metrics_torque if domain == "torque" else item["pred_result"].metrics_current
        fig.add_trace(
            go.Bar(
                x=joints_lbl,
                y=m.rmse_per_joint,
                name=item["run_label"],
                marker_color=color,
                legendgroup=f"bar_{r_idx}",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Bar(
                x=joints_lbl,
                y=m.max_abs_err_per_joint,
                name=item["run_label"],
                marker_color=color,
                legendgroup=f"bar_{r_idx}",
                showlegend=False,
            ),
            row=1,
            col=2,
        )
    fig.update_layout(
        barmode="group",
        height=420,
        margin=dict(l=45, r=20, t=55, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="left", x=0.0),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_page_benchmark_board() -> None:
    st.subheader("3️⃣ 多算法同台运行与交互式对比看板")

    robot_cfg = get_active_robot_config()
    train_ds: StandardRobotDataset | None = st.session_state.train_dataset
    test_ds: StandardRobotDataset | None = st.session_state.test_dataset

    if train_ds is None or test_ds is None:
        st.warning("当前尚未加载有效数据集，请先前往『1️⃣ 数据导入与预处理』加载或上传 CSV 数据。")
        return

    if train_ds.dof != robot_cfg.dof:
        st.error(
            f"当前数据集自由度 (dof={train_ds.dof}) 与选中的机器人配置 `{robot_cfg.robot_name}` (dof={robot_cfg.dof}) 不匹配！请切换匹配的机器人配置或重新导入数据。"
        )
        return

    enabled_queue = [item for item in st.session_state.algo_queue if item.get("enabled", True)]
    if not enabled_queue:
        st.warning("当前没有勾选任何待对比算法，请前往『2️⃣ 机器人与算法配置』勾选至少一个算法。")
        return

    _render_cross_mode_precheck_banners(train_ds, enabled_queue)

    ctrl_c1, ctrl_c2, ctrl_c3 = st.columns([2, 2, 2])
    with ctrl_c1:
        eval_split = st.selectbox(
            "选择评估与可视化目标数据集",
            options=["test", "train"],
            format_func=lambda s: f"测试/验证集 ({test_ds.dataset_name}, {test_ds.n_samples}点)"
            if s == "test"
            else f"训练集回代评估 ({train_ds.dataset_name}, {train_ds.n_samples}点)",
        )
    with ctrl_c2:
        auto_archive = st.checkbox("运行完成后自动归档结果至 results/", value=True)
    with ctrl_c3:
        st.write("")
        run_clicked = st.button(
            f"🚀 一键运行全部勾选算法 ({len(enabled_queue)} 个)",
            type="primary",
            use_container_width=True,
        )

    target_eval_ds = test_ds if eval_split == "test" else train_ds

    if run_clicked:
        executed_runs: List[Dict[str, Any]] = []
        prog = st.progress(0.0, text="正在准备多算法辨识任务...")

        for idx, q_item in enumerate(enabled_queue):
            label = q_item["run_label"]
            algo_cls = AlgorithmRegistry.get(q_item["algo_id"])
            prog.progress(
                idx / len(enabled_queue),
                text=f"正在运行 [{idx+1}/{len(enabled_queue)}]: {label} ...",
            )
            try:
                algo_inst = algo_cls()
                fit_summary = algo_inst.fit(
                    train_data=train_ds,
                    robot_config=robot_cfg,
                    algo_params=q_item["params"],
                )
                pred_res = algo_inst.predict(
                    test_data=target_eval_ds,
                    robot_config=robot_cfg,
                )
                executed_runs.append(
                    {
                        "run_label": label,
                        "algo_id": q_item["algo_id"],
                        "params": dict(q_item["params"]),
                        "instance": algo_inst,
                        "fit_summary": fit_summary,
                        "pred_result": pred_res,
                    }
                )
            except Exception as exc:
                st.error(f"算法 `{label}` 执行出错（已隔离，不影响其余算法对比）: {exc}")

        prog.progress(1.0, text="全部勾选算法运行完毕！")
        st.session_state.benchmark_runs = executed_runs
        st.session_state.last_eval_split = eval_split

        if executed_runs and auto_archive:
            arc_dir = archive_benchmark_results(
                RESULTS_DIR, robot_cfg, train_ds, target_eval_ds, executed_runs
            )
            st.session_state.last_archive_dir = str(arc_dir)

    runs: List[Dict[str, Any]] = st.session_state.benchmark_runs
    if not runs:
        st.info("点击上方 **『🚀 一键运行全部勾选算法』** 即可生成定量排行榜与 Plotly 交互叠加看板。")
        return

    # Re-predict fast if user toggled between Test set and Train set dropdown after fitting
    if st.session_state.get("last_eval_split") != eval_split:
        for item in runs:
            item["pred_result"] = item["instance"].predict(target_eval_ds, robot_cfg)
        st.session_state.last_eval_split = eval_split

    st.divider()
    dom_col1, dom_col2 = st.columns([3, 3])
    with dom_col1:
        domain_choice = st.radio(
            "🔄 统一对比物理域切换（基于机器人驱动模型双向精确换算）",
            options=["torque", "current"],
            index=0 if target_eval_ds.native_domain != "current" else 1,
            horizontal=True,
            format_func=lambda d: "🔧 关节力矩域 τ (N·m)" if d == "torque" else "⚡ 电机电流域 i (A)",
        )
    with dom_col2:
        if st.session_state.last_archive_dir:
            st.success(f"📁 最新自动归档目录: `{st.session_state.last_archive_dir}`")

    # 1. Quantitative Global Leaderboard
    st.markdown("### 🏆 全局定量评估汇总表 (Global Quantitative Leaderboard)")
    df_global = build_global_leaderboard_df(runs, domain=domain_choice)
    st.dataframe(
        df_global.style.highlight_min(
            subset=["Mean RMSE", "Overall RMSE", "Mean MAE", "Max Abs Error", "Fit Time (s)"],
            color="#d8f3dc",
        ).highlight_max(subset=["Mean R²"], color="#d8f3dc"),
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("📊 展开查看分关节 (Joint 1 ~ Joint n) 详细指标对比表", expanded=False):
        m_tab1, m_tab2, m_tab3, m_tab4 = st.tabs(["分关节 RMSE", "分关节 MAE", "分关节 Max Error", "分关节 R²"])
        with m_tab1:
            st.dataframe(
                build_per_joint_comparison_df(runs, robot_cfg.dof, domain_choice, "rmse"),
                use_container_width=True,
                hide_index=True,
            )
        with m_tab2:
            st.dataframe(
                build_per_joint_comparison_df(runs, robot_cfg.dof, domain_choice, "mae"),
                use_container_width=True,
                hide_index=True,
            )
        with m_tab3:
            st.dataframe(
                build_per_joint_comparison_df(runs, robot_cfg.dof, domain_choice, "max_abs_err"),
                use_container_width=True,
                hide_index=True,
            )
        with m_tab4:
            st.dataframe(
                build_per_joint_comparison_df(runs, robot_cfg.dof, domain_choice, "r2"),
                use_container_width=True,
                hide_index=True,
            )

    # 2. Interactive Plotly Visualization Tabs
    st.markdown("### 📈 Plotly 交互式可视化对比看板")
    v_tab1, v_tab2, v_tab3, v_tab4 = st.tabs(
        [
            "🎯 真实值 vs. 多算法预测叠加图",
            "📉 残差序列对比图",
            "📊 分关节误差柱状图",
            "🔬 辨识参数与收敛诊断",
        ]
    )
    with v_tab1:
        _plot_overlay_predictions(target_eval_ds, runs, domain_choice)
    with v_tab2:
        _plot_residual_comparison(target_eval_ds, runs, domain_choice)
    with v_tab3:
        _plot_joint_metric_bars(robot_cfg.dof, runs, domain_choice)
    with v_tab4:
        for item in runs:
            fs = item["fit_summary"]
            with st.expander(f"🔎 {item['run_label']} — 辨识参数与收敛详情", expanded=True):
                if fs.warnings:
                    for w in fs.warnings:
                        st.info(w)
                st.markdown("**收敛与诊断信息**:")
                st.json(fs.convergence_info)
                id_p = fs.identified_params
                if "parameter_names" in id_p and "pi_mean" in id_p:
                    df_p = pd.DataFrame(
                        {
                            "Parameter": id_p["parameter_names"],
                            "Estimate": id_p["pi_mean"],
                            "Std_Error": id_p.get("pi_std", [None] * len(id_p["pi_mean"])),
                        }
                    )
                    st.markdown(f"**辨识摩擦幂指数 α**: `{np.round(id_p.get('alpha', []), 4).tolist()}`")
                    st.dataframe(df_p, use_container_width=True, height=260)
                else:
                    st.json(id_p)

    # 3. Export Center
    st.divider()
    st.markdown("### 💾 导出对比报告与预测序列 CSV")
    ex_c1, ex_c2, ex_c3 = st.columns(3)
    report_md_str = build_markdown_report(robot_cfg, train_ds, target_eval_ds, runs)
    pred_csv_bytes = build_predictions_export_df(target_eval_ds, runs).to_csv(
        index=False, float_format="%.7f"
    ).encode("utf-8")
    leader_csv_bytes = df_global.to_csv(index=False).encode("utf-8")

    with ex_c1:
        st.download_button(
            "📄 下载 Markdown 完整对比评估报告 (.md)",
            data=report_md_str.encode("utf-8"),
            file_name=f"benchmark_report_{robot_cfg.robot_id}.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with ex_c2:
        st.download_button(
            "📈 下载测试集真实值+各算法预测与残差 CSV (.csv)",
            data=pred_csv_bytes,
            file_name=f"predictions_comparison_{robot_cfg.robot_id}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with ex_c3:
        st.download_button(
            "📊 下载定量排行榜汇总表 (.csv)",
            data=leader_csv_bytes,
            file_name=f"leaderboard_{domain_choice}_{robot_cfg.robot_id}.csv",
            mime="text/csv",
            use_container_width=True,
        )
