"""Page 1: Data Import, Automatic Standard Validation, Preprocessing Pipeline, and Waveform Explorer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from core.data_models import StandardRobotDataset
from core.validator import ValidationReport, load_and_validate_csv, parse_and_validate_dataframe
from .state_manager import DATA_CACHE_DIR, get_active_robot_config


def _render_validation_card(report: ValidationReport) -> None:
    st.markdown("#### 📋 数据标准校验诊断报告")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("校验状态", "✅ 通过" if report.is_valid else "❌ 失败")
    c2.metric("检测自由度 (DoF)", f"{report.detected_dof}")
    c3.metric("有效样本行数", f"{report.n_samples:,}")
    c4.metric("估计采样率", f"{report.estimated_fs_hz:.1f} Hz")
    c5.metric("原生观测域", report.native_domain.upper())

    for err in report.errors:
        st.error(f"错误: {err}")
    for warn in report.warnings:
        st.info(f"提示: {warn}")


def _plot_dataset_waveforms(dataset: StandardRobotDataset) -> None:
    st.markdown("#### 📈 关节轨迹与观测力矩/电流波形预览")
    col_sig, col_j, col_max = st.columns([2, 2, 2])
    with col_sig:
        sig_choice = st.selectbox(
            "选择预览物理信号",
            options=[
                ("q", "关节位置 q (rad)"),
                ("dq", "关节速度 dq (rad/s)"),
                ("ddq", "关节加速度 ddq (rad/s²)"),
                ("tau", "关节力矩 τ (N·m)"),
                ("current", "电机电流 i (A)"),
            ],
            format_func=lambda x: x[1],
            key="preview_sig_choice",
        )[0]
    with col_j:
        view_mode = st.selectbox(
            "展示布局",
            options=["all_grid", "single_overlay"],
            format_func=lambda k: "分关节多子图网格" if k == "all_grid" else "多关节单图叠加",
            key="preview_layout_mode",
        )
    with col_max:
        max_pts = st.slider(
            "预览最大采样点数 (自动抽稀加速渲染)",
            min_value=500,
            max_value=max(1000, min(20000, dataset.n_samples)),
            value=min(4000, max(500, dataset.n_samples)),
            step=500,
        )

    arr = getattr(dataset, sig_choice)
    step = max(1, dataset.n_samples // max_pts)
    x_axis = (
        np.arange(dataset.n_samples)[::step]
        if dataset.data_mode == "static"
        else dataset.time[::step]
    )
    x_title = "Sample Index (Static Waypoints)" if dataset.data_mode == "static" else "Time (s)"
    arr_sub = arr[::step]

    dof = dataset.dof
    if view_mode == "single_overlay":
        fig = go.Figure()
        for j in range(dof):
            fig.add_trace(
                go.Scatter(
                    x=x_axis,
                    y=arr_sub[:, j],
                    mode="lines",
                    name=f"Joint {j+1}",
                )
            )
        fig.update_layout(
            height=420,
            xaxis_title=x_title,
            yaxis_title=sig_choice,
            margin=dict(l=40, r=20, t=30, b=40),
            hovermode="x unified",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        n_cols = 2 if dof >= 2 else 1
        n_rows = (dof + n_cols - 1) // n_cols
        fig = make_subplots(
            rows=n_rows,
            cols=n_cols,
            subplot_titles=[f"Joint {j+1}" for j in range(dof)],
            shared_xaxes=True,
            vertical_spacing=0.08,
        )
        for j in range(dof):
            r = j // n_cols + 1
            c = j % n_cols + 1
            fig.add_trace(
                go.Scatter(
                    x=x_axis,
                    y=arr_sub[:, j],
                    mode="lines",
                    name=f"J{j+1}",
                    showlegend=False,
                ),
                row=r,
                col=c,
            )
        fig.update_layout(
            height=220 * n_rows,
            margin=dict(l=40, r=20, t=40, b=40),
        )
        fig.update_xaxes(title_text=x_title, row=n_rows)
        st.plotly_chart(fig, use_container_width=True)


def render_page_data_import() -> None:
    st.subheader("1️⃣ 数据导入、合规校验与一键预处理")
    robot_cfg = get_active_robot_config()

    source_tab_builtin, source_tab_upload = st.tabs(
        ["📦 加载工作空间内置基准数据集", "📤 上传实验室标准 CSV 数据"]
    )

    with source_tab_builtin:
        catalog = st.session_state.builtin_catalog
        if not catalog:
            st.warning("未检测到内置基准数据集，请切换到『上传实验室标准 CSV 数据』。")
        else:
            keys = list(catalog.keys())
            sel_key = st.selectbox(
                "选择内置复现论文数据集",
                options=keys,
                format_func=lambda k: catalog[k]["title"],
            )
            entry = catalog[sel_key]
            rec_rid = entry["recommended_robot_id"]

            col_b1, col_b2 = st.columns([2, 2])
            with col_b1:
                auto_switch_robot = st.checkbox(
                    f"自动同步切换匹配机器人配置 (`{rec_rid}`)",
                    value=True,
                )
            with col_b2:
                split_ratio = st.slider(
                    "无独立测试集时的 Train 划分比例",
                    min_value=0.50,
                    max_value=0.90,
                    value=0.75,
                    step=0.05,
                    disabled=(entry["test_csv"] is not None),
                )

            if st.button("🚀 加载选中内置数据集", type="primary"):
                if auto_switch_robot and rec_rid in st.session_state.robot_configs:
                    st.session_state.active_robot_id = rec_rid
                    robot_cfg = get_active_robot_config()

                pmode = entry.get("preprocess_mode", "auto")
                ds_fac = entry.get("downsample_factor", 1)
                ds_main, rep = load_and_validate_csv(
                    entry["train_csv"],
                    robot_cfg,
                    preprocess_mode=pmode,
                    downsample_factor=ds_fac,
                )
                if ds_main is not None:
                    if entry["test_csv"] is not None:
                        ds_val, _ = load_and_validate_csv(entry["test_csv"], robot_cfg)
                        st.session_state.train_dataset = ds_main
                        st.session_state.test_dataset = ds_val
                    else:
                        tr_sub, te_sub = ds_main.split_train_test(train_ratio=split_ratio, seed=42)
                        st.session_state.train_dataset = tr_sub
                        st.session_state.test_dataset = te_sub
                    st.session_state.validation_report = rep
                    st.session_state.benchmark_runs = []
                    st.success(
                        f"已成功加载 `{entry['title']}`！训练集: {st.session_state.train_dataset.n_samples} 点，"
                        f"测试集: {st.session_state.test_dataset.n_samples} 点。"
                    )
                else:
                    st.session_state.validation_report = rep

    with source_tab_upload:
        st.caption(
            "遵循 `DATA_INTERFACE_STANDARD.md`：UTF-8 CSV，必填 `q1..qn` 与 `tau1..taun`（或 `i1..in`），物理单位严格为 `rad, rad/s, rad/s², N·m, A`。"
        )
        c_up1, c_up2 = st.columns(2)
        with c_up1:
            up_train = st.file_uploader("上传主数据集 / 训练集 CSV (必选)", type=["csv"], key="up_train_csv")
        with c_up2:
            up_test = st.file_uploader(
                "上传独立测试/验证集 CSV (可选，留空则按比例自动切分)",
                type=["csv"],
                key="up_test_csv",
            )

        st.markdown("##### ⚙️ 预处理流水线模式选择")
        p_col1, p_col2, p_col3 = st.columns(3)
        with p_col1:
            prep_choice = st.radio(
                "预处理策略",
                options=["auto", "dynamic_filter", "static_extract"],
                format_func=lambda m: {
                    "auto": "🤖 自动识别 (原样加载已预处理数据 / 自动补全)",
                    "dynamic_filter": "🌊 动态零相位 Butterworth 滤波求导 + 降采样",
                    "static_extract": "⏸️ 静态稳态驻留样本提取 + 姿态聚类",
                }[m],
            )
        with p_col2:
            if prep_choice == "dynamic_filter":
                f_order = st.number_input("Butterworth 滤波器阶数", min_value=2, max_value=8, value=4, step=1)
                f_cutoff = st.number_input("低通截止频率 (Hz)", min_value=0.5, max_value=200.0, value=6.0, step=0.5)
                f_ds = st.number_input("降采样倍率 (如 1000Hz->100Hz 填 10)", min_value=1, max_value=100, value=10, step=1)
                s_vtol, s_atol, s_kwin = 1e-3, 1e-2, 10
            elif prep_choice == "static_extract":
                s_vtol = st.number_input("静态速度阈值 |dq| <= (rad/s)", min_value=1e-6, max_value=0.5, value=1e-3, format="%.5f")
                s_atol = st.number_input("静态加速度阈值 |ddq| <= (rad/s²)", min_value=1e-5, max_value=1.0, value=1e-2, format="%.4f")
                s_kwin = st.number_input("每路点提取稳态样本数", min_value=1, max_value=200, value=10, step=1)
                f_order, f_cutoff, f_ds = 4, 6.0, 1
            else:
                st.caption("自动校验 `dq/ddq` 与 `tau/i` 并按当前机器人配置执行双向物理换算。")
                f_order, f_cutoff, f_ds = 4, 6.0, 1
                s_vtol, s_atol, s_kwin = 1e-3, 1e-2, 10

        with p_col3:
            deg_conv = st.checkbox("输入关节角为角度制 (deg)，导入时自动转为弧度 (rad)", value=False)
            up_split = st.slider(
                "单文件 Train 划分比例",
                min_value=0.50,
                max_value=0.90,
                value=0.75,
                step=0.05,
                disabled=(up_test is not None),
            )
            cache_to_disk = st.checkbox("将处理后的标准 CSV 缓存至 data_cache/", value=True)

        if st.button("✅ 校验并导入上传的 CSV 数据", type="primary", disabled=(up_train is None)):
            try:
                df_tr = pd.read_csv(up_train)
                ds_tr, rep_tr = parse_and_validate_dataframe(
                    df_tr,
                    robot_config=robot_cfg,
                    dataset_name=Path(up_train.name).stem,
                    preprocess_mode=prep_choice,
                    convert_deg_to_rad=deg_conv,
                    filter_cutoff_hz=float(f_cutoff),
                    filter_order=int(f_order),
                    downsample_factor=int(f_ds),
                    static_vel_tol=float(s_vtol),
                    static_acc_tol=float(s_atol),
                    static_samples_per_pose=int(s_kwin),
                )
                st.session_state.validation_report = rep_tr
                if ds_tr is not None:
                    if cache_to_disk:
                        ds_tr.save_csv(DATA_CACHE_DIR / f"{ds_tr.dataset_name}_standardized.csv")
                    if up_test is not None:
                        df_te = pd.read_csv(up_test)
                        ds_te, rep_te = parse_and_validate_dataframe(
                            df_te,
                            robot_config=robot_cfg,
                            dataset_name=Path(up_test.name).stem,
                            preprocess_mode=prep_choice,
                            convert_deg_to_rad=deg_conv,
                            filter_cutoff_hz=float(f_cutoff),
                            filter_order=int(f_order),
                            downsample_factor=int(f_ds),
                            static_vel_tol=float(s_vtol),
                            static_acc_tol=float(s_atol),
                            static_samples_per_pose=int(s_kwin),
                        )
                        if ds_te is None:
                            st.error(f"测试集校验失败: {rep_te.errors}")
                        else:
                            st.session_state.train_dataset = ds_tr
                            st.session_state.test_dataset = ds_te
                            st.session_state.benchmark_runs = []
                            st.success("已成功导入独立的训练集与测试集！")
                    else:
                        tr_s, te_s = ds_tr.split_train_test(train_ratio=up_split, seed=42)
                        st.session_state.train_dataset = tr_s
                        st.session_state.test_dataset = te_s
                        st.session_state.benchmark_runs = []
                        st.success(
                            f"已导入并按 {int(up_split*100)}%/{int((1-up_split)*100)}% 切分为训练集 ({tr_s.n_samples}点) 与测试集 ({te_s.n_samples}点)！"
                        )
            except Exception as exc:
                st.error(f"导入或预处理过程中发生错误: {exc}")

    st.divider()
    rep_curr = st.session_state.validation_report
    if rep_curr is not None:
        _render_validation_card(rep_curr)

    ds_active: StandardRobotDataset | None = st.session_state.train_dataset
    if ds_active is not None:
        with st.expander("🔍 查看标准化数据集前 100 行表格明细 (含自动补全的力矩 τ 与电流 i)", expanded=False):
            st.dataframe(ds_active.to_dataframe().head(100), use_container_width=True)
        _plot_dataset_waveforms(ds_active)
