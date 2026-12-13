"""Page 2: Interactive Robot DH / Drive Configuration Editor & Dynamic Algorithm Hyperparameter Queue."""

from __future__ import annotations

import copy
from typing import Any, Dict
import pandas as pd
import streamlit as st

from core.registry import AlgorithmRegistry
from core.robot_config import DHJointParam, DriveParameters, JointLimits, LinkInertialPrior, RobotConfig
from .state_manager import CONFIGS_DIR, get_active_robot_config


def _render_robot_config_editor() -> None:
    st.markdown("### 🤖 机器人运动学 (DH) 与机电转换参数配置")
    cfgs: Dict[str, RobotConfig] = st.session_state.robot_configs

    col_sel, col_new = st.columns([3, 2])
    with col_sel:
        rid_list = list(cfgs.keys())
        curr_idx = rid_list.index(st.session_state.active_robot_id) if st.session_state.active_robot_id in rid_list else 0
        chosen_rid = st.selectbox(
            "选择当前激活的机器人模型",
            options=rid_list,
            index=curr_idx,
            format_func=lambda rid: f"{cfgs[rid].robot_name} [{rid}] ({cfgs[rid].dof}-DoF, {cfgs[rid].dh_convention} DH)",
        )
        if chosen_rid != st.session_state.active_robot_id:
            st.session_state.active_robot_id = chosen_rid
            # Refresh tau <-> current conversion if dataset is loaded
            rcfg_new = cfgs[chosen_rid]
            if st.session_state.train_dataset is not None and st.session_state.train_dataset.dof == rcfg_new.dof:
                st.session_state.train_dataset = st.session_state.train_dataset.refresh_electromechanical_conversion(rcfg_new)
            if st.session_state.test_dataset is not None and st.session_state.test_dataset.dof == rcfg_new.dof:
                st.session_state.test_dataset = st.session_state.test_dataset.refresh_electromechanical_conversion(rcfg_new)
            st.rerun()

    with col_new:
        with st.popover("➕ 基于当前模板新建实验室机器人"):
            new_id = st.text_input("新机器人唯一 ID (英文/下划线)", value="my_lab_arm_6dof")
            new_name = st.text_input("新机器人显示名称", value="实验室自研 6 轴机械臂")
            new_dof = st.number_input("自由度 (DoF)", min_value=1, max_value=12, value=6, step=1)
            if st.button("创建并切换"):
                base_cfg = copy.deepcopy(get_active_robot_config())
                base_cfg.robot_id = new_id.strip()
                base_cfg.robot_name = new_name.strip()
                if int(new_dof) != base_cfg.dof:
                    nd = int(new_dof)
                    base_cfg.dof = nd
                    base_cfg.dh_parameters = [
                        DHJointParam(joint=j + 1, name=f"joint_{j+1}", alpha_rad=0.0, a_m=0.1, d_m=0.1)
                        for j in range(nd)
                    ]
                    base_cfg.drive_parameters = DriveParameters(
                        mode="linear_gain_gear",
                        motor_gain_nm_per_a=[1.0] * nd,
                        gear_ratio=[100.0] * nd,
                        k1_nm_per_a=[100.0] * nd,
                        k2_nm_per_a2=[0.0] * nd,
                        k0_nm=[0.0] * nd,
                    )
                    base_cfg.joint_limits = JointLimits(
                        q_min_rad=[-3.14] * nd,
                        q_max_rad=[3.14] * nd,
                        dq_max_rad_s=[3.14] * nd,
                        ddq_max_rad_s2=[10.0] * nd,
                    )
                    base_cfg.nominal_links = [LinkInertialPrior(link=j + 1, mass_kg=2.0) for j in range(nd)]
                st.session_state.robot_configs[base_cfg.robot_id] = base_cfg
                st.session_state.active_robot_id = base_cfg.robot_id
                base_cfg.save_file(CONFIGS_DIR / f"{base_cfg.robot_id}.yaml")
                st.rerun()

    rcfg = get_active_robot_config()

    m1, m2, m3, m4 = st.columns([2, 2, 2, 2])
    with m1:
        edited_name = st.text_input("机器人名称", value=rcfg.robot_name)
    with m2:
        edited_dh_conv = st.selectbox(
            "DH 坐标系约定",
            options=["modified", "standard"],
            index=0 if rcfg.dh_convention == "modified" else 1,
            format_func=lambda c: "Modified DH (Craig 约定)" if c == "modified" else "Standard DH (经典约定)",
        )
    with m3:
        edited_fs = st.number_input("原始采样频率 (Hz)", min_value=1.0, max_value=10000.0, value=float(rcfg.sampling_rate_hz), step=25.0)
    with m4:
        edited_drive_mode = st.selectbox(
            "电流-力矩转换模式",
            options=["linear_gain_gear", "quadratic_polynomial"],
            index=0 if rcfg.drive_parameters.mode == "linear_gain_gear" else 1,
            format_func=lambda m: "线性增益×减速比 (k1 = Kt·N)" if m == "linear_gain_gear" else "二次多项式 (k2·i²·sign(i) + k1·i + k0)",
        )

    st.markdown("#### (1) DH 参数、关节限位与标称连杆质量表（可直接双击单元格修改）")
    dh_rows = []
    for j in range(rcfg.dof):
        dhp = rcfg.dh_parameters[j]
        mass_j = rcfg.nominal_links[j].mass_kg if j < len(rcfg.nominal_links) else 0.0
        dh_rows.append(
            {
                "joint": dhp.joint,
                "name": dhp.name,
                "alpha_rad": float(dhp.alpha_rad),
                "a_m": float(dhp.a_m),
                "d_m": float(dhp.d_m),
                "theta_offset_rad": float(dhp.theta_offset_rad),
                "q_min_rad": float(rcfg.joint_limits.q_min_rad[j]),
                "q_max_rad": float(rcfg.joint_limits.q_max_rad[j]),
                "mass_kg": float(mass_j),
            }
        )
    df_dh_edit = st.data_editor(
        pd.DataFrame(dh_rows),
        disabled=["joint"],
        use_container_width=True,
        hide_index=True,
        key=f"dh_editor_{rcfg.robot_id}",
    )

    st.markdown("#### (2) 电机电流 ↔ 关节力矩转换系数表 $\\tau_j = k_{2,j} i_j^2 \\operatorname{sign}(i_j) + k_{1,j} i_j + k_{0,j}$")
    drive_rows = []
    dp = rcfg.drive_parameters
    for j in range(rcfg.dof):
        drive_rows.append(
            {
                "joint": j + 1,
                "motor_gain_nm_per_a": float(dp.motor_gain_nm_per_a[j]),
                "gear_ratio": float(dp.gear_ratio[j]),
                "k1_nm_per_a": float(dp.k1_nm_per_a[j]),
                "k2_nm_per_a2": float(dp.k2_nm_per_a2[j]),
                "k0_nm": float(dp.k0_nm[j]),
            }
        )
    df_drive_edit = st.data_editor(
        pd.DataFrame(drive_rows),
        disabled=["joint"],
        use_container_width=True,
        hide_index=True,
        key=f"drive_editor_{rcfg.robot_id}",
    )

    btn_c1, btn_c2 = st.columns([2, 3])
    with btn_c1:
        save_yaml = st.button("💾 应用修改并保存至 YAML 配置文件", type="primary")
    with btn_c2:
        st.caption(f"保存路径: `configs/{rcfg.robot_id}.yaml`（修改后自动同步更新当前加载数据集的电流/力矩换算）")

    if save_yaml:
        try:
            updated = copy.deepcopy(rcfg)
            updated.robot_name = edited_name
            updated.dh_convention = edited_dh_conv
            updated.sampling_rate_hz = float(edited_fs)

            for j in range(updated.dof):
                r_dh = df_dh_edit.iloc[j]
                updated.dh_parameters[j].name = str(r_dh["name"])
                updated.dh_parameters[j].alpha_rad = float(r_dh["alpha_rad"])
                updated.dh_parameters[j].a_m = float(r_dh["a_m"])
                updated.dh_parameters[j].d_m = float(r_dh["d_m"])
                updated.dh_parameters[j].theta_offset_rad = float(r_dh["theta_offset_rad"])
                updated.joint_limits.q_min_rad[j] = float(r_dh["q_min_rad"])
                updated.joint_limits.q_max_rad[j] = float(r_dh["q_max_rad"])
                if j < len(updated.nominal_links):
                    updated.nominal_links[j].mass_kg = float(r_dh["mass_kg"])

            updated.drive_parameters.mode = edited_drive_mode
            updated.drive_parameters.motor_gain_nm_per_a = [float(x) for x in df_drive_edit["motor_gain_nm_per_a"]]
            updated.drive_parameters.gear_ratio = [float(x) for x in df_drive_edit["gear_ratio"]]
            updated.drive_parameters.k1_nm_per_a = [float(x) for x in df_drive_edit["k1_nm_per_a"]]
            updated.drive_parameters.k2_nm_per_a2 = [float(x) for x in df_drive_edit["k2_nm_per_a2"]]
            updated.drive_parameters.k0_nm = [float(x) for x in df_drive_edit["k0_nm"]]
            if edited_drive_mode == "linear_gain_gear":
                updated.drive_parameters.sync_linear_k1_if_needed()

            updated.validate()
            out_path = updated.save_file(CONFIGS_DIR / f"{updated.robot_id}.yaml")
            st.session_state.robot_configs[updated.robot_id] = updated

            if st.session_state.train_dataset is not None and st.session_state.train_dataset.dof == updated.dof:
                st.session_state.train_dataset = st.session_state.train_dataset.refresh_electromechanical_conversion(updated)
            if st.session_state.test_dataset is not None and st.session_state.test_dataset.dof == updated.dof:
                st.session_state.test_dataset = st.session_state.test_dataset.refresh_electromechanical_conversion(updated)

            st.success(f"机器人配置已校验并保存至 `{out_path.name}`！")
        except Exception as exc:
            st.error(f"参数校验失败: {exc}")


def _render_dynamic_param_widgets(
    queue_idx: int,
    schema: Dict[str, Dict[str, Any]],
    current_params: Dict[str, Any],
) -> Dict[str, Any]:
    """Render dynamic Streamlit widgets based on algorithm get_param_schema()."""
    updated_params: Dict[str, Any] = {}
    items = list(schema.items())
    cols = st.columns(2)

    for idx, (pkey, spec) in enumerate(items):
        col = cols[idx % 2]
        ptype = spec.get("type", "text")
        label = spec.get("label", pkey)
        help_txt = spec.get("help", "")
        val = current_params.get(pkey, spec.get("default"))
        wkey = f"q_{queue_idx}_{pkey}"

        with col:
            if ptype == "select":
                opts = list(spec.get("options", []))
                sel_i = opts.index(val) if val in opts else 0
                new_val = st.selectbox(label, options=opts, index=sel_i, help=help_txt, key=wkey)
            elif ptype == "bool":
                new_val = st.checkbox(label, value=bool(val), help=help_txt, key=wkey)
            elif ptype == "int":
                new_val = int(
                    st.number_input(
                        label,
                        min_value=int(spec.get("min", 0)),
                        max_value=int(spec.get("max", 100000)),
                        value=int(val),
                        step=int(spec.get("step", 1)),
                        help=help_txt,
                        key=wkey,
                    )
                )
            elif ptype == "float":
                new_val = float(
                    st.number_input(
                        label,
                        min_value=float(spec.get("min", 0.0)),
                        max_value=float(spec.get("max", 1e6)),
                        value=float(val),
                        step=float(spec.get("step", 0.01)),
                        format="%.5f",
                        help=help_txt,
                        key=wkey,
                    )
                )
            else:
                new_val = st.text_input(label, value=str(val), help=help_txt, key=wkey)

            updated_params[pkey] = new_val

    return updated_params


def _render_algorithm_queue_editor() -> None:
    st.markdown("### 🧠 待对比辨识算法池与动态超参数配置")
    algos = AlgorithmRegistry.list_algorithms()
    load_errs = AlgorithmRegistry.get_load_errors()
    if load_errs:
        for mod, err in load_errs.items():
            st.warning(f"算法模块 `{mod}` 加载异常: {err}")

    # Add new instance bar (supports comparing multiple variants of the same algorithm!)
    add_c1, add_c2, add_c3 = st.columns([3, 3, 1])
    with add_c1:
        add_algo_id = st.selectbox(
            "选择已注册算法加入同台对比队列（支持同一算法添加多组不同超参数实例）",
            options=[a.algo_id for a in algos],
            format_func=lambda aid: f"{AlgorithmRegistry.get(aid).algo_name} [{AlgorithmRegistry.get(aid).category.upper()}]",
        )
    with add_c2:
        default_alias = f"{AlgorithmRegistry.get(add_algo_id).algo_name.split('(')[0].strip()} #{len(st.session_state.algo_queue)+1}"
        add_label = st.text_input("自定义对比实验标签", value=default_alias)
    with add_c3:
        st.write("")
        st.write("")
        if st.button("➕ 加入队列"):
            acls = AlgorithmRegistry.get(add_algo_id)
            st.session_state.algo_queue.append(
                {
                    "queue_id": f"{add_algo_id}_{len(st.session_state.algo_queue)+1}",
                    "algo_id": add_algo_id,
                    "run_label": add_label.strip() or default_alias,
                    "enabled": True,
                    "params": acls.get_default_params(),
                }
            )
            st.rerun()

    queue = st.session_state.algo_queue
    to_remove_idx = None

    for idx, item in enumerate(queue):
        algo_cls = AlgorithmRegistry.get(item["algo_id"])
        schema = algo_cls.get_param_schema()

        with st.expander(
            f"{'✅' if item['enabled'] else '⬜'} [{idx+1}] {item['run_label']}  —  原生域: {algo_cls.primary_domain.upper()} | 类型: {algo_cls.category.upper()}",
            expanded=True,
        ):
            st.caption(f"📖 **文献出处**: {algo_cls.paper_ref}")
            if algo_cls.description:
                st.caption(algo_cls.description)

            top_c1, top_c2, top_c3 = st.columns([1, 3, 1])
            with top_c1:
                item["enabled"] = st.checkbox("参与本次对比", value=bool(item["enabled"]), key=f"en_{idx}")
            with top_c2:
                item["run_label"] = st.text_input("图表与排行榜显示名称", value=item["run_label"], key=f"lbl_{idx}")
            with top_c3:
                st.write("")
                if len(queue) > 1 and st.button("🗑️ 移除", key=f"rm_{idx}"):
                    to_remove_idx = idx

            item["params"] = _render_dynamic_param_widgets(idx, schema, item["params"])

            # Explicit estimated runtime notice when Han 2020 Method 4 is selected!
            if (
                item["algo_id"] == "han_2020_iterative_dynamic"
                and item["params"].get("method_variant") == "method_4"
            ):
                st.warning(
                    "⏱️ **预计耗时提示 (`method_4`)**：Method 4 在三环嵌套的**每一次内环迭代**中均直接求解 6 连杆半正定锥规划 (LMI-SDP)，"
                    "在 5000 样本数据集上预计耗时约 **35 ~ 90 秒**。若追求秒级交互响应且同样保证严格物理可行性，推荐使用默认的 **`method_2_bpfc`**（耗时约 1 ~ 3 秒）。"
                )

    if to_remove_idx is not None:
        st.session_state.algo_queue.pop(to_remove_idx)
        st.rerun()


def render_page_robot_algo_config() -> None:
    st.subheader("2️⃣ 机器人模型配置与算法超参数管理")
    tab_robot, tab_algo = st.tabs(["🤖 机器人 DH 与驱动参数编辑", "🧠 对比算法队列与超参数调节"])
    with tab_robot:
        _render_robot_config_editor()
    with tab_algo:
        _render_algorithm_queue_editor()
