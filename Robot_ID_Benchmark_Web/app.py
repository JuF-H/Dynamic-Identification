"""Unified Robot Dynamic & Static Identification Benchmark Web Platform — Main Entry Point."""

from __future__ import annotations

from pathlib import Path
import sys
import streamlit as st

WEB_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = WEB_ROOT.parent
for _p in (str(WORKSPACE_ROOT), str(WEB_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.registry import AlgorithmRegistry
from ui.page_benchmark_board import render_page_benchmark_board
from ui.page_data_import import render_page_data_import
from ui.page_robot_algo_config import render_page_robot_algo_config
from ui.state_manager import get_active_robot_config, init_session_state


def main() -> None:
    st.set_page_config(
        page_title="Robot ID Benchmark Platform",
        page_icon="🦾",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_session_state()
    rcfg = get_active_robot_config()
    tr_ds = st.session_state.train_dataset
    te_ds = st.session_state.test_dataset
    enabled_cnt = sum(1 for x in st.session_state.algo_queue if x.get("enabled", True))

    with st.sidebar:
        st.title("🦾 Robot ID Benchmark")
        st.caption("机器人动力学/静力学辨识统一标准与多算法同台对比平台")
        st.divider()

        nav = st.radio(
            "工作台导航",
            options=[
                "1️⃣ 数据导入与预处理",
                "2️⃣ 机器人与算法配置",
                "3️⃣ 多算法同台对比看板",
                "📖 统一数据与接口规范文档",
            ],
        )

        st.divider()
        st.markdown("#### 📌 当前会话状态")
        st.markdown(f"- **激活机器人**: `{rcfg.robot_name}` (`{rcfg.dof}`-DoF, `{rcfg.dh_convention}` DH)")
        if tr_ds is not None:
            st.markdown(
                f"- **训练集**: `{tr_ds.dataset_name}` (`{tr_ds.n_samples}` 点, `{tr_ds.data_mode}`)"
            )
        else:
            st.markdown("- **训练集**: *未加载*")
        if te_ds is not None:
            st.markdown(f"- **测试集**: `{te_ds.dataset_name}` (`{te_ds.n_samples}` 点)")
        st.markdown(f"- **已注册算法类**: `{len(AlgorithmRegistry.list_algorithms())}` 个")
        st.markdown(f"- **待对比实例数**: `{enabled_cnt}` 个")

    if nav == "1️⃣ 数据导入与预处理":
        render_page_data_import()
    elif nav == "2️⃣ 机器人与算法配置":
        render_page_robot_algo_config()
    elif nav == "3️⃣ 多算法同台对比看板":
        render_page_benchmark_board()
    else:
        st.subheader("📖 全项目统一数据与算法接口标准 (DATA_INTERFACE_STANDARD.md)")
        std_doc = WEB_ROOT / "docs" / "DATA_INTERFACE_STANDARD.md"
        if std_doc.exists():
            st.markdown(std_doc.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
