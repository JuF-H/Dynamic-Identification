"""Check/load external UR5 & Panda CSV data, or synthesize the full 13-trajectory x 10-repeat benchmark databases."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.robots import get_ur5_config, get_panda_config
from src.base_parameters import build_base_parameter_structure
from src.dataset import load_or_generate_database


def main() -> None:
    parser = argparse.ArgumentParser(description="Load external CSVs or generate UR5 & Panda 13-trajectory databases.")
    parser.add_argument("--n-repeats", type=int, default=10, help="Repetitions per trajectory (paper uses 10).")
    parser.add_argument("--force", action="store_true", help="Force regeneration of synthetic cache.")
    args = parser.parse_args()

    data_root = PROJECT_ROOT / "data"

    for cfg in (get_ur5_config(), get_panda_config()):
        bs = build_base_parameter_structure(cfg)
        db = load_or_generate_database(
            cfg, bs, data_root=data_root, n_repeats=args.n_repeats, force_regenerate=args.force
        )
        m_pts = db.ident_traj.q.shape[1]
        print(
            f"[{cfg.name}] source={db.source} | trajectories={len(db.trajectories)} | "
            f"repeats={db.n_repeats} | samples/rep={m_pts} | n_ib={bs.n_ib}"
        )


if __name__ == "__main__":
    main()
