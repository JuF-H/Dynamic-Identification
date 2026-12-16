"""Unit tests for Algorithm 1 (LIMOPA) scaffold sampling, KD-tree ordering, and trajectory bounds."""

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ExperimentConfig
from src.kinematics_iiwa14 import IIWA14_Q_MAX, IIWA14_Q_MIN, check_configuration_feasibility
from src.limopa import generate_limopa_trajectory, sample_scaffold_configurations, sort_scaffolds_kdtree


def test_scaffold_sampling_and_kdtree_sorting():
    scaffolds = sample_scaffold_configurations(num_scaffolds=20, workspace_radius_m=0.80, seed=11)
    assert scaffolds.shape == (20, 7)
    assert np.all(check_configuration_feasibility(scaffolds, workspace_radius_m=0.80, check_effective_workspace=True))

    sorted_scaffolds = sort_scaffolds_kdtree(scaffolds)
    assert sorted_scaffolds.shape == (20, 7)
    # Check it is an exact permutation of the sampled scaffolds
    dists = np.linalg.norm(scaffolds[:, None, :] - sorted_scaffolds[None, :, :], axis=-1)
    assert np.all(np.min(dists, axis=1) < 1e-12)
    assert np.all(np.min(dists, axis=0) < 1e-12)


def test_limopa_trajectory_generation():
    cfg = ExperimentConfig(
        mode="fast",
        seed=99,
        num_scaffold_configs=6,
        explore_len_range=(600, 700),
    )
    traj = generate_limopa_trajectory(cfg)
    q = traj["q"]
    assert q.ndim == 2 and q.shape[1] == 7
    assert traj["block_slices"].shape == (6, 2)
    assert np.all(q >= IIWA14_Q_MIN[None, :] - 1e-6)
    assert np.all(q <= IIWA14_Q_MAX[None, :] + 1e-6)
    assert np.any(traj["phase_mask"] == 0)
    assert np.any(traj["phase_mask"] == 1)
