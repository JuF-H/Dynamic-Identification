"""Core unified data, configuration, kinematics, metrics, and algorithm plugin registry."""

from .algorithm_base import BaseIDAlgorithm, FitSummary, PredictionResult
from .data_models import StandardRobotDataset
from .metrics import BenchmarkMetrics, evaluate_predictions
from .registry import AlgorithmRegistry, register_algorithm
from .robot_config import DHJointParam, DriveParameters, JointLimits, LinkInertialPrior, RobotConfig
from .validator import ValidationReport, load_and_validate_csv, parse_and_validate_dataframe

__all__ = [
    "AlgorithmRegistry",
    "BaseIDAlgorithm",
    "BenchmarkMetrics",
    "DHJointParam",
    "DriveParameters",
    "FitSummary",
    "JointLimits",
    "LinkInertialPrior",
    "PredictionResult",
    "RobotConfig",
    "StandardRobotDataset",
    "ValidationReport",
    "evaluate_predictions",
    "load_and_validate_csv",
    "parse_and_validate_dataframe",
    "register_algorithm",
]
