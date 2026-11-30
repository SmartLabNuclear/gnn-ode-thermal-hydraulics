"""Thermal GNN-ODE: graph neural ODE surrogates for thermal-fluid loops,
defined by a topology file and a signal map."""
from .system import System, ConfigError
from .graph import GraphBuilder, PhysicsScaler
from .model import ThermalGNNODE, build_model
from .estimator import MissingNodeEstimator
from .checkpoint import load_checkpoint, save_checkpoint
from .data import Trajectory, read_trajectory, read_file_list
from .forecast import forecast_from_snapshot, issue_forecasts, mae_vs_horizon

__version__ = "0.1.0"
