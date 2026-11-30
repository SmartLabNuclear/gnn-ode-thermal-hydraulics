"""Reading trajectories from CSV files through the signal map."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .system import System


@dataclass
class Trajectory:
    """One run. ``T`` is (n_steps, n_plant) in ``system.plant_ids`` order (K, float32);
    hidden nodes without a column are NaN. ``act``/``flows`` map ids to (n_steps,) arrays."""
    path: str
    time: np.ndarray
    T: np.ndarray
    act: Dict[str, np.ndarray]
    flows: Dict[str, np.ndarray]

    def __len__(self) -> int:
        return len(self.time)

    def inputs_at(self, t: int):
        return ({k: v[t] for k, v in self.act.items()}, {k: v[t] for k, v in self.flows.items()})


def column(df: pd.DataFrame, spec, label: str = "signal") -> np.ndarray:
    """Evaluate a column spec (string, list = mean, or {weighted_avg: [...]})."""
    if isinstance(spec, dict) and "weighted_avg" in spec:
        out, total = np.zeros(len(df)), 0.0
        for item in spec["weighted_avg"]:
            if item["column"] not in df.columns:
                raise KeyError(f"{label}: column '{item['column']}' not found")
            out += item["weight"] * df[item["column"]].values
            total += item["weight"]
        if abs(total - 1.0) > 0.01:
            out /= total
        return out
    if isinstance(spec, list):
        missing = [c for c in spec if c not in df.columns]
        if missing:
            raise KeyError(f"{label}: columns {missing} not found")
        return np.mean([df[c].values for c in spec], axis=0)
    if spec not in df.columns:
        raise KeyError(f"{label}: column '{spec}' not found")
    return df[spec].values


def resample_indices(time: np.ndarray, dt_target: float, tol: float = 0.1) -> np.ndarray:
    """Greedy thinning: keep a row when at least dt_target - tol has passed since the last kept."""
    idx = [0]
    last = time[0]
    for i in range(1, len(time)):
        if time[i] - last >= dt_target - tol:
            idx.append(i)
            last = time[i]
    return np.array(idx)


def read_trajectory(path: str, system: System, resample_dt: Optional[float] = 1.0,
                    inputs_dtype=np.float64) -> Trajectory:
    """Read one CSV.

    resample_dt: thin rows to about this spacing (seconds); None keeps every row.
    inputs_dtype: dtype of actuator and flow arrays (temperatures are float32).
    Evaluation uses float64 inputs and 1 s resampling; training uses float32 and
    all rows.
    """
    sig = system.signals
    df = pd.read_csv(path)
    tc = sig.time_column
    if tc not in df.columns:
        raise KeyError(f"{path}: time column '{tc}' not found")
    if sig.start_time is not None:
        df = df[df[tc] >= sig.start_time].reset_index(drop=True)
    time = df[tc].values

    T = np.column_stack([
        column(df, sig.plant[nid], nid) if sig.plant[nid] is not None else np.full(len(df), np.nan)
        for nid in system.plant_ids])
    act = {a: column(df, sig.actuators[a], a) for a in system.actuator_ids}
    flows = {l: column(df, sig.loops[l], l) for l in system.loop_ids}

    if resample_dt is not None and len(time) > 0:
        idx = resample_indices(time, resample_dt)
        time, T = time[idx], T[idx]
        act = {k: v[idx] for k, v in act.items()}
        flows = {k: v[idx] for k, v in flows.items()}
    return Trajectory(path=path, time=time, T=T.astype(np.float32),
                      act={k: v.astype(inputs_dtype, copy=False) for k, v in act.items()},
                      flows={k: v.astype(inputs_dtype, copy=False) for k, v in flows.items()})


def read_file_list(list_path: str, data_root: Optional[str] = None) -> List[str]:
    """Read a split file (one path per line); relative paths are joined to ``data_root``."""
    with open(list_path) as f:
        paths = [l.strip() for l in f if l.strip() and not l.lstrip().startswith("#")]
    out = []
    for p in paths:
        if not os.path.isabs(p):
            if data_root is None:
                raise ValueError(f"{list_path} has relative paths; pass a data root")
            p = os.path.join(data_root, p)
        out.append(p)
    return out
