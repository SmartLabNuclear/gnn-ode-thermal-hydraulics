"""Free-running forecasts and horizon-error evaluation."""
from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from .data import Trajectory
from .estimator import MissingNodeEstimator
from .graph import GraphBuilder, mask_channel


@torch.no_grad()
def forecast_from_snapshot(model, builder: GraphBuilder, T_snapshot: np.ndarray,
                           T_prev: np.ndarray, dt_prev: float,
                           act_schedule: Mapping[str, np.ndarray],
                           flow_schedule: Mapping[str, np.ndarray],
                           time_schedule: np.ndarray, device="cpu",
                           max_dt: float = 10.0,
                           mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Roll the model forward from one state.

    T_snapshot, T_prev: (n_plant,) temperatures at the start and one step before
    (dT/dt input = (T_snapshot - T_prev) / dt_prev). Schedules give the inputs at
    each step; ``time_schedule`` has one more entry than the schedules.
    Returns (len(time_schedule), n_plant), first row = T_snapshot. A step with
    dt <= 0 or dt > max_dt ends the forecast (remaining rows repeat the last state).
    ``mask``: override for the mask channel (n_plant,). By default it follows the
    model: mask_channel(system, model.mask_input).
    """
    model.eval()
    n = T_snapshot.shape[0]
    if mask is None:
        mask = mask_channel(builder.system, model.mask_input)
    mask = np.asarray(mask, dtype=np.float32)
    T_cur, T_prv = T_snapshot.copy(), T_prev.copy()
    H = len(time_schedule) - 1
    out = np.zeros((H + 1, n), dtype=np.float32)
    out[0] = T_cur
    for step in range(H):
        dt = time_schedule[step + 1] - time_schedule[step]
        if dt > max_dt or dt <= 0:
            out[step + 1:] = out[step]
            break
        vel = (T_cur - T_prv) / dt_prev if dt_prev > 0 else np.zeros(n)
        act_t = {k: v[step] for k, v in act_schedule.items()}
        flow_t = {k: v[step] for k, v in flow_schedule.items()}
        g = builder.build_graph(T_cur, mask, act_t, flow_t, dT_dt=vel).to(device)
        dT = model(g, dt=torch.tensor([dt], dtype=torch.float32, device=device)).cpu().numpy()
        T_next = T_cur + dT
        out[step + 1] = T_next
        T_prv = T_cur.copy()
        dt_prev = dt
        T_cur = T_next
    return out


def issue_forecasts(model, builder: GraphBuilder, traj: Trajectory,
                    estimator: Optional[MissingNodeEstimator], device="cpu",
                    horizon: int = 290, issue_every: int = 50, start: int = 1,
                    min_length: int = 30, max_dt: float = 10.0,
                    mask: Optional[np.ndarray] = None):
    """Operational test: every ``issue_every`` steps, take the measured state (hidden
    nodes from the estimator; recorded values if ``estimator`` is None), forecast up
    to ``horizon`` steps with the recorded inputs, and keep the ground truth for
    scoring. ``mask`` is passed to :func:`forecast_from_snapshot`.

    Returns (forecasts, ground_truth, origins); forecasts[i] and ground_truth[i] are
    (L_i + 1, n_plant) with L_i <= horizon.
    """
    n_total = len(traj)
    start = max(start, 1)
    end = max(n_total - min_length, start + 1)
    fcs, gts, origins = [], [], []
    for t0 in range(start, end, issue_every):
        t_end = min(t0 + horizon, n_total - 1)
        if t_end - t0 < min_length:
            continue
        a0, f0 = traj.inputs_at(t0)
        a1, f1 = traj.inputs_at(t0 - 1)
        T0, T1 = traj.T[t0].copy(), traj.T[t0 - 1].copy()
        if estimator is not None:
            T0 = estimator.apply(T0, a0, f0)
            T1 = estimator.apply(T1, a1, f1)
        fc = forecast_from_snapshot(
            model, builder, T0, T1, traj.time[t0] - traj.time[t0 - 1],
            {k: v[t0:t_end] for k, v in traj.act.items()},
            {k: v[t0:t_end] for k, v in traj.flows.items()},
            traj.time[t0:t_end + 1], device=device, max_dt=max_dt, mask=mask)
        fcs.append(fc)
        gts.append(traj.T[t0:t_end + 1])
        origins.append(t0)
    return fcs, gts, origins


def mae_vs_horizon(forecasts: Sequence[np.ndarray], truths: Sequence[np.ndarray]) -> np.ndarray:
    """(H + 1, n_plant) mean absolute error at each horizon step, pooled over forecasts
    (a forecast contributes only to the steps it covers)."""
    H = max(f.shape[0] for f in forecasts)
    n = forecasts[0].shape[1]
    s, c = np.zeros((H, n)), np.zeros(H)
    for f, g in zip(forecasts, truths):
        k = min(f.shape[0], g.shape[0])
        s[:k] += np.abs(f[:k] - g[:k])
        c[:k] += 1
    c[c == 0] = 1
    return s / c[:, None]
