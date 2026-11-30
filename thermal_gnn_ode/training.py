"""Training data and the multi-step (BPTT) loss.

A training sample is a window of ``seq_len`` consecutive steps of one trajectory
plus the row before it. ``run_batch`` unrolls the model over the window as in the
unified training procedure of the paper:

* the rollout starts from the recorded states at t and t-1 with the hidden
  nodes replaced by the estimator (TGMI); dT/dt is their backward difference;
* after each step the next input is the model's prediction, or, with
  probability ``teacher_forcing_ratio`` (one draw per step), the recorded
  state; either way the hidden nodes are then re-estimated;
* the loss is the MSE of predicted vs recorded dT/dt, scaled per node by
  ``rate_std_per_node``, averaged over the window (all plant nodes supervised).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch_geometric.data import Batch

from .data import read_trajectory
from .estimator import MissingNodeEstimator
from .graph import GraphBuilder, mask_channel
from .system import Scaling, System


class SequenceDataset(Dataset):
    """Windows of ``seq_len`` transitions from every trajectory.

    Rows are used at their native time spacing; a trajectory is split into
    segments wherever a step is outside [min_dt, max_dt]. A window at the start
    of a segment has no previous row; it starts with dT/dt = 0.
    """

    def __init__(self, files: Sequence[str], system: System, builder: GraphBuilder,
                 seq_len: int = 1, min_dt: float = 0.01, max_dt: float = 2.0,
                 min_points: int = 20, verbose: bool = True,
                 mask_input: str = "observability"):
        """``mask_input``: what the mask channel holds (graph.mask_channel); must
        match the model being trained (Architecture.mask_input)."""
        self.system = system
        self.builder = builder
        self.seq_len = seq_len
        self.trajectories = []
        skipped = 0
        it = files
        if verbose:
            try:
                from tqdm import tqdm
                it = tqdm(files, desc="Loading")
            except ImportError:
                pass
        mask = mask_channel(system, mask_input)
        for path in it:
            tr = read_trajectory(path, system, resample_dt=None, inputs_dtype=np.float32)
            if len(tr) < min_points:
                skipped += 1
                continue
            if np.isnan(tr.T).any():
                raise ValueError(f"{path}: NaN temperatures (training needs every plant node "
                                 f"in the data, including hidden ones)")
            dt = np.diff(tr.time).astype(np.float32)
            ok = (dt >= min_dt) & (dt <= max_dt)
            i = 0
            while i < len(ok):
                if ok[i]:
                    s = i
                    while i < len(ok) and ok[i]:
                        i += 1
                    self.trajectories.append({
                        "T": tr.T[s:i + 1], "dt": dt[s:i],
                        "act": {k: v[s:i + 1] for k, v in tr.act.items()},
                        "flows": {k: v[s:i + 1] for k, v in tr.flows.items()},
                        "mask": mask, "n": i - s,
                    })
                else:
                    i += 1
        self._build_index()
        if verbose:
            print(f"{len(self.trajectories)} segments, {len(self.index)} windows "
                  f"(seq_len={seq_len}), {skipped} files skipped (< {min_points} rows)")

    def _build_index(self):
        self.index = [(k, s) for k, tr in enumerate(self.trajectories)
                      for s in range(max(0, tr["n"] - self.seq_len + 1))]

    def set_seq_len(self, seq_len: int) -> None:
        if seq_len != self.seq_len:
            self.seq_len = seq_len
            self._build_index()

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        k, start = self.index[idx]
        tr = self.trajectories[k]
        graphs, targets, dts = [], [], []
        act = {a: [] for a in tr["act"]}
        flows = {l: [] for l in tr["flows"]}
        for step in range(self.seq_len):
            t = start + step
            a_t = {a: v[t] for a, v in tr["act"].items()}
            f_t = {l: v[t] for l, v in tr["flows"].items()}
            graphs.append(self.builder.build_graph(tr["T"][t], tr["mask"], a_t, f_t))
            targets.append(tr["T"][t + 1] - tr["T"][t])
            dts.append(tr["dt"][t])
            for a in act:
                act[a].append(a_t[a])
            for l in flows:
                flows[l].append(f_t[l])
        p = start - 1 if start > 0 else start
        prev = {
            "T": self.builder.scaler.scale_temp(tr["T"][p]).astype(np.float32),
            "dt": np.float32(tr["dt"][p]),
            "act": {a: np.float32(v[p]) for a, v in tr["act"].items()},
            "flows": {l: np.float32(v[p]) for l, v in tr["flows"].items()},
        }
        return (graphs, np.stack(targets), np.array(dts, dtype=np.float32),
                {a: np.array(v, dtype=np.float32) for a, v in act.items()},
                {l: np.array(v, dtype=np.float32) for l, v in flows.items()}, prev)


@dataclass
class SequenceBatch:
    graphs: List[Batch]                 # one batched graph per step (recorded states)
    targets: torch.Tensor               # (B, L, n_plant) recorded dT
    dts: torch.Tensor                   # (B, L)
    act: Dict[str, torch.Tensor]        # id -> (B, L)
    flows: Dict[str, torch.Tensor]      # loop -> (B, L)
    prev_T: torch.Tensor                # (B, n_plant) scaled temperatures of the row before
    prev_dt: torch.Tensor               # (B,) its time step
    prev_act: Dict[str, torch.Tensor]   # id -> (B,)
    prev_flows: Dict[str, torch.Tensor]  # loop -> (B,)

    def to(self, device):
        mv = lambda d: {k: v.to(device) for k, v in d.items()}  # noqa: E731
        return SequenceBatch([g.to(device) for g in self.graphs], self.targets.to(device),
                             self.dts.to(device), mv(self.act), mv(self.flows),
                             self.prev_T.to(device), self.prev_dt.to(device),
                             mv(self.prev_act), mv(self.prev_flows))


def collate_sequences(samples) -> SequenceBatch:
    graphs, targets, dts, act, flows, prev = zip(*samples)
    L = len(graphs[0])
    return SequenceBatch(
        graphs=[Batch.from_data_list([g[t] for g in graphs]) for t in range(L)],
        targets=torch.tensor(np.stack(targets), dtype=torch.float32),
        dts=torch.tensor(np.stack(dts), dtype=torch.float32),
        act={k: torch.tensor(np.stack([a[k] for a in act])) for k in act[0]},
        flows={k: torch.tensor(np.stack([f[k] for f in flows])) for k in flows[0]},
        prev_T=torch.tensor(np.stack([p["T"] for p in prev])),
        prev_dt=torch.tensor(np.array([p["dt"] for p in prev], dtype=np.float32)),
        prev_act={k: torch.tensor(np.array([p["act"][k] for p in prev], dtype=np.float32))
                  for k in prev[0]["act"]},
        prev_flows={k: torch.tensor(np.array([p["flows"][k] for p in prev], dtype=np.float32))
                    for k in prev[0]["flows"]},
    )


def run_batch(model, batch: SequenceBatch, rate_std: torch.Tensor,
              estimator: Optional[MissingNodeEstimator], scaling: Scaling,
              teacher_forcing_ratio: float = 0.0):
    """Unroll the model over a batch of windows; returns (loss, per-node loss).

    Temperatures are carried in scaled units, (T - T_min) / (T_max - T_min).
    ``batch`` is not modified.
    """
    device = batch.targets.device
    B, L, n = batch.targets.shape
    T_range = scaling.T_max - scaling.T_min
    T_min = scaling.T_min
    rate_std = rate_std.to(device)

    def estimate(T_scaled, act, flows):
        """Hidden nodes from the estimator (actuator and flow values given per sample)."""
        if estimator is None:
            return T_scaled
        s = estimator.system
        ctx = {k: (act[k] if k in s.actuator_index else flows[k]) for k in estimator.context_keys}
        T_abs = estimator.apply_torch(T_scaled * T_range + T_min, ctx, act=act)
        return (T_abs - T_min) / T_range

    def inputs(t):
        return ({k: v[:, t] for k, v in batch.act.items()},
                {k: v[:, t] for k, v in batch.flows.items()})

    def recorded(t):
        return batch.graphs[t]["plant"].x[:, 0].view(B, n)

    T_roll = estimate(recorded(0), *inputs(0))
    T_roll_prev = estimate(batch.prev_T, batch.prev_act, batch.prev_flows)
    dt_prev = batch.prev_dt
    total, node_total = 0.0, None
    for t in range(L):
        g = copy.copy(batch.graphs[t])
        x = g["plant"].x.clone()
        x[:, 0] = T_roll.reshape(-1)
        rate = (T_roll - T_roll_prev) / dt_prev.view(-1, 1) * T_range
        x[:, 2] = (rate / scaling.velocity_scale).reshape(-1)
        g["plant"].x = x
        dt_t = batch.dts[:, t]
        pred = model(g, dt=dt_t).view(B, n)
        pred_n = pred / dt_t.view(-1, 1) / rate_std
        targ_n = batch.targets[:, t, :] / dt_t.view(-1, 1) / rate_std
        total = total + F.mse_loss(pred_n, targ_n)
        nl = ((pred_n - targ_n) ** 2).mean(dim=0).detach()
        node_total = nl if node_total is None else node_total + nl
        if t < L - 1:
            T_next = T_roll + pred / T_range
            if teacher_forcing_ratio > 0 and torch.rand(1).item() < teacher_forcing_ratio:
                T_next = recorded(t + 1)
            T_roll_prev, T_roll, dt_prev = T_roll, estimate(T_next, *inputs(t + 1)), dt_t
    return total / L, node_total / L
