"""Missing-node estimator: temperatures of hidden (unsensed) plant nodes.

Topology-guided linear model, one per hidden node h:

    T_h = sum_j w_j * T_j  +  sum_k c_k * phi_k(context)  +  b

where j runs over the measured neighbours of h (plant nodes or actuators,
``hidden_nodes`` in model.yaml) and phi are features of the normalised
operating-point inputs q = [q0, q1, ..., qn] (``estimator_context``):

    phi = [q0, q1..qn, q0*q1..q0*qn, q1^2..qn^2, q0^2]

(with the SAM case's q = [power, flow_L1, flow_L2, flow_L3] this is power, the
three flows, power x flow, flow^2 and power^2). Coefficients come from ordinary
least squares; see ``fit``.

Stored as JSON (``save``/``load``).
"""
from __future__ import annotations

import json
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch

from .system import System

FORMAT = "thermal_gnn_ode.estimator/1"


def context_features(q: Sequence):
    """phi(q) for numpy scalars/arrays (stacked on the last axis)."""
    q0, rest = q[0], list(q[1:])
    return np.stack([q0, *rest, *[q0 * r for r in rest], *[r * r for r in rest], q0 * q0], axis=-1)


def context_features_torch(q: Sequence[torch.Tensor]) -> torch.Tensor:
    """phi(q) for (batch,) tensors -> (batch, n_features)."""
    q0, rest = q[0], list(q[1:])
    return torch.stack([q0, *rest, *[q0 * r for r in rest], *[r * r for r in rest], q0 * q0], dim=1)


def n_context_features(n_inputs: int) -> int:
    return 0 if n_inputs == 0 else 1 + 3 * (n_inputs - 1) + 1


class MissingNodeEstimator:
    """Estimator bound to a system (indices resolved against its node order)."""

    def __init__(self, system: System, spec: dict):
        if spec.get("format") != FORMAT:
            raise ValueError(f"not an estimator file (format={spec.get('format')!r})")
        self.system = system
        self.spec = spec
        self.context_keys: List[str] = list(spec["context_keys"])
        self.ctx_means = np.array(spec["context_means"], dtype=np.float64)
        self.ctx_stds = np.array(spec["context_stds"], dtype=np.float64)
        if self.context_keys != system.estimator_context:
            raise ValueError(f"estimator context {self.context_keys} != model.yaml "
                             f"estimator_context {system.estimator_context}")
        if list(spec["nodes"]) != system.hidden_ids:
            raise ValueError(f"estimator nodes {list(spec['nodes'])} != hidden_nodes "
                             f"{system.hidden_ids}")
        self.nodes = []
        for h, e in spec["nodes"].items():
            if list(e["neighbors"]) != system.hidden_nodes[h]:
                raise ValueError(f"estimator neighbours of {h} {e['neighbors']} != model.yaml "
                                 f"{system.hidden_nodes[h]}")
            nbr = []
            for nid in e["neighbors"]:
                if nid in system.plant_index:
                    nbr.append(("plant", system.plant_index[nid]))
                else:
                    nbr.append(("actuator", nid))
            self.nodes.append({
                "id": h,
                "index": system.plant_index[h],
                "neighbors": nbr,
                "nbr_weights": np.array(e["neighbor_weights"], dtype=np.float64),
                "ctx_weights": np.array(e["context_weights"], dtype=np.float64),
                "bias": float(e["bias"]),
            })

    # ----------------------------------------------------------------- file I/O
    @classmethod
    def load(cls, path: str, system: System) -> "MissingNodeEstimator":
        with open(path) as f:
            return cls(system, json.load(f))

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.spec, f, indent=1)

    # ---------------------------------------------------------------- inference
    def _context_value(self, key, act: Mapping, flows: Mapping):
        return act[key] if key in self.system.actuator_index else flows[key]

    def apply(self, T_plant: np.ndarray, act: Mapping[str, float],
              flows: Mapping[str, float]) -> np.ndarray:
        """Return a copy of ``T_plant`` (n_plant,) with hidden nodes estimated."""
        T = T_plant.copy()
        q = []
        for i, k in enumerate(self.context_keys):
            v = self._context_value(k, act, flows)
            q.append((v - self.ctx_means[i]) / self.ctx_stds[i] if self.ctx_stds[i] != 0 else 0.0)
        phi = context_features(q) if q else None
        for n in self.nodes:
            vals = [T[j] if kind == "plant" else float(act[j]) for kind, j in n["neighbors"]]
            r = float(np.dot(n["nbr_weights"], vals) + n["bias"])
            if phi is not None:
                r += float(np.dot(phi, n["ctx_weights"]))
            T[n["index"]] = r
        return T

    def apply_torch(self, T_abs: torch.Tensor, context: Mapping[str, torch.Tensor],
                    act: Optional[Mapping[str, torch.Tensor]] = None) -> torch.Tensor:
        """Batched version for training: ``T_abs`` (B, n_plant) in K.

        ``context`` maps every ``estimator_context`` key to a (B,) tensor of raw values.
        ``act`` gives the actuator values used as neighbours, (B,) tensors.
        """
        dt, dev = T_abs.dtype, T_abs.device
        phi = None
        if self.context_keys:
            means = torch.tensor(self.ctx_means, dtype=dt, device=dev)
            stds = torch.tensor(self.ctx_stds, dtype=dt, device=dev)
            q = [(context[k] - means[i]) / stds[i] for i, k in enumerate(self.context_keys)]
            phi = context_features_torch(q)
        out = T_abs.clone()
        for n in self.nodes:
            vals = []
            for kind, j in n["neighbors"]:
                if kind == "plant":
                    vals.append(out[:, j])
                elif act is not None and j in act:
                    vals.append(act[j])
                else:
                    raise KeyError(f"actuator neighbour '{j}' of '{n['id']}' not provided")
            w = torch.tensor(n["nbr_weights"], dtype=dt, device=dev)
            r = (torch.stack(vals, dim=1) * w).sum(dim=1) + n["bias"]
            if phi is not None:
                r = r + (phi * torch.tensor(n["ctx_weights"], dtype=dt, device=dev)).sum(dim=1)
            out[:, n["index"]] = r
        return out


# =============================================================================
# Fitting
# =============================================================================
def fit(system: System, T: np.ndarray, act: Dict[str, np.ndarray], flows: Dict[str, np.ndarray],
        T_val: Optional[np.ndarray] = None, act_val: Optional[Dict[str, np.ndarray]] = None,
        flows_val: Optional[Dict[str, np.ndarray]] = None, meta: Optional[dict] = None) -> MissingNodeEstimator:
    """Ordinary least squares fit of every hidden node.

    T: (N, n_plant) temperatures (K) pooled over training trajectories, with
    actuator and flow arrays of length N. Optional validation arrays are used
    only to report R^2 and MAE.
    """
    keys = system.estimator_context

    def raw(a, f, k):
        return (a[k] if k in system.actuator_index else f[k]).astype(np.float64)

    means, stds = [], []
    for k in keys:
        x = raw(act, flows, k)
        mu, sd = float(np.mean(x)), float(np.std(x))
        means.append(mu)
        stds.append(sd if sd >= 1e-12 else 1.0)

    def design(Tm, a, f, nbrs):
        n = Tm.shape[0]
        cols = [Tm[:, system.plant_index[j]] if j in system.plant_index else a[j] for j in nbrs]
        if keys:
            q = [(raw(a, f, k) - means[i]) / stds[i] for i, k in enumerate(keys)]
            cols.append(context_features(q))
        cols.append(np.ones(n))
        return np.column_stack(cols)

    nodes = {}
    for h, nbrs in system.hidden_nodes.items():
        X = design(T, act, flows, nbrs)
        y = T[:, system.plant_index[h]]
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        entry = {
            "neighbors": list(nbrs),
            "neighbor_weights": [float(c) for c in coef[:len(nbrs)]],
            "context_weights": [float(c) for c in coef[len(nbrs):-1]],
            "bias": float(coef[-1]),
        }
        if T_val is not None:
            Xv = design(T_val, act_val, flows_val, nbrs)
            yv = T_val[:, system.plant_index[h]]
            pv = Xv @ coef
            entry["val_r2"] = float(1.0 - np.sum((yv - pv) ** 2) / np.sum((yv - yv.mean()) ** 2))
            entry["val_mae"] = float(np.mean(np.abs(yv - pv)))
        nodes[h] = entry

    spec = {"format": FORMAT, "context_keys": list(keys), "context_means": means,
            "context_stds": stds, "nodes": nodes}
    if meta:
        spec["meta"] = meta
    return MissingNodeEstimator(system, spec)
