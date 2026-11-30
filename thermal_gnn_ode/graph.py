"""Feature scaling and graph construction.

``GraphBuilder.build_graph`` turns one plant state (temperatures, dT/dt,
actuator values, loop flows) into a PyG ``HeteroData`` graph:

  plant nodes     x = [T_norm, m, dTdt_norm]   (m: see mask_channel)
  actuator nodes  x = [value_norm, 1]
  ambient node    x = [T_amb_norm]
  flow node       x = [flow_norm for each loop]   (feeds the ODE control vector)

Edge attributes (first column always the volume-normalised rate):
  advects_to            [loop_flow / v_dst]
  actuator boundary     [1 / v_dst, is_power]
  ambient boundary      [1 / v_dst]
  conducts_to           [1 / v_dst, one-hot(coupling) ..., flow_src_norm, flow_dst_norm]
"""
from __future__ import annotations

from typing import Dict, Mapping, Optional

import numpy as np
import torch
from torch_geometric.data import HeteroData

from .system import EDGE_TYPES, MASK_INPUTS, System, Scaling


def mask_channel(system: System, mask_input: str) -> np.ndarray:
    """Values for the mask channel of the plant-node features, (n_plant,).

    "observability": the observability mask m_i, 0 for hidden (uninstrumented)
    nodes and 1 for measured ones. "all_ones": 1 for every node.
    In both cases hidden-node temperatures come from the estimator, never from
    measurements.
    """
    if mask_input == "observability":
        return system.observability_mask.copy()
    if mask_input == "all_ones":
        return np.ones(system.n_plant, dtype=np.float32)
    raise ValueError(f"mask_input must be one of {MASK_INPUTS}, got {mask_input!r}")


class PhysicsScaler:
    """Normalise physical quantities with the ranges in ``Scaling``."""

    def __init__(self, config: Optional[Scaling] = None):
        self.config = config or Scaling()

    def scale_temp(self, T):
        return (T - self.config.T_min) / (self.config.T_max - self.config.T_min)

    def scale_power(self, P):
        return (P - self.config.P_min) / (self.config.P_max - self.config.P_min + 1e-8)

    def scale_flow(self, m):
        return (m - self.config.flow_min) / (self.config.flow_max - self.config.flow_min + 1e-8)

    def scale_velocity(self, dT_dt):
        return dT_dt / self.config.velocity_scale

    def unscale_temp(self, T_norm):
        return T_norm * (self.config.T_max - self.config.T_min) + self.config.T_min

    def unscale_velocity(self, v):
        return v * self.config.velocity_scale


class GraphBuilder:
    """Builds graphs for one system; the edge structure is computed once."""

    def __init__(self, system: System, scaler: Optional[PhysicsScaler] = None):
        self.system = system
        self.scaler = scaler or PhysicsScaler(system.scaling)
        s = system
        self.n_couplings = len(s.coupling_names)
        self.coupling_pos = {c: k for k, c in enumerate(s.coupling_names)}
        self.vol_ref = float(np.mean(list(s.volume.values())))
        self._local = {}
        for ids, t in ((s.plant_ids, "plant"), (s.actuator_ids, "actuator"), (s.ambient_ids, "ambient")):
            for i, nid in enumerate(ids):
                self._local[nid] = (i, t)
        self._is_power = [s.nodes[a]["variable"] == "power" for a in s.actuator_ids]

        self.edge_data = {}
        for key in EDGE_TYPES:
            edges = []
            for e in s.edges:
                si, st = self._local[e["src"]]
                di, dt = self._local[e["dst"]]
                if (st, e["rtype"], dt) == key:
                    edges.append((si, di, e))
            if edges:
                self.edge_data[key] = {
                    "edge_index": torch.tensor([[a for a, _, _ in edges], [b for _, b, _ in edges]],
                                               dtype=torch.long),
                    "edges": [e for _, _, e in edges],
                }
            else:
                self.edge_data[key] = None

    def edge_attr_dim(self, key) -> int:
        if key[1] == "conducts_to":
            return 3 + self.n_couplings
        if key == ("actuator", "boundary", "plant"):
            return 2
        return 1

    def _rate(self, value: float, dst: str) -> float:
        vol_norm = self.system.volume.get(dst, 1e-4) / self.vol_ref
        return float(value / max(vol_norm, 1e-8))

    def build_graph(
        self,
        T_plant: np.ndarray,
        T_mask: np.ndarray,
        act_vals: Mapping[str, float],
        flows: Mapping[str, float],
        T_amb: Optional[float] = None,
        dT_dt: Optional[np.ndarray] = None,
    ) -> HeteroData:
        """Build one graph.

        Args:
            T_plant: (n_plant,) temperatures, K, in ``system.plant_ids`` order
            T_mask:  (n_plant,) mask channel, normally mask_channel(system, model.mask_input)
            act_vals: {actuator id: value} (W for power, K for temperature)
            flows:    {loop id: mass flow rate, kg/s}
            T_amb:    ambient temperature, K (default from model.yaml)
            dT_dt:    (n_plant,) temperature rate, K/s (zeros if None)
        """
        s = self.system
        sc = self.scaler
        if T_amb is None:
            T_amb = s.ambient_temperature
        data = HeteroData()

        T_norm = sc.scale_temp(T_plant)
        mask = T_mask.astype(float) if hasattr(T_mask, "astype") else np.array(T_mask, dtype=float)
        vel = sc.scale_velocity(dT_dt) if dT_dt is not None else np.zeros_like(T_norm)
        data["plant"].x = torch.tensor(np.stack([T_norm, mask, vel], axis=1), dtype=torch.float32)

        feats = []
        for aid, is_power in zip(s.actuator_ids, self._is_power):
            val = act_vals[aid]
            feats.append([sc.scale_power(val) if is_power else sc.scale_temp(val), 1.0])
        data["actuator"].x = torch.tensor(feats, dtype=torch.float32)
        data["ambient"].x = torch.tensor([[sc.scale_temp(T_amb)] for _ in s.ambient_ids],
                                         dtype=torch.float32)

        flow_max = max(sc.config.flow_max, 1e-6)
        for key, info in self.edge_data.items():
            if info is None:
                data[key].edge_index = torch.zeros((2, 0), dtype=torch.long)
                data[key].edge_attr = torch.empty((0, self.edge_attr_dim(key)))
                continue
            data[key].edge_index = info["edge_index"]
            attrs = []
            for e in info["edges"]:
                src, dst = e["src"], e["dst"]
                if key[1] == "advects_to":
                    loop = e.get("loop") or s.node_loop.get(src)
                    rate = self._rate(flows[loop], dst)
                else:
                    rate = self._rate(1.0, dst)

                if key[1] == "conducts_to":
                    onehot = [0.0] * self.n_couplings
                    c = e.get("coupling")
                    if c is not None:
                        onehot[self.coupling_pos[c]] = 1.0
                    ls, ld = s.node_loop.get(src), s.node_loop.get(dst)
                    f_src = (flows[ls] if ls is not None else 0.0) or 0.0
                    f_dst = (flows[ld] if ld is not None else 0.0) or 0.0
                    attrs.append([rate, *onehot, f_src / flow_max, f_dst / flow_max])
                elif key == ("actuator", "boundary", "plant"):
                    attrs.append([rate, 1.0 if self._is_power[self._local[src][0]] else 0.0])
                else:
                    attrs.append([rate])
            data[key].edge_attr = torch.tensor(attrs, dtype=torch.float32)

        data["flow"].x = torch.tensor([[sc.scale_flow(flows[l]) for l in s.loop_ids]],
                                      dtype=torch.float32)
        return data
