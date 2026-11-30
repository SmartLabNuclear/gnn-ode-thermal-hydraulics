"""Thermal GNN-ODE: a graph encoder, a latent neural ODE and an output head.

    graph(state) --GNN--> z  --RK4, dz/dt = f(z, u)-->  z'  --head-->  dT per plant node

The control vector u is [normalised value of each actuator in ``controls`` order,
normalised flow of each loop in ``loops`` order].

Conduction edges carry a one-hot coupling label. Each coupling has a trainable
strength; couplings of one group share a trainable flow exponent alpha in
[0.5, 1] and a flow scale, giving a flow-dependent conductance

    UA ~ harmonic_mean((m_src)^alpha, (m_dst)^alpha)

Plain conduction edges have no flow dependence.
"""
from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, LayerNorm, MessagePassing

from .system import Architecture, System


# =============================================================================
# Message passing
# =============================================================================
class AdvectionConv(MessagePassing):
    """Advection: message = weight * (T_src - T_dst)"""
    def __init__(self, hidden_dim: int):
        super().__init__(aggr='add')
        self.lin = nn.Linear(hidden_dim, hidden_dim, bias=False)
        nn.init.eye_(self.lin.weight)

    def forward(self, x, edge_index, edge_weight):
        if isinstance(x, tuple):
            x_src, x_dst = x
        else:
            x_src = x_dst = x
        return self.propagate(edge_index, x=(x_src, x_dst), edge_weight=edge_weight,
                             size=(x_src.size(0), x_dst.size(0)))

    def message(self, x_j, x_i, edge_weight):
        delta = x_j - x_i
        delta_proj = self.lin(delta)
        if edge_weight is None:
            return delta_proj
        return edge_weight.view(-1, 1) * delta_proj


class SourceConv(MessagePassing):
    """Source injection: message = weight * projection(x_src)"""
    def __init__(self, hidden_dim: int):
        super().__init__(aggr='add')
        self.lin = nn.Linear(hidden_dim, hidden_dim, bias=False)
        nn.init.eye_(self.lin.weight)

    def forward(self, x, edge_index, edge_weight):
        if isinstance(x, tuple):
            x_src, x_dst = x
        else:
            x_src = x_dst = x
        x_proj = self.lin(x_src)
        return self.propagate(edge_index, x=(x_proj, x_dst), edge_weight=edge_weight,
                             size=(x_src.size(0), x_dst.size(0)))

    def message(self, x_j, edge_weight):
        if edge_weight is None:
            return x_j
        return edge_weight.view(-1, 1) * x_j


class AlignedAdvectionConv(MessagePassing):
    """
    Advection with aligned temperature projections for cross-type edges.

    Problem: Actuator and plant nodes use different input projections, so their
    embeddings live in different parts of the hidden space. Computing
    (actuator_embed - plant_embed) requires the model to learn complex alignment.

    Solution: Project both embeddings to a shared "temperature-like" space before
    computing differences. This makes the temperature comparison explicit.

    Used for: actuator -> plant advection (e.g., T3_in -> HX2_L3)
    """
    def __init__(self, hidden_dim: int, temp_dim: int = 16):
        super().__init__(aggr='add')
        # Shared projection to temperature-like space
        self.temp_proj = nn.Linear(hidden_dim, temp_dim)
        # Project back to hidden dimension
        self.out_proj = nn.Linear(temp_dim, hidden_dim)

        # Initialize for stable training
        nn.init.xavier_uniform_(self.temp_proj.weight)
        nn.init.zeros_(self.temp_proj.bias)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x, edge_index, edge_weight):
        if isinstance(x, tuple):
            x_src, x_dst = x
        else:
            x_src = x_dst = x

        # Project both to shared temperature space
        t_src = self.temp_proj(x_src)
        t_dst = self.temp_proj(x_dst)

        return self.propagate(edge_index, t=(t_src, t_dst), edge_weight=edge_weight,
                             size=(x_src.size(0), x_dst.size(0)))

    def message(self, t_j, t_i, edge_weight):
        # Compute difference in aligned temperature space
        delta_t = t_j - t_i
        # Project back to hidden dimension
        delta_proj = self.out_proj(delta_t)
        if edge_weight is None:
            return delta_proj
        return edge_weight.view(-1, 1) * delta_proj


# =============================================================================
# Graph LayerNorm
# =============================================================================
def graph_layer_norm(norm: LayerNorm, x: torch.Tensor, batch_size: int, n_nodes: int,
                     mode: str) -> torch.Tensor:
    """PyG graph-mode LayerNorm over the plant nodes.

    mode "batch":     statistics over all graphs in the batch (a graph's output
                      then depends on the other graphs in the batch).
    mode "per_graph": statistics per graph, using the same formula as a batch of one,
                      so batched and one-at-a-time results agree.
    """
    if mode == "batch" or batch_size == 1:
        return norm(x)
    h = x.view(batch_size, n_nodes, -1)
    h = h - h.mean(dim=(1, 2), keepdim=True)
    std = h.std(dim=(1, 2), unbiased=False, keepdim=True)
    out = (h / (std + norm.eps)).view_as(x)
    if norm.weight is not None and norm.bias is not None:
        out = out * norm.weight + norm.bias
    return out


# =============================================================================
# Encoder layer
# =============================================================================
class GNNEncoderLayer(nn.Module):
    """One heterogeneous message-passing layer with physics-shaped edge weights."""

    def __init__(self, hidden_dim: int, couplings: Sequence[Tuple[str, str]],
                 coupling_init: Dict[str, Dict[str, float]], dropout: float = 0.0,
                 norm: str = "per_graph"):
        super().__init__()
        self.norm_mode = norm
        self.coupling_names = [c for c, _ in couplings]
        self.groups: List[str] = []
        for _, g in couplings:
            if g not in self.groups:
                self.groups.append(g)
        # for each group, the positions of its couplings in the one-hot block
        self.group_members = {g: [k for k, (_, gg) in enumerate(couplings) if gg == g]
                              for g in self.groups}
        self.coupling_group = dict(couplings)

        self.pp_flow_scale = nn.Parameter(torch.tensor(30.0))
        self.ap_flow_scale = nn.Parameter(torch.tensor(30.0))
        self.power_scale = nn.Parameter(torch.tensor(5.0))
        self.temp_scale = nn.Parameter(torch.tensor(30.0))
        self.ambient_scale = nn.Parameter(torch.tensor(1.0))
        self.cond_base = nn.Parameter(torch.tensor(2.0))
        self.coupling_strength = nn.ParameterDict({
            c: nn.Parameter(torch.tensor(float(coupling_init[g]["strength"])))
            for c, g in couplings})
        self.group_exponent_logit = nn.ParameterDict({
            g: nn.Parameter(torch.tensor(float(coupling_init[g]["exponent_logit"])))
            for g in self.groups})
        self.group_flow_scale = nn.ParameterDict({
            g: nn.Parameter(torch.tensor(float(coupling_init[g]["flow_scale"])))
            for g in self.groups})

        with warnings.catch_warnings():
            # Actuator and ambient nodes are inputs only and are never updated; PyG warns
            # about that on construction.
            warnings.filterwarnings("ignore", message="There exist node types")
            self.convs = HeteroConv({
                ("plant", "advects_to", "plant"): AdvectionConv(hidden_dim),
                ("actuator", "advects_to", "plant"): AlignedAdvectionConv(hidden_dim, temp_dim=16),
                ("actuator", "boundary", "plant"): SourceConv(hidden_dim),
                ("ambient", "boundary", "plant"): AdvectionConv(hidden_dim),
                ("plant", "conducts_to", "plant"): AdvectionConv(hidden_dim),
            }, aggr="sum")
        self.norm = LayerNorm(hidden_dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def flow_exponent(self, group: str) -> torch.Tensor:
        return 0.5 + 0.5 * torch.sigmoid(self.group_exponent_logit[group])

    def compute_edge_weights(self, edge_attr_dict):
        w = {}
        key = ("plant", "advects_to", "plant")
        if key in edge_attr_dict:
            w[key] = edge_attr_dict[key][:, 0:1] * (1.0 + F.softplus(self.pp_flow_scale))

        key = ("actuator", "advects_to", "plant")
        if key in edge_attr_dict:
            w[key] = edge_attr_dict[key][:, 0:1] * (1.0 + F.softplus(self.ap_flow_scale))

        key = ("actuator", "boundary", "plant")
        if key in edge_attr_dict:
            rate = edge_attr_dict[key][:, 0:1]
            is_power = edge_attr_dict[key][:, 1:2]
            power_w = 1.0 + F.softplus(self.power_scale)
            temp_w = rate * (1.0 + F.softplus(self.temp_scale))
            w[key] = is_power * power_w + (1.0 - is_power) * temp_w

        key = ("ambient", "boundary", "plant")
        if key in edge_attr_dict:
            n = edge_attr_dict[key].shape[0]
            w[key] = F.softplus(self.ambient_scale).expand(n, 1)

        key = ("plant", "conducts_to", "plant")
        if key in edge_attr_dict:
            w[key] = self._conduction_weight(edge_attr_dict[key])
        return w

    def _conduction_weight(self, ea: torch.Tensor) -> torch.Tensor:
        K = len(self.coupling_names)
        rate = ea[:, 0:1]
        onehot = [ea[:, 1 + k:2 + k] for k in range(K)]
        flow_src = ea[:, 1 + K:2 + K]
        flow_dst = ea[:, 2 + K:3 + K]
        base = (1.0 + F.softplus(self.cond_base)) * rate
        if K == 0:
            return base

        # per-coupling strength factors, applied in coupling order
        strength = [1.0 + F.softplus(self.coupling_strength[c]) * onehot[k]
                    for k, c in enumerate(self.coupling_names)]
        # group indicators and the flow-dependence mask
        is_group = {}
        for g in self.groups:
            members = self.group_members[g]
            acc = onehot[members[0]]
            for k in members[1:]:
                acc = acc + onehot[k]
            is_group[g] = acc
        is_flow_dep = is_group[self.groups[0]]
        for g in self.groups[1:]:
            is_flow_dep = is_flow_dep + is_group[g]

        g0 = self.groups[0]
        exponent = is_group[g0] * self.flow_exponent(g0)
        for g in self.groups[1:]:
            exponent = exponent + is_group[g] * self.flow_exponent(g)
        exponent = exponent + (1.0 - is_flow_dep) * 0.8

        scale_src = (flow_src + 1e-6) ** exponent
        scale_dst = (flow_dst + 1e-6) ** exponent
        ua = 2.0 * scale_src * scale_dst / (scale_src + scale_dst + 1e-6)

        flow_boost = 1.0 - is_flow_dep
        for g in self.groups:
            flow_boost = flow_boost + is_group[g] * (1.0 + F.softplus(self.group_flow_scale[g]) * ua)

        out = base
        for f in strength:
            out = out * f
        return out * flow_boost

    def forward(self, x_dict, edge_index_dict, edge_attr_dict, batch_size: int = 1,
                n_plant: Optional[int] = None):
        weights = self.compute_edge_weights(edge_attr_dict)
        out = self.convs(x_dict, edge_index_dict, edge_weight_dict=weights)
        if "plant" in out:
            h = out["plant"] + x_dict["plant"]
            h = graph_layer_norm(self.norm, h, batch_size,
                                 n_plant if n_plant is not None else h.shape[0] // batch_size,
                                 self.norm_mode)
            h = self.act(h)
            out["plant"] = self.dropout(h)
        out["actuator"] = x_dict["actuator"]
        out["ambient"] = x_dict["ambient"]
        return out


# =============================================================================
# Latent ODE
# =============================================================================
class LatentODEFunc(nn.Module):
    """dz/dt = s * (f(z) + sigmoid(G z) * P u), with LayerNorm on z."""

    def __init__(self, latent_dim: int, control_dim: int, hidden_layers: Sequence[int] = (64, 64)):
        super().__init__()
        self.latent_dim = latent_dim
        self.control_dim = control_dim
        layers, d = [], latent_dim
        for h in hidden_layers:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.SiLU()]
            d = h
        layers.append(nn.Linear(d, latent_dim))
        self.dynamics_net = nn.Sequential(*layers)
        self.control_proj = nn.Linear(control_dim, latent_dim)
        self.gate = nn.Linear(latent_dim, latent_dim)
        self.dz_scale = nn.Parameter(torch.tensor(0.5))
        self.input_norm = nn.LayerNorm(latent_dim)

    def forward(self, z: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        b, n, d = z.shape
        z_norm = self.input_norm(z)
        dz = self.dynamics_net(z_norm.view(b * n, d)).view(b, n, d)
        u_emb = self.control_proj(u).unsqueeze(1).expand(-1, n, -1)
        gate = torch.sigmoid(self.gate(z_norm))
        return self.dz_scale * (dz + gate * u_emb)


class RK4Integrator(nn.Module):
    """Classical RK4 over one step dt (per sample), split into ``substeps``."""

    def __init__(self, ode_func: LatentODEFunc, dt: float = 1.0, substeps: int = 4):
        super().__init__()
        self.ode_func = ode_func
        self.default_dt = dt
        self.substeps = substeps

    def forward(self, z: torch.Tensor, u: torch.Tensor, dt: Optional[torch.Tensor] = None):
        if dt is None:
            h = self.default_dt / self.substeps
        else:
            if dt.dim() == 0:
                dt = dt.unsqueeze(0)
            h = (dt / self.substeps).view(-1, 1, 1)
        for _ in range(self.substeps):
            k1 = self.ode_func(z, u)
            k2 = self.ode_func(z + 0.5 * h * k1, u)
            k3 = self.ode_func(z + 0.5 * h * k2, u)
            k4 = self.ode_func(z + h * k3, u)
            z = z + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return z


# =============================================================================
# Full model
# =============================================================================
class ThermalGNNODE(nn.Module):
    """GNN encoder + latent ODE + head predicting the temperature change per step."""

    def __init__(
        self,
        n_plant: int,
        n_actuator: int,
        control_actuator_idx: Sequence[int],
        n_loops: int,
        couplings: Sequence[Tuple[str, str]],
        coupling_init: Dict[str, Dict[str, float]],
        hidden_dim: int = 256,
        latent_dim: int = 128,
        num_gnn_layers: int = 4,
        ode_hidden: Sequence[int] = (256, 256),
        ode_dt: float = 1.0,
        ode_substeps: int = 4,
        dropout: float = 0.0,
        norm: str = "per_graph",
        mask_input: str = "observability",
    ):
        super().__init__()
        # Not a layer setting: tells graph builders what to put in the mask channel
        # of the plant features (see graph.mask_channel).
        self.mask_input = mask_input
        self.n_plant = n_plant
        self.n_actuator = n_actuator
        self.control_actuator_idx = list(control_actuator_idx)
        self.n_loops = n_loops
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        self.plant_proj = nn.Sequential(nn.Linear(3, hidden_dim), nn.GELU(),
                                        nn.Linear(hidden_dim, hidden_dim))
        self.actuator_proj = nn.Sequential(nn.Linear(2, hidden_dim), nn.GELU(),
                                           nn.Linear(hidden_dim, hidden_dim))
        self.ambient_proj = nn.Sequential(nn.Linear(1, hidden_dim), nn.GELU(),
                                          nn.Linear(hidden_dim, hidden_dim))
        self.gnn_layers = nn.ModuleList([
            GNNEncoderLayer(hidden_dim, couplings, coupling_init, dropout, norm)
            for _ in range(num_gnn_layers)])
        self.to_latent = nn.Linear(hidden_dim, latent_dim)
        control_dim = len(self.control_actuator_idx) + n_loops
        self.ode_func = LatentODEFunc(latent_dim, control_dim, hidden_layers=ode_hidden)
        self.integrator = RK4Integrator(self.ode_func, dt=ode_dt, substeps=ode_substeps)
        self.output_head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(),
            nn.Linear(hidden_dim // 2, 1))

    @property
    def norm_mode(self) -> str:
        return self.gnn_layers[0].norm_mode

    def set_norm_mode(self, mode: str) -> None:
        if mode not in ("per_graph", "batch"):
            raise ValueError(mode)
        for layer in self.gnn_layers:
            layer.norm_mode = mode

    def _batch_size(self, data) -> int:
        b = getattr(data["plant"], "batch", None)
        if b is not None:
            return int(b.max().item()) + 1
        return data["plant"].x.shape[0] // self.n_plant

    def encode_graph(self, data):
        """Return the latent state z (B, n_plant, latent) and controls u (B, control_dim)."""
        x = {
            "plant": self.plant_proj(data["plant"].x),
            "actuator": self.actuator_proj(data["actuator"].x),
            "ambient": self.ambient_proj(data["ambient"].x),
        }
        edge_index = {et: data[et].edge_index for et in data.edge_types}
        edge_attr = {et: data[et].edge_attr for et in data.edge_types
                     if getattr(data[et], "edge_attr", None) is not None}
        B = self._batch_size(data)
        for layer in self.gnn_layers:
            x = layer(x, edge_index, edge_attr, batch_size=B, n_plant=self.n_plant)

        z = self.to_latent(x["plant"].view(B, self.n_plant, self.hidden_dim))

        act = data["actuator"].x.view(B, self.n_actuator, 2)
        u_act = torch.cat([act[:, i, 0:1] for i in self.control_actuator_idx], dim=1)
        flow_x = data["flow"].x
        if getattr(data["flow"], "batch", None) is not None:
            flow_x = flow_x.view(B, self.n_loops)
        return z, torch.cat([u_act, flow_x], dim=1)

    def forward(self, data, dt: Optional[torch.Tensor] = None, return_latent: bool = False):
        """Predicted temperature change over dt, shape (B * n_plant,)."""
        z, u = self.encode_graph(data)
        z_next = self.integrator(z, u, dt=dt)
        B = z.shape[0]
        dT = self.output_head(z_next.view(B * self.n_plant, self.latent_dim)).squeeze(-1)
        return (dT, z_next) if return_latent else dT


def build_model(system: System, architecture: Optional[Architecture] = None,
                **overrides) -> ThermalGNNODE:
    """Create an untrained model for ``system`` (architecture from model.yaml unless given)."""
    a = (architecture or system.architecture).to_dict()
    a.update(overrides)
    return ThermalGNNODE(
        n_plant=system.n_plant,
        n_actuator=system.n_actuator,
        control_actuator_idx=[system.actuator_index[c] for c in system.controls],
        n_loops=len(system.loop_ids),
        couplings=[(c, system.coupling_group[c]) for c in system.coupling_names],
        coupling_init=system.coupling_init,
        **a,
    )
