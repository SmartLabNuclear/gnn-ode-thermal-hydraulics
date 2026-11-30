"""System definition: topology + signal map + model settings, loaded and validated.

A system lives in one directory with three files:

    topology.yaml   nodes, edges, loops, couplings, materials
    signals.yaml    data column for every plant node, actuator and loop
    model.yaml      scaling, control order, hidden nodes, estimator inputs, architecture

``System.load(dir)`` reads them, checks them against each other and exposes the
derived quantities (node orderings, coupling groups, effective volumes, ...).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

PLANT, ACTUATOR, AMBIENT = "plant", "actuator", "ambient"
NODE_TYPES = (PLANT, ACTUATOR, AMBIENT)

# (source type, relation, destination type) -> allowed
EDGE_TYPES: Tuple[Tuple[str, str, str], ...] = (
    (PLANT, "advects_to", PLANT),
    (ACTUATOR, "advects_to", PLANT),
    (PLANT, "conducts_to", PLANT),
    (ACTUATOR, "boundary", PLANT),
    (AMBIENT, "boundary", PLANT),
)
ACTUATOR_VARIABLES = ("power", "temperature")


class ConfigError(ValueError):
    """Raised when the system files are inconsistent."""


@dataclass
class Scaling:
    T_min: float = 280.0
    T_max: float = 450.0
    P_min: float = 0.0
    P_max: float = 17000.0
    flow_min: float = 0.0
    flow_max: float = 0.2
    velocity_scale: float = 2.0


@dataclass
class Architecture:
    hidden_dim: int = 256
    latent_dim: int = 128
    num_gnn_layers: int = 4
    ode_hidden: List[int] = field(default_factory=lambda: [256, 256])
    ode_dt: float = 1.0
    ode_substeps: int = 4
    dropout: float = 0.0
    norm: str = "per_graph"
    # What the model receives in the mask channel of the plant-node features:
    #   "observability"  the observability mask m_i (0 for hidden nodes, 1 otherwise)
    #   "all_ones"       1 for every node
    mask_input: str = "observability"

    def to_dict(self) -> Dict[str, Any]:
        return dict(hidden_dim=self.hidden_dim, latent_dim=self.latent_dim,
                    num_gnn_layers=self.num_gnn_layers, ode_hidden=list(self.ode_hidden),
                    ode_dt=self.ode_dt, ode_substeps=self.ode_substeps,
                    dropout=self.dropout, norm=self.norm, mask_input=self.mask_input)


MASK_INPUTS = ("observability", "all_ones")


@dataclass
class Signals:
    time_column: str
    start_time: Optional[float]
    plant: Dict[str, Any]
    actuators: Dict[str, Any]
    loops: Dict[str, Any]
    display_names: Dict[str, str]


def _read_yaml(path: str) -> dict:
    with open(path) as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping at top level")
    return data


class System:
    """A validated system definition."""

    def __init__(self, topology: dict, signals: dict, model: dict, source: str = "<dict>"):
        self.source = source
        self.topology = topology
        self._parse_topology(topology)
        self._parse_model(model)
        self._parse_signals(signals)

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, directory: str, signals: str = "signals.yaml") -> "System":
        """Load ``topology.yaml``, ``model.yaml`` and a signal map from ``directory``.

        ``signals`` may name another file in the directory (for a second data
        source) or be an absolute path.
        """
        sig_path = signals if os.path.isabs(signals) else os.path.join(directory, signals)
        return cls(_read_yaml(os.path.join(directory, "topology.yaml")),
                   _read_yaml(sig_path),
                   _read_yaml(os.path.join(directory, "model.yaml")),
                   source=os.path.abspath(directory))

    # ----------------------------------------------------------------- topology
    def _parse_topology(self, topo: dict) -> None:
        nodes = topo.get("nodes") or []
        edges = topo.get("edges") or []
        self.loop_ids: List[str] = list(topo.get("loops") or [])
        if len(set(self.loop_ids)) != len(self.loop_ids):
            raise ConfigError("duplicate loop ids")

        self.nodes: Dict[str, dict] = {}
        for n in nodes:
            nid = n.get("id")
            if not nid:
                raise ConfigError(f"node without id: {n}")
            if nid in self.nodes:
                raise ConfigError(f"duplicate node id '{nid}'")
            if n.get("ntype") not in NODE_TYPES:
                raise ConfigError(f"node '{nid}': ntype must be one of {NODE_TYPES}")
            loop = n.get("loop")
            if loop is not None and loop not in self.loop_ids:
                raise ConfigError(f"node '{nid}': loop '{loop}' is not in `loops`")
            self.nodes[nid] = n

        self.plant_ids = [i for i, n in self.nodes.items() if n["ntype"] == PLANT]
        self.actuator_ids = [i for i, n in self.nodes.items() if n["ntype"] == ACTUATOR]
        self.ambient_ids = [i for i, n in self.nodes.items() if n["ntype"] == AMBIENT]
        if not self.plant_ids:
            raise ConfigError("no plant nodes")
        if len(self.ambient_ids) != 1:
            raise ConfigError("exactly one ambient node is supported")
        for aid in self.actuator_ids:
            if self.nodes[aid].get("variable") not in ACTUATOR_VARIABLES:
                raise ConfigError(f"actuator '{aid}': variable must be one of {ACTUATOR_VARIABLES}")
        self.plant_index = {nid: i for i, nid in enumerate(self.plant_ids)}
        self.actuator_index = {nid: i for i, nid in enumerate(self.actuator_ids)}
        self.node_loop = {nid: n.get("loop") for nid, n in self.nodes.items()}

        # Couplings: ordered names, each with a group; groups ordered by first use.
        couplings = topo.get("couplings") or {}
        self.coupling_names: List[str] = []
        self.coupling_group: Dict[str, str] = {}
        for name, spec in couplings.items():
            name = str(name)
            if "." in name or not name:
                raise ConfigError(f"coupling name '{name}' may not be empty or contain '.'")
            group = str((spec or {}).get("group", name))
            if "." in group:
                raise ConfigError(f"coupling group '{group}' may not contain '.'")
            self.coupling_names.append(name)
            self.coupling_group[name] = group
        self.coupling_groups: List[str] = []
        for name in self.coupling_names:
            if self.coupling_group[name] not in self.coupling_groups:
                self.coupling_groups.append(self.coupling_group[name])

        # Edges
        self.edges: List[dict] = []
        for e in edges:
            src, dst, rel = e.get("src"), e.get("dst"), e.get("rtype")
            for end in (src, dst):
                if end not in self.nodes:
                    raise ConfigError(f"edge {src}->{dst}: unknown node '{end}'")
            key = (self.nodes[src]["ntype"], rel, self.nodes[dst]["ntype"])
            if key not in EDGE_TYPES:
                raise ConfigError(f"edge {src}->{dst}: relation {key} is not supported; "
                                  f"allowed: {EDGE_TYPES}")
            if rel == "advects_to":
                loop = e.get("loop") or self.node_loop.get(src)
                if loop not in self.loop_ids:
                    raise ConfigError(f"edge {src}->{dst}: advection needs a known `loop`")
            coupling = e.get("coupling")
            if coupling is not None:
                if rel != "conducts_to":
                    raise ConfigError(f"edge {src}->{dst}: `coupling` only applies to conducts_to")
                if coupling not in self.coupling_group:
                    raise ConfigError(f"edge {src}->{dst}: unknown coupling '{coupling}'")
            self.edges.append(e)

        # Effective volumes (solid nodes scaled by their volumetric heat capacity).
        fluid = topo.get("fluid") or {"rho": 1000.0, "cp": 4186.0}
        materials = topo.get("materials") or {}
        self.volume: Dict[str, float] = {}
        for nid in self.plant_ids:
            n = self.nodes[nid]
            v = n.get("volume", 1e-4)
            mat = n.get("material")
            if mat is not None:
                if mat not in materials:
                    raise ConfigError(f"node '{nid}': unknown material '{mat}'")
                m = materials[mat]
                v = v * ((m["rho"] * m["cp"]) / (fluid["rho"] * fluid["cp"]))
            self.volume[nid] = v

    # -------------------------------------------------------------------- model
    def _parse_model(self, model: dict) -> None:
        self.scaling = Scaling(**(model.get("scaling") or {}))
        self.ambient_temperature = float(model.get("ambient_temperature", 293.0))

        self.controls: List[str] = list(model.get("controls") or self.actuator_ids)
        for c in self.controls:
            if c not in self.actuator_index:
                raise ConfigError(f"controls: '{c}' is not an actuator")
        if len(set(self.controls)) != len(self.controls):
            raise ConfigError("controls: duplicate entries")

        hidden = model.get("hidden_nodes") or {}
        self.hidden_nodes: Dict[str, List[str]] = {}
        for h, nbrs in hidden.items():
            if h not in self.plant_index:
                raise ConfigError(f"hidden_nodes: '{h}' is not a plant node")
            for nb in nbrs or []:
                if nb in hidden:
                    raise ConfigError(f"hidden_nodes: '{h}' uses hidden node '{nb}' as a neighbour")
                if nb not in self.plant_index and nb not in self.actuator_index:
                    raise ConfigError(f"hidden_nodes: neighbour '{nb}' of '{h}' is unknown")
            self.hidden_nodes[h] = list(nbrs or [])
        self.hidden_ids = list(self.hidden_nodes)
        self.hidden_indices = [self.plant_index[h] for h in self.hidden_ids]
        self.observed_indices = [i for i in range(len(self.plant_ids))
                                 if i not in self.hidden_indices]
        # Observability mask m_i: 1 for instrumented plant nodes, 0 for hidden ones.
        self.observability_mask = np.ones(len(self.plant_ids), dtype=np.float32)
        self.observability_mask[self.hidden_indices] = 0.0

        self.estimator_context: List[str] = list(model.get("estimator_context") or [])
        for k in self.estimator_context:
            if k not in self.actuator_index and k not in self.loop_ids:
                raise ConfigError(f"estimator_context: '{k}' is neither an actuator nor a loop")

        self.architecture = Architecture(**(model.get("architecture") or {}))
        if self.architecture.norm not in ("per_graph", "batch"):
            raise ConfigError("architecture.norm must be 'per_graph' or 'batch'")
        if self.architecture.mask_input not in MASK_INPUTS:
            raise ConfigError(f"architecture.mask_input must be one of {MASK_INPUTS}")

        init = model.get("coupling_init") or {}
        default = {"strength": 4.0, "exponent_logit": 1.4, "flow_scale": 2.0}
        default.update(init.get("default") or {})
        self.coupling_init: Dict[str, Dict[str, float]] = {}
        for g in self.coupling_groups:
            d = dict(default)
            d.update(init.get(g) or {})
            self.coupling_init[g] = d

    # ------------------------------------------------------------------ signals
    def _parse_signals(self, sig: dict) -> None:
        plant = sig.get("plant") or {}
        actuators = sig.get("actuators") or {}
        loops = sig.get("loops") or {}
        for nid in self.plant_ids:
            if nid not in plant:
                raise ConfigError(f"signals: plant node '{nid}' has no entry")
            if plant[nid] is None and nid not in self.hidden_nodes:
                raise ConfigError(f"signals: '{nid}' is null but not a hidden node")
        for aid in self.actuator_ids:
            if actuators.get(aid) is None:
                raise ConfigError(f"signals: actuator '{aid}' has no column")
        for lid in self.loop_ids:
            if loops.get(lid) is None:
                raise ConfigError(f"signals: loop '{lid}' has no flow column")
        extra = (set(plant) - set(self.plant_ids)) | (set(actuators) - set(self.actuator_ids)) \
            | (set(loops) - set(self.loop_ids))
        if extra:
            raise ConfigError(f"signals: entries for unknown ids {sorted(extra)}")
        st = sig.get("start_time", None)
        self.signals = Signals(
            time_column=sig.get("time_column", "time"),
            start_time=None if st is None else float(st),
            plant=plant, actuators=actuators, loops=loops,
            display_names=dict(sig.get("display_names") or {}),
        )

    # ------------------------------------------------------------------ helpers
    @property
    def n_plant(self) -> int:
        return len(self.plant_ids)

    @property
    def n_actuator(self) -> int:
        return len(self.actuator_ids)

    def display_name(self, nid: str) -> str:
        return self.signals.display_names.get(nid, nid)

    def signature(self) -> Dict[str, Any]:
        """What a trained checkpoint depends on; stored in checkpoints and checked on load."""
        return {
            "plant_ids": list(self.plant_ids),
            "actuator_ids": list(self.actuator_ids),
            "controls": list(self.controls),
            "loops": list(self.loop_ids),
            "couplings": [[c, self.coupling_group[c]] for c in self.coupling_names],
        }

    def summary(self) -> str:
        n_edges = len(self.edges)
        return (f"{self.n_plant} plant nodes ({len(self.hidden_ids)} hidden), "
                f"{self.n_actuator} actuators, {len(self.loop_ids)} loops, "
                f"{len(self.coupling_names)} couplings in {len(self.coupling_groups)} groups, "
                f"{n_edges} edges")
