"""Checkpoint format.

A checkpoint is a plain dict saved with ``torch.save`` and loadable with
``weights_only=True`` (no pickled code):

    format             "thermal_gnn_ode/1"
    architecture       dict (see system.Architecture), including mask_input
    system             System.signature(): node order, controls, loops, couplings
    state_dict         model parameters
    rate_std_per_node  tensor (n_plant,), the per-node dT/dt scale used in the loss
    meta               dict of strings / numbers (provenance, training info)
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch

from .model import ThermalGNNODE, build_model
from .system import Architecture, System

FORMAT = "thermal_gnn_ode/1"


def save_checkpoint(path: str, model: ThermalGNNODE, system: System,
                    architecture: Architecture, rate_std_per_node: Optional[torch.Tensor] = None,
                    meta: Optional[Dict[str, Any]] = None, extra: Optional[Dict[str, Any]] = None) -> None:
    ckpt = {
        "format": FORMAT,
        "architecture": architecture.to_dict(),
        "system": system.signature(),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "rate_std_per_node": None if rate_std_per_node is None
        else torch.as_tensor(rate_std_per_node, dtype=torch.float32).cpu(),
        "meta": dict(meta or {}),
    }
    if extra:
        ckpt.update(extra)
    torch.save(ckpt, path)


def check_compatible(ckpt: dict, system: System) -> None:
    sig, want = ckpt["system"], system.signature()
    diffs = [k for k in want if sig.get(k) != want[k]]
    if diffs:
        lines = [f"  {k}: checkpoint {sig.get(k)} vs config {want[k]}" for k in diffs]
        raise ValueError("checkpoint does not match the system config:\n" + "\n".join(lines))


def load_checkpoint(path: str, system: System, device="cpu", norm: Optional[str] = None,
                    dropout: float = 0.0) -> Tuple[ThermalGNNODE, dict]:
    """Build the model for ``system`` and load weights.

    ``norm`` overrides the LayerNorm mode ("per_graph" or "batch"); by default
    the one in model.yaml is used.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("format") != FORMAT:
        raise ValueError(f"{path}: not a {FORMAT} checkpoint "
                         f"(legacy files: scripts/convert_legacy.py)")
    check_compatible(ckpt, system)
    if "mask_input" not in ckpt["architecture"]:
        raise ValueError(f"{path}: the checkpoint does not record architecture.mask_input "
                         f"(what the mask channel held during training); re-create it")
    arch = Architecture(**ckpt["architecture"])
    arch.dropout = dropout
    arch.norm = norm or system.architecture.norm
    model = build_model(system, arch)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device), ckpt
