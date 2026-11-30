"""Convert checkpoints and estimators from the original (pre-release) code.

The original model hard-coded two heat exchangers and one heater:

    cond_hx1, cond_hx2, cond_heater            -> coupling_strength.<HX1|HX2|heater>
    cond_flow_exponent_logit, cond_flow_scale  -> group_*.<hx group>
    cond_heater_flow_exponent_logit, cond_heater_flow_scale -> group_*.<heater group>

and its conduction edge attributes were [rate, is_hx1, is_hx2, is_heater, f_src, f_dst],
so the system config must declare the couplings in the order hx1, hx2, heater.

    python scripts/convert_legacy.py --config configs/sam_tff \
        --checkpoint old/gnn_ode_velocity_best_maxseq.pt --out weights/sam_tff/model.pt \
        --estimator old/missing_nodes_estimator_v2.npz --estimator-out weights/sam_tff/estimator.json

Legacy files are pickles: only convert files you trust.
"""
import argparse
import hashlib
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thermal_gnn_ode import System, build_model  # noqa: E402
from thermal_gnn_ode.checkpoint import save_checkpoint  # noqa: E402
from thermal_gnn_ode.estimator import FORMAT as EST_FORMAT, MissingNodeEstimator  # noqa: E402
from thermal_gnn_ode.system import Architecture  # noqa: E402


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def convert_checkpoint(args, system):
    names = [args.hx1, args.hx2, args.heater]
    if system.coupling_names != names:
        sys.exit(f"config couplings {system.coupling_names} must be exactly {names} (legacy order)")
    groups = {c: system.coupling_group[c] for c in names}
    if groups[args.hx1] != groups[args.hx2] or groups[args.heater] == groups[args.hx1]:
        sys.exit(f"legacy layout needs {args.hx1}/{args.hx2} in one group and {args.heater} in another")
    g_hx, g_heater = groups[args.hx1], groups[args.heater]
    rename = {
        "cond_hx1": f"coupling_strength.{args.hx1}",
        "cond_hx2": f"coupling_strength.{args.hx2}",
        "cond_heater": f"coupling_strength.{args.heater}",
        "cond_flow_exponent_logit": f"group_exponent_logit.{g_hx}",
        "cond_heater_flow_exponent_logit": f"group_exponent_logit.{g_heater}",
        "cond_flow_scale": f"group_flow_scale.{g_hx}",
        "cond_heater_flow_scale": f"group_flow_scale.{g_heater}",
    }

    old = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if list(old.get("plant_ids", system.plant_ids)) != system.plant_ids:
        sys.exit(f"legacy plant order {old['plant_ids']} != config {system.plant_ids}")
    sd = {}
    for k, v in old["model"].items():
        head, _, last = k.rpartition(".")
        if head.startswith("gnn_layers.") and last in rename:
            k = f"{head}.{rename[last]}"
        sd[k] = v
    cfg = old.get("config", {})
    arch = Architecture(hidden_dim=cfg["hidden_dim"], latent_dim=cfg["latent_dim"],
                        num_gnn_layers=cfg["num_gnn_layers"], ode_hidden=list(cfg["ode_hidden"]),
                        ode_dt=cfg["ode_dt"], ode_substeps=cfg["ode_substeps"], dropout=0.0,
                        norm="batch", mask_input="all_ones")
    if abs(cfg.get("velocity_scale", 2.0) - system.scaling.velocity_scale) > 0:
        sys.exit("velocity_scale in the checkpoint differs from model.yaml")
    model = build_model(system, arch)
    model.load_state_dict(sd, strict=True)

    rate_std = old.get("rate_std_per_node")
    meta = {
        "converted_from": os.path.basename(args.checkpoint),
        "source_md5": md5(args.checkpoint),
        "epoch": int(old.get("epoch", -1)),
        "trained_norm": "batch",
        "trained_dropout": float(cfg.get("dropout", 0.0)),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    save_checkpoint(args.out, model, system, arch,
                    rate_std_per_node=None if rate_std is None else torch.as_tensor(np.asarray(rate_std)),
                    meta=meta)
    n = sum(p.numel() for p in model.parameters())
    print(f"checkpoint: {args.checkpoint} -> {args.out} ({n:,} parameters, "
          f"{os.path.getsize(args.out) / 1e6:.1f} MB)")


def convert_estimator(args, system):
    d = np.load(args.estimator, allow_pickle=True)
    if int(d["version"][0]) != 2:
        sys.exit("only v2 (context-aware) estimators are supported")
    cmap = dict(kv.split("=") for kv in args.context_map.split(","))
    keys = [cmap.get(str(k), str(k)) for k in d["context_keys"]]
    nodes = {}
    for h in [str(x) for x in d["missing_node_ids"]]:
        idx = d[f"{h}_neighbor_indices"]
        akeys = list(d[f"{h}_neighbor_actuator_keys"])
        nbrs = [system.plant_ids[i] if i >= 0 else str(akeys[j]) for j, i in enumerate(idx)]
        if system.plant_ids[int(d[f"{h}_missing_index"][0])] != h:
            sys.exit(f"{h}: missing_index does not match the config's plant order")
        n_nbr = int(d[f"{h}_n_neighbors"][0])
        w = d[f"{h}_weights"]
        nodes[h] = {
            "neighbors": nbrs,
            "neighbor_weights": [float(x) for x in w[:n_nbr]],
            "context_weights": [float(x) for x in w[n_nbr:]],
            "bias": float(d[f"{h}_bias"][0]),
            "val_r2": float(d[f"{h}_r2_val"][0]),
        }
    spec = {
        "format": EST_FORMAT,
        "context_keys": keys,
        "context_means": [float(x) for x in d["ctx_means"]],
        "context_stds": [float(x) for x in d["ctx_stds"]],
        "nodes": nodes,
        "meta": {"converted_from": os.path.basename(args.estimator),
                 "source_md5": md5(args.estimator)},
    }
    est = MissingNodeEstimator(system, spec)    # validates against the config
    os.makedirs(os.path.dirname(os.path.abspath(args.estimator_out)), exist_ok=True)
    est.save(args.estimator_out)
    print(f"estimator: {args.estimator} -> {args.estimator_out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint")
    ap.add_argument("--out")
    ap.add_argument("--estimator")
    ap.add_argument("--estimator-out")
    ap.add_argument("--hx1", default="HX1")
    ap.add_argument("--hx2", default="HX2")
    ap.add_argument("--heater", default="heater")
    ap.add_argument("--context-map", default="PWR=PWR,FM1=L1,FM2=L2,FM3=L3",
                    help="legacy context key -> actuator/loop id")
    args = ap.parse_args()
    system = System.load(args.config)
    if args.checkpoint:
        convert_checkpoint(args, system)
    if args.estimator:
        convert_estimator(args, system)


if __name__ == "__main__":
    main()
