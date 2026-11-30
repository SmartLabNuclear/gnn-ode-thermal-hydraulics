"""Capture reference outputs from the ORIGINAL (pre-generalisation) SAM code.

The generalised package must reproduce these numbers. This script imports the
original bundle read-only; it never writes inside it.

    python tests/reference/make_reference_legacy.py --legacy-dir /path/to/clean_sam

Runs on CPU only. Output: tests/reference/sam_legacy_reference.npz
"""
import argparse
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--legacy-dir", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "sam_legacy_reference.npz"))
    ap.add_argument("--n-forecast-files", type=int, default=2)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    legacy = os.path.abspath(args.legacy_dir)
    sys.path.insert(0, legacy)
    import forecasting_rollout as fr
    from gnn_ode_v8_velocity import create_gnn_ode_velocity_model
    from optimized_gnn_velocity import OptimizedGraphBuilderVelocity, PhysicsScaler, ScalerConfig
    from torch_geometric.data import Batch

    dev = torch.device("cpu")
    with open(os.path.join(legacy, "full_final_topology.yaml")) as f:
        topo = yaml.safe_load(f)
    with open(os.path.join(legacy, "full_final_signal_map.yaml")) as f:
        sm = yaml.safe_load(f)["signal_map"]["SAM"]
    sm = {k: v for k, v in sm.items() if not k.startswith("_")}

    plant_ids = [n["id"] for n in topo["nodes"] if n["ntype"] == "plant"]
    n_plant = len(plant_ids)
    n_act = len([n for n in topo["nodes"] if n["ntype"] == "actuator"])
    missing_idx = [plant_ids.index(m) for m in fr.MISSING_NODE_IDS]
    observed_idx = [i for i in range(n_plant) if i not in missing_idx]

    ckpt = torch.load(os.path.join(legacy, "weights_gnn_ode_partial_seq64",
                                   "gnn_ode_velocity_best_maxseq.pt"),
                      map_location="cpu", weights_only=False)
    cfg = ckpt["config"]

    def make_model(dropout=0.0):
        m = create_gnn_ode_velocity_model(
            n_plant=n_plant, n_actuator=n_act, hidden_dim=cfg["hidden_dim"],
            latent_dim=cfg["latent_dim"], num_gnn_layers=cfg["num_gnn_layers"],
            ode_hidden=cfg["ode_hidden"], dt=cfg["ode_dt"], substeps=cfg["ode_substeps"],
            dropout=dropout)
        m.load_state_dict(ckpt["model"])
        return m

    model = make_model().eval()
    scaler = PhysicsScaler(ScalerConfig(velocity_scale=cfg["velocity_scale"]))
    builder = OptimizedGraphBuilderVelocity(topo, scaler)
    est = fr.load_estimator(os.path.join(legacy, "missing_nodes_estimator_v2.npz"))

    with open(os.path.join(legacy, "weights_gnn_ode_partial_seq64", "test_files.txt")) as f:
        test_files = [l.strip() for l in f if l.strip()]

    out = {}

    # ---- 1. evaluation loader + estimator (numpy) + one graph --------------------------
    T, act, flow, _, tarr = fr.load_test_data(test_files[0], topo, sm)
    out["eval_T"] = T
    out["eval_time"] = tarr
    for k, v in act.items():
        out[f"eval_act_{k}"] = v
    for k, v in flow.items():
        out[f"eval_flow_{k}"] = v

    def ctx_at(t):
        a = {k: v[t] for k, v in act.items()}
        fl = {k: v[t] for k, v in flow.items()}
        return a, fl, {"PWR": a.get("PWR", 0.0), "FM1": fl["L1"], "FM2": fl["L2"], "FM3": fl["L3"]}

    est_ts = [1, 50, 100, 200, len(T) - 2]
    est_out = []
    for t in est_ts:
        a, fl, c = ctx_at(t)
        est_out.append(fr.estimate_missing(T[t].copy(), est, act_data_t=a, context_raw=c))
    out["est_ts"] = np.array(est_ts)
    out["est_out"] = np.stack(est_out)

    t = 100
    a, fl, c = ctx_at(t)
    Ts = fr.estimate_missing(T[t].copy(), est, act_data_t=a, context_raw=c)
    a0, fl0, c0 = ctx_at(t - 1)
    Tp = fr.estimate_missing(T[t - 1].copy(), est, act_data_t=a0, context_raw=c0)
    vel = (Ts - Tp) / (tarr[t] - tarr[t - 1])
    g = builder.build_graph(Ts, np.ones(n_plant, np.float32), a, fl, dT_dt=vel)
    for nt in g.node_types:
        out[f"graph_x_{nt}"] = g[nt].x.numpy()
    for et in g.edge_types:
        key = "__".join(et)
        out[f"graph_ei_{key}"] = g[et].edge_index.numpy()
        out[f"graph_ea_{key}"] = g[et].edge_attr.numpy()
    with torch.no_grad():
        out["single_dT"] = model(g, dt=torch.tensor([1.0])).numpy()

    # ---- 2. batched forward (LayerNorm statistics pooled over the batch) ----------------
    graphs, dts = [], []
    for t in [20, 60, 100, 140, 180, 220]:
        a, fl, c = ctx_at(t)
        Ts = fr.estimate_missing(T[t].copy(), est, act_data_t=a, context_raw=c)
        graphs.append(builder.build_graph(Ts, np.ones(n_plant, np.float32), a, fl,
                                          dT_dt=np.linspace(-0.5, 0.5, n_plant)))
        dts.append(float(tarr[t + 1] - tarr[t]))
    bg = Batch.from_data_list(graphs)
    with torch.no_grad():
        out["batch_dT"] = model(bg, dt=torch.tensor(dts)).numpy()
        out["batch_single_dT"] = np.stack([
            model(gg, dt=torch.tensor([d])).numpy() for gg, d in zip(graphs, dts)])
    out["batch_dts"] = np.array(dts, np.float32)

    # ---- 3. forecasts (deterministic, batch 1) -----------------------------------------
    t0 = time.time()
    n_fc_files = []
    fcs, gts, origins = [], [], []
    for fp in test_files[: args.n_forecast_files]:
        T, act, flow, _, tarr = fr.load_test_data(fp, topo, sm)
        f_, g_, o_ = fr.run_validation(model, builder, T, act, flow, tarr, est, plant_ids,
                                       missing_idx, observed_idx, dev, verbose=False)
        fcs += f_
        gts += g_
        origins += o_
        n_fc_files.append(len(f_))
    out["fc_seconds"] = np.array([time.time() - t0])
    out["fc_counts"] = np.array(n_fc_files)
    out["fc_origins"] = np.array(origins)
    out["fc_lengths"] = np.array([x.shape[0] for x in fcs])
    L = max(x.shape[0] for x in fcs)
    pad = np.full((len(fcs), L, n_plant), np.nan, np.float32)
    for i, x in enumerate(fcs):
        pad[i, : x.shape[0]] = x
    out["fc"] = pad
    print(f"forecasts: {len(fcs)} in {out['fc_seconds'][0]:.1f} s")

    np.savez_compressed(args.out, **out)
    print("saved", args.out, f"({os.path.getsize(args.out) / 1e6:.2f} MB)")
    print("single_dT[:5]", out["single_dT"][:5])


if __name__ == "__main__":
    main()
