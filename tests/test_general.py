"""The package on a system other than the SAM facility (no data or weights needed).

Synthetic two-loop system: a heater loop and a cooler loop joined by two heat
exchangers in one group, a heater film coupling in another group, one plain
conduction edge, actuators listed in the opposite order to `controls`, and one
hidden node with a plant and an actuator neighbour.
"""
import copy
import os
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from thermal_gnn_ode import (ConfigError, GraphBuilder, System, build_model,  # noqa: E402
                             load_checkpoint, save_checkpoint)
from thermal_gnn_ode.estimator import fit  # noqa: E402
from thermal_gnn_ode.forecast import forecast_from_snapshot  # noqa: E402

TOPO = {
    "loops": ["A", "B"],
    "materials": {"steel": {"rho": 7850.0, "cp": 500.0}},
    "couplings": {"hxa": {"group": "hx"}, "hxb": {"group": "hx"}, "film": {"group": "heater"}},
    "nodes": [
        {"id": "rod", "ntype": "plant", "loop": "A", "volume": 1e-4, "material": "steel"},
        {"id": "a1", "ntype": "plant", "loop": "A", "volume": 2e-4},
        {"id": "a2", "ntype": "plant", "loop": "A", "volume": 1e-4},
        {"id": "hxa_A", "ntype": "plant", "loop": "A", "volume": 5e-5},
        {"id": "hxb_A", "ntype": "plant", "loop": "A", "volume": 5e-5},
        {"id": "hxa_B", "ntype": "plant", "loop": "B", "volume": 5e-5},
        {"id": "hxb_B", "ntype": "plant", "loop": "B", "volume": 5e-5},
        {"id": "b_out", "ntype": "plant", "loop": "B", "volume": 3e-5},
        {"id": "air", "ntype": "ambient"},
        {"id": "Tin", "ntype": "actuator", "loop": "B", "variable": "temperature"},
        {"id": "Q", "ntype": "actuator", "variable": "power"},
    ],
    "edges": [
        {"src": "a1", "dst": "a2", "rtype": "advects_to", "loop": "A"},
        {"src": "a2", "dst": "hxa_A", "rtype": "advects_to"},
        {"src": "hxa_A", "dst": "hxb_A", "rtype": "advects_to"},
        {"src": "hxb_A", "dst": "a1", "rtype": "advects_to"},
        {"src": "Tin", "dst": "hxb_B", "rtype": "advects_to"},
        {"src": "hxb_B", "dst": "hxa_B", "rtype": "advects_to"},
        {"src": "hxa_B", "dst": "b_out", "rtype": "advects_to"},
        {"src": "rod", "dst": "a1", "rtype": "conducts_to", "coupling": "film"},
        {"src": "a1", "dst": "rod", "rtype": "conducts_to", "coupling": "film"},
        {"src": "hxa_A", "dst": "hxa_B", "rtype": "conducts_to", "coupling": "hxa"},
        {"src": "hxa_B", "dst": "hxa_A", "rtype": "conducts_to", "coupling": "hxa"},
        {"src": "hxb_A", "dst": "hxb_B", "rtype": "conducts_to", "coupling": "hxb"},
        {"src": "hxb_B", "dst": "hxb_A", "rtype": "conducts_to", "coupling": "hxb"},
        {"src": "a2", "dst": "a1", "rtype": "conducts_to"},
        {"src": "Q", "dst": "rod", "rtype": "boundary"},
        {"src": "air", "dst": "a1", "rtype": "boundary"},
        {"src": "air", "dst": "b_out", "rtype": "boundary"},
    ],
}
SIGNALS = {
    "time_column": "t",
    "plant": {"rod": "c0", "a1": "c1", "a2": "c2", "hxa_A": "c3", "hxb_A": "c4",
              "hxa_B": "c5", "hxb_B": None, "b_out": "c7"},
    "actuators": {"Tin": "tin", "Q": "q"},
    "loops": {"A": "fa", "B": "fb"},
}
MODEL = {
    "scaling": {"T_min": 280.0, "T_max": 400.0, "P_max": 5000.0, "flow_max": 0.5},
    "controls": ["Q", "Tin"],
    "hidden_nodes": {"hxb_B": ["Tin", "hxa_B"]},
    "estimator_context": ["Q", "A", "B"],
    "architecture": {"hidden_dim": 32, "latent_dim": 16, "num_gnn_layers": 2,
                     "ode_hidden": [32], "ode_substeps": 2},
}


def make(topo=TOPO, signals=SIGNALS, model=MODEL):
    return System(copy.deepcopy(topo), copy.deepcopy(signals), copy.deepcopy(model))


def random_state(s, rng):
    T = rng.uniform(300, 360, s.n_plant).astype(np.float32)
    act = {"Tin": float(rng.uniform(290, 300)), "Q": float(rng.uniform(1000, 4000))}
    flows = {"A": float(rng.uniform(0.05, 0.3)), "B": float(rng.uniform(0.05, 0.3))}
    return T, act, flows


def test_system_derived_quantities():
    s = make()
    assert s.plant_ids[0] == "rod" and s.n_plant == 8 and s.actuator_ids == ["Tin", "Q"]
    assert s.coupling_groups == ["hx", "heater"]
    assert np.isclose(s.volume["rod"], 1e-4 * 7850 * 500 / (1000 * 4186))
    assert s.hidden_indices == [6]
    assert len(s.observed_indices) == 7


def test_graph_and_model_shapes():
    s = make()
    b = GraphBuilder(s)
    rng = np.random.default_rng(0)
    T, act, flows = random_state(s, rng)
    g = b.build_graph(T, np.ones(s.n_plant), act, flows, dT_dt=np.zeros(s.n_plant))
    ea = g["plant", "conducts_to", "plant"].edge_attr
    assert ea.shape == (7, 1 + 3 + 2)
    # one-hot columns in coupling order: hxa, hxb, film; plain edge has none
    assert ea[:, 1:4].sum(dim=1).tolist() == [1, 1, 1, 1, 1, 1, 0]
    model = build_model(s).eval()
    with torch.no_grad():
        dT = model(g, dt=torch.tensor([1.0]))
    assert dT.shape == (8,) and torch.isfinite(dT).all()
    assert model.ode_func.control_dim == 2 + 2


def test_controls_follow_ids_not_order():
    s = make()
    b = GraphBuilder(s)
    model = build_model(s)
    T, act, flows = random_state(s, np.random.default_rng(1))
    g = b.build_graph(T, np.ones(s.n_plant), act, flows)
    _, u = model.encode_graph(g)
    sc = s.scaling
    expected = [(act["Q"] - sc.P_min) / (sc.P_max - sc.P_min + 1e-8),
                (act["Tin"] - sc.T_min) / (sc.T_max - sc.T_min),
                (flows["A"] - sc.flow_min) / (sc.flow_max - sc.flow_min + 1e-8),
                (flows["B"] - sc.flow_min) / (sc.flow_max - sc.flow_min + 1e-8)]
    np.testing.assert_allclose(u[0].detach().numpy(), expected, rtol=1e-6)


def test_per_graph_norm_is_batch_invariant():
    from torch_geometric.data import Batch
    s = make()
    b = GraphBuilder(s)
    torch.manual_seed(0)
    model = build_model(s).eval()
    rng = np.random.default_rng(2)
    graphs = [b.build_graph(*random_state(s, rng)[:1], np.ones(s.n_plant),
                            *random_state(s, rng)[1:]) for _ in range(5)]
    dts = torch.rand(5) + 0.5
    with torch.no_grad():
        batched = model(Batch.from_data_list(graphs), dt=dts).view(5, -1)
        single = torch.stack([model(g, dt=dts[i:i + 1]) for i, g in enumerate(graphs)])
    torch.testing.assert_close(batched, single, rtol=0, atol=1e-6)


def test_checkpoint_roundtrip_and_mismatch():
    s = make()
    model = build_model(s)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.pt")
        save_checkpoint(p, model, s, s.architecture, rate_std_per_node=torch.ones(s.n_plant))
        m2, ck = load_checkpoint(p, s)
        for (k, v), (k2, v2) in zip(model.state_dict().items(), m2.state_dict().items()):
            assert k == k2 and torch.equal(v, v2)
        other = copy.deepcopy(MODEL)
        other["controls"] = ["Tin", "Q"]
        try:
            load_checkpoint(p, make(model=other))
        except ValueError as e:
            assert "controls" in str(e)
        else:
            raise AssertionError("mismatched controls were not detected")


def test_mask_channel_follows_model():
    from thermal_gnn_ode.graph import mask_channel
    s = make()
    m = s.observability_mask
    assert m[s.hidden_indices].tolist() == [0.0] and m.sum() == s.n_plant - 1
    assert mask_channel(s, "observability").tolist() == m.tolist()
    assert mask_channel(s, "all_ones").tolist() == [1.0] * s.n_plant
    T, act, flows = random_state(s, np.random.default_rng(7))
    H = 3
    for mode in ("observability", "all_ones"):
        model = build_model(s, mask_input=mode).eval()
        b = GraphBuilder(s)
        seen = []
        orig = b.build_graph

        def spy(T_plant, T_mask, *a, **k):
            seen.append(np.array(T_mask))
            return orig(T_plant, T_mask, *a, **k)

        b.build_graph = spy
        forecast_from_snapshot(model, b, T, T, 1.0, {k: np.full(H, v) for k, v in act.items()},
                               {k: np.full(H, v) for k, v in flows.items()}, np.arange(H + 1.0))
        assert all(x.tolist() == mask_channel(s, mode).tolist() for x in seen), mode
    # a checkpoint must say what its mask channel held
    model = build_model(s)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.pt")
        save_checkpoint(p, model, s, s.architecture)
        ck = torch.load(p, weights_only=True)
        assert ck["architecture"]["mask_input"] == "observability"
        del ck["architecture"]["mask_input"]
        torch.save(ck, p)
        try:
            load_checkpoint(p, s)
        except ValueError as e:
            assert "mask_input" in str(e)
        else:
            raise AssertionError("checkpoint without mask_input was accepted")


def test_config_errors():
    bad = []
    t = copy.deepcopy(TOPO)
    t["edges"].append({"src": "a1", "dst": "nowhere", "rtype": "advects_to", "loop": "A"})
    bad.append(("unknown node", t, SIGNALS, MODEL))
    t = copy.deepcopy(TOPO)
    t["edges"].append({"src": "a1", "dst": "a2", "rtype": "conducts_to", "coupling": "hxc"})
    bad.append(("unknown coupling", t, SIGNALS, MODEL))
    t = copy.deepcopy(TOPO)
    t["edges"].append({"src": "Q", "dst": "a1", "rtype": "conducts_to"})
    bad.append(("unsupported relation", t, SIGNALS, MODEL))
    m = copy.deepcopy(MODEL)
    m["hidden_nodes"] = {"hxb_B": ["Tin", "hxa_B"], "hxa_B": ["a2"]}
    bad.append(("hidden neighbour", TOPO, SIGNALS, m))
    sg = copy.deepcopy(SIGNALS)
    sg["plant"]["a1"] = None
    bad.append(("null signal on a measured node", TOPO, sg, MODEL))
    sg = copy.deepcopy(SIGNALS)
    del sg["loops"]["B"]
    bad.append(("loop without flow column", TOPO, sg, MODEL))
    m = copy.deepcopy(MODEL)
    m["controls"] = ["Q", "nope"]
    bad.append(("unknown control", TOPO, SIGNALS, m))
    for name, tp, sg, md in bad:
        try:
            make(tp, sg, md)
        except ConfigError:
            continue
        raise AssertionError(f"not rejected: {name}")


def test_estimator_fit_recovers_linear_relation():
    s = make()
    rng = np.random.default_rng(3)
    N = 2000
    T = rng.uniform(300, 360, (N, s.n_plant)).astype(np.float64)
    act = {"Tin": rng.uniform(290, 300, N), "Q": rng.uniform(1000, 4000, N)}
    flows = {"A": rng.uniform(0.05, 0.3, N), "B": rng.uniform(0.05, 0.3, N)}
    h = s.plant_index["hxb_B"]
    T[:, h] = 0.4 * act["Tin"] + 0.5 * T[:, s.plant_index["hxa_B"]] + 0.002 * act["Q"] + 25.0
    est = fit(s, T, act, flows)
    i = 7
    out = est.apply(T[i].copy(), {k: v[i] for k, v in act.items()}, {k: v[i] for k, v in flows.items()})
    assert abs(out[h] - T[i, h]) < 1e-6
    np.testing.assert_allclose(est.nodes[0]["nbr_weights"], [0.4, 0.5], atol=1e-8)
    tt = torch.tensor(T[:4], dtype=torch.float64)
    ctx = {"Q": torch.tensor(act["Q"][:4]), "A": torch.tensor(flows["A"][:4]),
           "B": torch.tensor(flows["B"][:4])}
    out_t = est.apply_torch(tt, ctx, act={"Tin": torch.tensor(act["Tin"][:4])})
    np.testing.assert_allclose(out_t[:, h].numpy(), T[:4, h], atol=1e-6)


def test_forecast_runs():
    s = make()
    model = build_model(s).eval()
    b = GraphBuilder(s)
    T, act, flows = random_state(s, np.random.default_rng(4))
    H = 12
    fc = forecast_from_snapshot(model, b, T, T, 1.0, {k: np.full(H, v) for k, v in act.items()},
                                {k: np.full(H, v) for k, v in flows.items()}, np.arange(H + 1.0))
    assert fc.shape == (H + 1, s.n_plant) and np.isfinite(fc).all()


def _write_runs(s, folder, n_runs=2, n_rows=30):
    """Smooth synthetic runs with every plant column (training needs the hidden one too)."""
    import pandas as pd
    rng = np.random.default_rng(5)
    paths, cols = [], s.signals
    for r in range(n_runs):
        t = np.arange(n_rows, dtype=float)
        t[n_rows // 2:] += 10.0                      # one gap > max_dt: two segments
        base = rng.uniform(310, 350, s.n_plant)
        df = {cols.time_column: t}
        for i, nid in enumerate(s.plant_ids):
            df[cols.plant[nid]] = base[i] + 3 * np.sin(0.2 * t + i)
        df["tin"] = 295 + np.sin(0.1 * t)
        df["q"] = 2000 + 300 * np.cos(0.15 * t)
        df["fa"] = 0.2 + 0.02 * np.sin(0.3 * t)
        df["fb"] = 0.15 + 0.02 * np.cos(0.25 * t)
        p = os.path.join(folder, f"run{r}.csv")
        pd.DataFrame(df).to_csv(p, index=False)
        paths.append(p)
    return paths


def test_training_follows_unified_procedure():
    from thermal_gnn_ode.data import read_trajectory
    from thermal_gnn_ode.training import SequenceDataset, collate_sequences, run_batch
    sig = copy.deepcopy(SIGNALS)
    sig["plant"]["hxb_B"] = "c6"
    s = make(signals=sig)
    b = GraphBuilder(s)
    sc = s.scaling
    rng_T = sc.T_max - sc.T_min
    h, obs = s.hidden_indices, s.observed_indices
    with tempfile.TemporaryDirectory() as d:
        files = _write_runs(s, d)
        trs = [read_trajectory(p, s, resample_dt=None) for p in files]
        T_all = np.concatenate([tr.T for tr in trs]).astype(np.float64)
        act_all = {k: np.concatenate([tr.act[k] for tr in trs]) for k in s.actuator_ids}
        fl_all = {k: np.concatenate([tr.flows[k] for tr in trs]) for k in s.loop_ids}
        est = fit(s, T_all, act_all, fl_all)
        ds = SequenceDataset(files, s, b, seq_len=3, verbose=False, max_dt=2.0)
    assert len(ds.trajectories) == 4                 # the gap splits each run
    # window 0 starts a segment (no previous row); window 5 has one
    picks = [0, 5]
    batch = collate_sequences([ds[i] for i in picks])
    x_before = [g["plant"].x.clone() for g in batch.graphs]
    assert batch.graphs[0]["plant"].x[:, 1].view(2, -1)[0].tolist() == s.observability_mask.tolist()

    torch.manual_seed(0)
    model = build_model(s).eval()
    seen = []
    orig = model.forward

    def spy(g, dt):
        seen.append(g["plant"].x.detach().clone().view(2, s.n_plant, -1))
        return orig(g, dt=dt)
    model.forward = spy
    rate_std = torch.ones(s.n_plant)

    def tgmi(T_abs, tr, t):
        return est.apply(T_abs.astype(np.float64), {k: v[t] for k, v in tr["act"].items()},
                         {k: v[t] for k, v in tr["flows"].items()})

    def scaled(T):
        return (T - sc.T_min) / rng_T

    with torch.no_grad():
        run_batch(model, batch, rate_std, est, sc, teacher_forcing_ratio=0.0)
    # step 0: recorded state at t with the hidden node from TGMI; dT/dt from TGMI-filled t-1
    for row, i in enumerate(picks):
        k, start = ds.index[i]
        tr = ds.trajectories[k]
        T0 = tgmi(tr["T"][start], tr, start)
        np.testing.assert_allclose(seen[0][row, :, 0].numpy(), scaled(T0), atol=2e-6)
        assert abs(T0[h[0]] - tr["T"][start][h[0]]) > 1e-3     # not the recorded value
        if start == 0:
            vel = np.zeros(s.n_plant)
        else:
            Tm = tgmi(tr["T"][start - 1], tr, start - 1)
            vel = (T0 - Tm) / tr["dt"][start - 1]
        np.testing.assert_allclose(seen[0][row, :, 2].numpy(), vel / sc.velocity_scale, atol=2e-5)
    # the batch itself is not modified
    for g, x in zip(batch.graphs, x_before):
        assert torch.equal(g["plant"].x, x)

    # teacher forcing: the next input is the recorded state, hidden node re-estimated
    seen.clear()
    with torch.no_grad():
        run_batch(model, batch, rate_std, est, sc, teacher_forcing_ratio=1.0)
    for row, i in enumerate(picks):
        k, start = ds.index[i]
        tr = ds.trajectories[k]
        T1 = tgmi(tr["T"][start + 1], tr, start + 1)
        np.testing.assert_allclose(seen[1][row, :, 0].numpy(), scaled(T1), atol=2e-6)
        T0 = tgmi(tr["T"][start], tr, start)
        np.testing.assert_allclose(seen[1][row, :, 2].numpy(),
                                   (T1 - T0) / tr["dt"][start] / sc.velocity_scale, atol=2e-5)

    # no teacher forcing: the next input is the prediction, hidden node re-estimated
    seen.clear()
    with torch.no_grad():
        run_batch(model, batch, rate_std, est, sc, teacher_forcing_ratio=0.0)
        g0 = batch.graphs[0]
        dT = orig(_with_x(g0, seen[0].view(-1, 3)), dt=batch.dts[:, 0]).view(2, -1).numpy()
    for row, i in enumerate(picks):
        k, start = ds.index[i]
        tr = ds.trajectories[k]
        T0 = tgmi(tr["T"][start], tr, start)
        pred = seen[0][row, :, 0].numpy() * rng_T + sc.T_min + dT[row]
        T1 = tgmi(pred, tr, start + 1)
        np.testing.assert_allclose(seen[1][row, :, 0].numpy(), scaled(T1), atol=2e-6)
        np.testing.assert_allclose(seen[1][row, obs, 0].numpy(), scaled(pred[obs]), atol=2e-6)

    # gradients flow through the unrolled window
    model.forward = orig
    model.train()
    loss, per_node = run_batch(model, batch, rate_std, est, sc, teacher_forcing_ratio=0.0)
    loss.backward()
    assert torch.isfinite(loss) and per_node.shape == (s.n_plant,)
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in model.parameters() if p.requires_grad)


def test_train_script_schedule_and_resume():
    """scripts/train.py follows the window schedule, also after --resume."""
    import re
    import subprocess
    import yaml
    sig = copy.deepcopy(SIGNALS)
    sig["plant"]["hxb_B"] = "c6"
    s = make(signals=sig)
    with tempfile.TemporaryDirectory() as d:
        cfg_dir = os.path.join(d, "system")
        os.makedirs(cfg_dir)
        for name, content in (("topology", TOPO), ("signals", sig), ("model", MODEL)):
            with open(os.path.join(cfg_dir, f"{name}.yaml"), "w") as f:
                yaml.safe_dump(content, f, sort_keys=False)
        files = _write_runs(s, d, n_runs=3)
        for split, fl in (("train", files[:2]), ("val", files[2:])):
            with open(os.path.join(d, f"{split}.txt"), "w") as f:
                f.write("\n".join(fl) + "\n")
        from thermal_gnn_ode.data import read_trajectory
        trs = [read_trajectory(p, s, resample_dt=None) for p in files[:2]]
        est = fit(s, np.concatenate([t.T for t in trs]).astype(np.float64),
                  {k: np.concatenate([t.act[k] for t in trs]) for k in s.actuator_ids},
                  {k: np.concatenate([t.flows[k] for t in trs]) for k in s.loop_ids})
        est.save(os.path.join(d, "estimator.json"))
        with open(os.path.join(ROOT, "configs", "train_example.yaml")) as f:
            cfg = yaml.safe_load(f)
        cfg.update(splits={"train": os.path.join(d, "train.txt"), "val": os.path.join(d, "val.txt")},
                   estimator=os.path.join(d, "estimator.json"), data_root=d, gpus=[], num_workers=0,
                   batch_size=8, epochs=3, unroll_schedule=[[0, 1], [1, 2], [2, 3]],
                   save_dir=os.path.join(d, "run"))
        train_cfg = os.path.join(d, "train.yaml")
        with open(train_cfg, "w") as f:
            yaml.safe_dump(cfg, f)
        base = [sys.executable, os.path.join(ROOT, "scripts", "train.py"), "--config", cfg_dir,
                "--train", train_cfg, "--threads", "2"]

        def run(*extra):
            r = subprocess.run(base + list(extra), capture_output=True, text=True)
            assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
            return {int(m.group(1)): int(m.group(2)) for m in
                    re.finditer(r"epoch +(\d+)/\d+ .* len (\d+) ", r.stdout)}

        assert run("--epochs", "2") == {1: 1, 2: 2}
        # resume after epoch 2 into the next window length
        assert run("--resume") == {3: 3}
        ck = torch.load(os.path.join(d, "run", "last.pt"), weights_only=True)
        assert ck["training"]["state"]["epoch"] == 2
        model, _ = load_checkpoint(os.path.join(d, "run", "best.pt"), System.load(cfg_dir))
        assert model.mask_input == "observability"


def _with_x(g, x):
    g = copy.copy(g)
    g["plant"].x = x
    return g


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
