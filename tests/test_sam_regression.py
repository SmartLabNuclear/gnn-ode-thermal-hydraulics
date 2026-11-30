"""SAM test case: the package must reproduce the original code's outputs.

Reference values come from tests/reference/make_reference_legacy.py (run against
the original, pre-release code). Needs only the weights in weights/sam_tff/; no
data files.

    python -m pytest tests            # or
    python tests/test_sam_regression.py
"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from thermal_gnn_ode import (GraphBuilder, MissingNodeEstimator, System, Trajectory,  # noqa: E402
                             issue_forecasts, load_checkpoint)
from thermal_gnn_ode.graph import mask_channel  # noqa: E402

CONFIG = os.path.join(ROOT, "configs", "sam_tff")
WEIGHTS = os.path.join(ROOT, "weights", "sam_tff")
REF = os.path.join(ROOT, "tests", "reference", "sam_legacy_reference.npz")

torch.set_num_threads(8)
_cache = {}


def setup():
    if not _cache:
        system = System.load(CONFIG)
        ref = np.load(REF)
        model, ckpt = load_checkpoint(os.path.join(WEIGHTS, "model.pt"), system)
        model.eval()
        est = MissingNodeEstimator.load(os.path.join(WEIGHTS, "estimator.json"), system)
        traj = Trajectory(
            path="reference", time=ref["eval_time"], T=ref["eval_T"],
            act={a: ref[f"eval_act_{a}"] for a in system.actuator_ids},
            flows={l: ref[f"eval_flow_{l}"] for l in system.loop_ids})
        _cache.update(system=system, ref=ref, model=model, ckpt=ckpt, est=est, traj=traj,
                      builder=GraphBuilder(system))
    return _cache


def _graph_at(c, t, vel=None):
    traj, est, s = c["traj"], c["est"], c["system"]
    a, f = traj.inputs_at(t)
    Ts = est.apply(traj.T[t].copy(), a, f)
    if vel is None:
        a0, f0 = traj.inputs_at(t - 1)
        Tp = est.apply(traj.T[t - 1].copy(), a0, f0)
        vel = (Ts - Tp) / (traj.time[t] - traj.time[t - 1])
    return c["builder"].build_graph(Ts, mask_channel(s, c["model"].mask_input), a, f, dT_dt=vel)


def test_estimator_matches_legacy():
    c = setup()
    traj, ref = c["traj"], c["ref"]
    for i, t in enumerate(ref["est_ts"]):
        a, f = traj.inputs_at(int(t))
        out = c["est"].apply(traj.T[int(t)].copy(), a, f)
        np.testing.assert_array_equal(out, ref["est_out"][i])


def test_graph_matches_legacy():
    c = setup()
    ref = c["ref"]
    g = _graph_at(c, 100)
    for nt in g.node_types:
        np.testing.assert_array_equal(g[nt].x.numpy(), ref[f"graph_x_{nt}"], err_msg=nt)
    for et in g.edge_types:
        key = "__".join(et)
        np.testing.assert_array_equal(g[et].edge_index.numpy(), ref[f"graph_ei_{key}"], err_msg=key)
        np.testing.assert_array_equal(g[et].edge_attr.numpy(), ref[f"graph_ea_{key}"], err_msg=key)


def test_single_step_matches_legacy():
    c = setup()
    with torch.no_grad():
        dT = c["model"](_graph_at(c, 100), dt=torch.tensor([1.0])).numpy()
    np.testing.assert_array_equal(dT, c["ref"]["single_dT"])


def _batch(c):
    from torch_geometric.data import Batch
    s = c["system"]
    graphs = [_graph_at(c, t, vel=np.linspace(-0.5, 0.5, s.n_plant))
              for t in [20, 60, 100, 140, 180, 220]]
    return Batch.from_data_list(graphs), graphs, torch.tensor(c["ref"]["batch_dts"])


def test_batch_norm_modes():
    c = setup()
    model, ref = c["model"], c["ref"]
    bg, graphs, dts = _batch(c)
    with torch.no_grad():
        model.set_norm_mode("batch")
        pooled = model(bg, dt=dts).numpy()
        model.set_norm_mode("per_graph")
        per_graph = model(bg, dt=dts).numpy().reshape(len(graphs), -1)
        one_by_one = np.stack([model(g, dt=dts[i:i + 1]).numpy() for i, g in enumerate(graphs)])
    # pooled statistics reproduce the original batched output exactly
    np.testing.assert_array_equal(pooled, ref["batch_dT"])
    # one-at-a-time is unchanged
    np.testing.assert_array_equal(one_by_one, ref["batch_single_dT"])
    # per-graph statistics make the batched result equal to one-at-a-time
    np.testing.assert_allclose(per_graph, one_by_one, rtol=0, atol=1e-6)
    # ... which the pooled statistics do not
    assert np.abs(pooled.reshape(len(graphs), -1) - one_by_one).max() > 1e-5


def test_forecasts_match_legacy():
    c = setup()
    ref = c["ref"]
    fcs, _, origins = issue_forecasts(c["model"], c["builder"], c["traj"], c["est"])
    n0 = int(ref["fc_counts"][0])
    assert len(fcs) == n0
    np.testing.assert_array_equal(origins, ref["fc_origins"][:n0])
    for i, f in enumerate(fcs):
        L = int(ref["fc_lengths"][i])
        assert f.shape[0] == L
        np.testing.assert_array_equal(f, ref["fc"][i, :L])


def test_observability_mask():
    s = setup()["system"]
    # m_i = 0 at the five uninstrumented nodes
    assert [s.plant_ids[i] for i in np.flatnonzero(s.observability_mask == 0)] == \
        ["Ch", "HX1_L1", "HX1_L2", "HX2_L2", "HX2_L3"]


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {str(e)[:2000]}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
