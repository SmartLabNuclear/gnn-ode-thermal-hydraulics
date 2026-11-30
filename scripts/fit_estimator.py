"""Fit the missing-node estimator by least squares on the training split.

    python scripts/fit_estimator.py --config configs/sam_tff --data-root /path/to/sam_data \
        --out weights/sam_tff/estimator_refit.json

Uses every row (time >= start_time) of the training trajectories; reports R^2
and MAE per hidden node on the validation split. Hidden nodes need recorded
values in the training data (simulation), even though they are unmeasured in
operation.
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from thermal_gnn_ode import System, read_file_list, read_trajectory  # noqa: E402
from thermal_gnn_ode.estimator import fit  # noqa: E402


def pool(files, system):
    Ts, acts, flows = [], {a: [] for a in system.actuator_ids}, {l: [] for l in system.loop_ids}
    for p in files:
        tr = read_trajectory(p, system, resample_dt=None, inputs_dtype=np.float64)
        ok = np.isfinite(tr.T).all(axis=1)
        for v in list(tr.act.values()) + list(tr.flows.values()):
            ok &= np.isfinite(v)
        Ts.append(tr.T[ok].astype(np.float64))
        for k in acts:
            acts[k].append(tr.act[k][ok])
        for k in flows:
            flows[k].append(tr.flows[k][ok])
    return (np.concatenate(Ts), {k: np.concatenate(v) for k, v in acts.items()},
            {k: np.concatenate(v) for k, v in flows.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--signals", default="signals.yaml")
    ap.add_argument("--data-root")
    ap.add_argument("--train-split", help="default: <config>/splits/train.txt")
    ap.add_argument("--val-split", help="default: <config>/splits/val.txt")
    ap.add_argument("--max-files", type=int)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    system = System.load(args.config, args.signals)
    if not system.hidden_ids:
        sys.exit("model.yaml declares no hidden_nodes")
    tr_files = read_file_list(args.train_split or os.path.join(args.config, "splits", "train.txt"),
                              args.data_root)
    va_files = read_file_list(args.val_split or os.path.join(args.config, "splits", "val.txt"),
                              args.data_root)
    if args.max_files:
        tr_files, va_files = tr_files[: args.max_files], va_files[: args.max_files]
    print(f"fitting on {len(tr_files)} trajectories, validating on {len(va_files)}")
    T, act, flows = pool(tr_files, system)
    Tv, actv, flowsv = pool(va_files, system)
    print(f"{len(T):,} training rows, {len(Tv):,} validation rows")
    est = fit(system, T, act, flows, Tv, actv, flowsv,
              meta={"train_files": len(tr_files), "val_files": len(va_files)})
    print(f"{'node':<10s} {'val R^2':>10s} {'val MAE (K)':>12s}")
    for h, e in est.spec["nodes"].items():
        print(f"{h:<10s} {e['val_r2']:10.6f} {e['val_mae']:12.4f}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    est.save(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
