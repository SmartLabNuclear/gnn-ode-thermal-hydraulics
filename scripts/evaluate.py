"""Forecast-error evaluation (operational test).

On every trajectory of a split, a forecast is issued every ``--issue-every``
steps from the measured state (hidden nodes from the estimator) and run
``--horizon`` steps with the recorded inputs. Reports the MAE per node vs
forecast horizon, pooled over all forecasts.

    python scripts/evaluate.py --config configs/sam_tff --weights weights/sam_tff \
        --data-root /path/to/sam_data --split configs/sam_tff/splits/test.txt --out results/
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thermal_gnn_ode import (GraphBuilder, MissingNodeEstimator, System, issue_forecasts,  # noqa: E402
                             load_checkpoint, mae_vs_horizon, read_file_list, read_trajectory)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="system directory (topology/signals/model.yaml)")
    ap.add_argument("--signals", default="signals.yaml")
    ap.add_argument("--weights", required=True, help="directory with model.pt and estimator.json")
    ap.add_argument("--split", help="file list (default: <config>/splits/test.txt)")
    ap.add_argument("--data-root", help="root for relative paths in the split file")
    ap.add_argument("--horizon", type=int, default=290)
    ap.add_argument("--issue-every", type=int, default=50)
    ap.add_argument("--min-length", type=int, default=30)
    ap.add_argument("--resample-dt", type=float, default=1.0)
    ap.add_argument("--report", type=int, nargs="+", default=[60, 120, 180, 240, 290],
                    help="horizons (steps) to report")
    ap.add_argument("--max-files", type=int)
    ap.add_argument("--norm", choices=["per_graph", "batch"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--init", choices=["estimator", "truth"], default="estimator",
                    help="hidden-node start values: the estimator (operation) or the "
                         "recorded values (oracle, simulation data only)")
    ap.add_argument("--out", help="output directory for horizon_errors.{txt,json,npz}")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    system = System.load(args.config, args.signals)
    model, ckpt = load_checkpoint(os.path.join(args.weights, "model.pt"), system,
                                  device=args.device, norm=args.norm)
    model.eval()
    est_path = os.path.join(args.weights, "estimator.json")
    est = None
    if system.hidden_ids and args.init == "estimator":
        est = MissingNodeEstimator.load(est_path, system)
    builder = GraphBuilder(system)
    files = read_file_list(args.split or os.path.join(args.config, "splits", "test.txt"),
                           args.data_root)
    if args.max_files:
        files = files[: args.max_files]
    print(f"system: {system.summary()}")
    print(f"{len(files)} trajectories, horizon {args.horizon}, issued every {args.issue_every}; "
          f"hidden nodes: init {args.init}")

    t0 = time.time()
    all_fc, all_gt = [], []
    for i, path in enumerate(files):
        traj = read_trajectory(path, system, resample_dt=args.resample_dt)
        if len(traj) < 50:
            print(f"  [{i + 1}/{len(files)}] skip (only {len(traj)} steps): {path}")
            continue
        fc, gt, _ = issue_forecasts(model, builder, traj, est, device=args.device,
                                    horizon=args.horizon, issue_every=args.issue_every,
                                    min_length=args.min_length)
        all_fc += fc
        all_gt += gt
        print(f"  [{i + 1}/{len(files)}] {len(fc)} forecasts  ({time.time() - t0:.0f} s)")

    mae = mae_vs_horizon(all_fc, all_gt)
    H = mae.shape[0] - 1
    rep = [h for h in args.report if h <= H]
    hid, obs = system.hidden_indices, system.observed_indices
    lines = [f"MAE (K) at forecast horizons (steps of {args.resample_dt} s); "
             f"{len(all_fc)} forecasts from {len(files)} trajectories; "
             f"hidden nodes: init {args.init}",
             "horizons: " + ", ".join(str(h) for h in rep), ""]
    for title, idx in (("Hidden nodes", hid), ("Observed nodes", obs)):
        if not idx:
            continue
        lines.append(title + ":")
        for j in idx:
            lines.append(f"  {system.display_name(system.plant_ids[j])}: "
                         + ", ".join(f"{mae[h, j]:.3f}" for h in rep))
        lines.append("")
    lines.append("Averages:")
    if hid:
        lines.append("  Hidden avg: " + ", ".join(f"{np.mean(mae[h, hid]):.3f}" for h in rep))
    lines.append("  Observed avg: " + ", ".join(f"{np.mean(mae[h, obs]):.3f}" for h in rep))
    text = "\n".join(lines)
    print("\n" + text)

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "horizon_errors.txt"), "w") as f:
            f.write(text + "\n")
        np.savez_compressed(os.path.join(args.out, "horizon_errors.npz"), mae=mae,
                            plant_ids=np.array(system.plant_ids))
        summary = {
            "n_forecasts": len(all_fc), "n_files": len(files), "horizons": rep,
            "hidden_avg": [float(np.mean(mae[h, hid])) for h in rep] if hid else None,
            "observed_avg": [float(np.mean(mae[h, obs])) for h in rep],
            "per_node": {system.plant_ids[j]: [float(mae[h, j]) for h in rep]
                         for j in range(system.n_plant)},
            "norm": model.norm_mode, "init": args.init,
            "seconds": time.time() - t0,
        }
        with open(os.path.join(args.out, "horizon_errors.json"), "w") as f:
            json.dump(summary, f, indent=1)
        print(f"\nwritten to {args.out}/horizon_errors.{{txt,json,npz}}")


if __name__ == "__main__":
    main()
