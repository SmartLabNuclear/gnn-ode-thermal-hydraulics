"""Train a thermal GNN-ODE.

    python scripts/train.py --config configs/my_system --train configs/train_example.yaml \
        --data-root /path/to/data [--gpus 0 1 | --gpus] [--save-dir runs/x]

Writes <save_dir>/best.pt (lowest validation loss), best_maxlen.pt (lowest at the
longest window), last.pt (for --resume) and history.json. Checkpoints are in
the release format (load with thermal_gnn_ode.load_checkpoint).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from thermal_gnn_ode import GraphBuilder, MissingNodeEstimator, System, build_model  # noqa: E402
from thermal_gnn_ode.checkpoint import FORMAT, check_compatible, save_checkpoint  # noqa: E402
from thermal_gnn_ode.data import read_file_list  # noqa: E402
from thermal_gnn_ode.system import Architecture  # noqa: E402
from thermal_gnn_ode.training import SequenceDataset, collate_sequences, run_batch  # noqa: E402


def resolve(p):
    return p if p is None or os.path.isabs(p) else os.path.join(ROOT, p)


def unroll_len(schedule, epoch):
    n = 1
    for start, length in schedule:
        if epoch >= start:
            n = length
    return n


def tf_ratio(cfg, epoch, bump):
    tf = cfg["teacher_forcing"]
    if epoch >= tf["decay_epochs"]:
        base = tf["end"]
    else:
        base = tf["start"] + epoch / tf["decay_epochs"] * (tf["end"] - tf["start"])
    return min(base + bump, 1.0)


def worker(rank, args, cfg):
    gpus = cfg["gpus"]
    ddp = len(gpus) > 1
    main_rank = rank == 0
    if ddp:
        import torch.distributed as dist
        os.environ.setdefault("MASTER_ADDR", "localhost")
        os.environ.setdefault("MASTER_PORT", str(args.port))
        dist.init_process_group("nccl", rank=rank, world_size=len(gpus))
        torch.cuda.set_device(gpus[rank])
    device = torch.device(f"cuda:{gpus[rank]}" if gpus else "cpu")
    if not gpus:
        torch.set_num_threads(args.threads)
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    def log(*a):
        if main_rank:
            print(*a, flush=True)

    system = System.load(args.config, args.signals)
    builder = GraphBuilder(system)
    log(f"system: {system.summary()}")
    files = {k: read_file_list(resolve(v), cfg["data_root"]) for k, v in cfg["splits"].items()}
    if args.max_files:
        files = {k: v[: args.max_files] for k, v in files.items()}
    log(f"train {len(files['train'])} files, val {len(files['val'])} files")

    sched = cfg["unroll_schedule"]
    max_len = max(l for _, l in sched)
    start_epoch = cfg["start_epoch"]
    seq_len = unroll_len(sched, start_epoch)
    init = None
    if cfg.get("init_from"):
        init = torch.load(resolve(cfg["init_from"]), map_location="cpu", weights_only=True)
        if init.get("format") != FORMAT:
            raise SystemExit("init_from must be a release-format checkpoint (scripts/convert_legacy.py)")
        check_compatible(init, system)
    # the mask channel is part of a model's inputs: a run started from a checkpoint keeps its setting
    mask_input = init["architecture"]["mask_input"] if init else system.architecture.mask_input
    arch = Architecture(**{**system.architecture.to_dict(), "dropout": cfg["dropout"],
                           "norm": cfg["norm"], "mask_input": mask_input})
    log(f"mask channel: {arch.mask_input}")
    kw = dict(min_dt=cfg["min_dt"], max_dt=cfg["max_dt"], verbose=main_rank,
              mask_input=arch.mask_input)
    train_ds = SequenceDataset(files["train"], system, builder, seq_len=seq_len, **kw)
    val_ds = SequenceDataset(files["val"], system, builder, seq_len=seq_len, **kw)
    model = build_model(system, arch)
    rate_std = None
    if init:
        model.load_state_dict(init["state_dict"])
        if cfg["rate_std"] == "init":
            rate_std = init["rate_std_per_node"]
        log(f"initialised from {cfg['init_from']}")
    if rate_std is None:
        if cfg["rate_std"] == "init":
            raise SystemExit("rate_std: init needs init_from")
        rates = np.concatenate([np.diff(t["T"], axis=0) / t["dt"][:, None]
                                for t in train_ds.trajectories])
        rate_std = torch.tensor(np.maximum(rates.std(axis=0), 0.01) + 1e-8, dtype=torch.float32)
    rate_std = rate_std.to(device)
    model = model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sc = cfg["scheduler"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        opt, T_0=sc["T_0"], T_mult=sc["T_mult"], eta_min=sc["eta_min"])

    save_dir = resolve(cfg["save_dir"])
    os.makedirs(save_dir, exist_ok=True)
    state = {"epoch": start_epoch - 1, "best": float("inf"), "best_maxlen": float("inf"),
             "history": {"train": [], "val": [], "lr": []}, "bump_start": -999,
             "since_best": 0}
    if args.resume:
        ck = torch.load(os.path.join(save_dir, "last.pt"), map_location="cpu", weights_only=True)
        model.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["training"]["optimizer"])
        scheduler.load_state_dict(ck["training"]["scheduler"])
        state.update(ck["training"]["state"])
        log(f"resumed after epoch {state['epoch']}")
    first = state["epoch"] + 1
    seq_len = unroll_len(sched, first)

    raw_model = model
    if ddp:
        from torch.nn.parallel import DistributedDataParallel
        model = DistributedDataParallel(model, device_ids=[gpus[rank]])

    est = None
    if cfg.get("estimator") and system.hidden_ids:
        est = MissingNodeEstimator.load(resolve(cfg["estimator"]), system)

    def loaders(L):
        from torch.utils.data import DataLoader
        from torch.utils.data.distributed import DistributedSampler
        train_ds.set_seq_len(L)
        val_ds.set_seq_len(L)
        ts = DistributedSampler(train_ds, shuffle=True) if ddp else None
        vs = DistributedSampler(val_ds, shuffle=False) if ddp else None
        common = dict(batch_size=cfg["batch_size"], collate_fn=collate_sequences,
                      num_workers=cfg["num_workers"], pin_memory=bool(gpus))
        return (DataLoader(train_ds, sampler=ts, shuffle=ts is None, **common),
                DataLoader(val_ds, sampler=vs, shuffle=False, **common), ts)

    train_loader, val_loader, train_sampler = loaders(seq_len)
    tf_cfg = cfg["teacher_forcing"]

    def ckpt_extra():
        return {"training": {"optimizer": opt.state_dict(), "scheduler": scheduler.state_dict(),
                             "state": state, "train_config": json.dumps(cfg)}}

    def save(name, extra=True):
        meta = {"epoch": state["epoch"], "val_loss": state["history"]["val"][-1],
                "train_norm": arch.norm, "train_dropout": arch.dropout}
        save_checkpoint(os.path.join(save_dir, name), raw_model, system, arch, rate_std, meta,
                        ckpt_extra() if extra else None)

    for epoch in range(first, cfg["epochs"]):
        new_len = unroll_len(sched, epoch)
        if new_len != seq_len:
            log(f"window length {seq_len} -> {new_len}")
            seq_len = new_len
            train_loader, val_loader, train_sampler = loaders(seq_len)
            state["since_best"] = 0
            state["bump_start"] = epoch
        bump = 0.0
        if state["bump_start"] >= 0 and epoch - state["bump_start"] < tf_cfg["bump_epochs"]:
            bump = tf_cfg["bump_on_unroll_change"] * (1 - (epoch - state["bump_start"]) / tf_cfg["bump_epochs"])
        tf = tf_ratio(cfg, epoch, bump)
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        t0 = time.time()
        model.train()
        tl, nb = 0.0, 0
        for batch in train_loader:
            batch = batch.to(device)
            opt.zero_grad()
            loss, _ = run_batch(model, batch, rate_std, est, system.scaling,
                                teacher_forcing_ratio=tf)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            tl += loss.item()
            nb += 1
        model.eval()
        vl, vb = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                loss, _ = run_batch(model, batch.to(device), rate_std, est, system.scaling)
                vl += loss.item()
                vb += 1
        train_loss, val_loss = tl / max(nb, 1), vl / max(vb, 1)
        scheduler.step(epoch)
        state["epoch"] = epoch
        h = state["history"]
        h["train"].append(train_loss)
        h["val"].append(val_loss)
        h["lr"].append(opt.param_groups[0]["lr"])

        tag = ""
        if val_loss < state["best"]:
            state["best"], state["since_best"] = val_loss, 0
            tag += " *best*"
            if main_rank:
                save("best.pt", extra=False)
        else:
            state["since_best"] += 1
        if train_ds.seq_len == max_len and val_loss < state["best_maxlen"]:
            state["best_maxlen"] = val_loss
            tag += " *best@maxlen*"
            if main_rank:
                save("best_maxlen.pt", extra=False)
        if main_rank:
            save("last.pt")
            with open(os.path.join(save_dir, "history.json"), "w") as f:
                json.dump(h, f)
        log(f"epoch {epoch + 1:4d}/{cfg['epochs']}  train {train_loss:.5f}  val {val_loss:.5f}  "
            f"lr {h['lr'][-1]:.2e}  len {train_ds.seq_len}  tf {tf:.2f}  {time.time() - t0:.0f}s{tag}")

        stop = cfg["early_stop_patience"] and state["since_best"] >= cfg["early_stop_patience"]
        if ddp:
            import torch.distributed as dist
            s = torch.tensor(int(bool(stop)), device=device)
            dist.all_reduce(s)
            stop = s.item() > 0
        if stop:
            log("early stop")
            break

    if ddp:
        import torch.distributed as dist
        dist.barrier()
        dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="system directory")
    ap.add_argument("--signals", default="signals.yaml")
    ap.add_argument("--train", help="training settings (default: <config>/train.yaml; "
                                    "see configs/train_example.yaml)")
    ap.add_argument("--data-root")
    ap.add_argument("--save-dir")
    ap.add_argument("--init-from")
    ap.add_argument("--start-epoch", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--gpus", type=int, nargs="*", help="GPU ids; give no ids for CPU")
    ap.add_argument("--num-workers", type=int)
    ap.add_argument("--max-files", type=int, help="use only the first N files per split (smoke test)")
    ap.add_argument("--resume", action="store_true", help="continue from <save_dir>/last.pt")
    ap.add_argument("--port", type=int, default=12355)
    ap.add_argument("--threads", type=int, default=8, help="CPU threads (CPU training only)")
    args = ap.parse_args()

    train_cfg = args.train or os.path.join(args.config, "train.yaml")
    if not os.path.exists(train_cfg):
        sys.exit(f"{train_cfg} not found; pass --train (see configs/train_example.yaml)")
    with open(train_cfg) as f:
        cfg = yaml.safe_load(f)
    for key in ("data_root", "save_dir", "init_from", "start_epoch", "epochs", "batch_size",
                "gpus", "num_workers"):
        v = getattr(args, key)
        if v is not None:
            cfg[key] = v
    if cfg["data_root"] is None:
        sys.exit("set data_root in the training config or pass --data-root")
    if len(cfg["gpus"]) > 1:
        import torch.multiprocessing as mp
        mp.spawn(worker, args=(args, cfg), nprocs=len(cfg["gpus"]), join=True)
    else:
        worker(0, args, cfg)


if __name__ == "__main__":
    main()
