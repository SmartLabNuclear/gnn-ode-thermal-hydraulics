"""Export a shareable dataset: only the columns a system uses, values copied verbatim.

    python scripts/export_dataset.py --config configs/sam_tff --data-root /path/to/sam_data \
        --out /path/to/sam_tff_dataset --verify

For every run listed in the split files (<config>/splits/{train,val,test}.txt by
default), the columns named in signals.yaml (time, plant nodes, actuators, loops)
are copied as text, unchanged, into <out>/<run path>.gz. Small per-run files named
with --extra-files are copied next to them. Writes <out>/splits/*.txt (paths of
the .gz files), <out>/MANIFEST.json and <out>/SHA256SUMS. gzip headers carry no
time stamp or file name, so the same input gives byte-identical files.

Split entries may name the exported file (".../results.csv.gz"); the source is
then the same path without ".gz" under --data-root. Runs whose exported files
are byte-identical are listed in MANIFEST.json ("duplicates", with the split of
each copy), and a warning is printed when copies sit in different splits.

--verify re-reads every run from both copies and checks (a) the exported columns
are identical as parsed numbers, row by row, and (b) read_trajectory returns
identical arrays.
"""
import argparse
import gzip
import hashlib
import io
import json
import os
import shutil
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from thermal_gnn_ode import System, read_trajectory  # noqa: E402


def signal_columns(system):
    cols = [system.signals.time_column]

    def add(spec):
        if isinstance(spec, str):
            cols.append(spec)
        elif isinstance(spec, list):
            for s in spec:
                add(s)
        elif isinstance(spec, dict):
            for d in spec["weighted_avg"]:
                cols.append(d["column"])

    for group in (system.signals.plant, system.signals.actuators, system.signals.loops):
        for spec in group.values():
            if spec is not None:
                add(spec)
    return list(dict.fromkeys(cols))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_one(job):
    src, dst, cols, extra = job
    df = pd.read_csv(src, usecols=cols, dtype=str, keep_default_na=False, na_filter=False)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{src}: missing columns {missing}")
    df = df[[c for c in pd.read_csv(src, nrows=0).columns if c in cols]]   # source column order
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    text = df.to_csv(index=False, lineterminator="\n").encode()
    with open(dst, "wb") as fh, gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0) as g:
        g.write(text)
    copied = []
    for name in extra:
        p = os.path.join(os.path.dirname(src), name)
        if os.path.exists(p):
            shutil.copyfile(p, os.path.join(os.path.dirname(dst), name))
            copied.append(name)
    return {"rows": len(df), "bytes": os.path.getsize(dst), "sha256": sha256(dst), "extra": copied}


def verify_one(job):
    src, dst, cols, config, signals = job
    a = pd.read_csv(src, usecols=cols)
    a = a[[c for c in pd.read_csv(src, nrows=0).columns if c in cols]]
    b = pd.read_csv(dst)
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b, check_exact=True)
    system = System.load(config, signals)
    for dt in (None, 1.0):
        ta, tb = read_trajectory(src, system, resample_dt=dt), read_trajectory(dst, system, resample_dt=dt)
        assert np.array_equal(ta.time, tb.time) and np.array_equal(ta.T, tb.T, equal_nan=True)
        for k in ta.act:
            assert np.array_equal(ta.act[k], tb.act[k], equal_nan=True), k
        for k in ta.flows:
            assert np.array_equal(ta.flows[k], tb.flows[k], equal_nan=True), k
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--signals", default="signals.yaml")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--splits", nargs="+", help="split files (default: <config>/splits/*.txt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra-files", nargs="*", default=["params.json"],
                    help="per-run files copied next to the data (if present)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    system = System.load(args.config, args.signals)
    cols = signal_columns(system)
    split_dir = os.path.join(args.config, "splits")
    splits = args.splits or sorted(os.path.join(split_dir, f) for f in os.listdir(split_dir)
                                   if f.endswith(".txt"))
    def source_name(entry):
        return entry[:-3] if entry.endswith(".gz") else entry

    rel = {}
    for s in splits:
        with open(s) as f:
            rel[os.path.splitext(os.path.basename(s))[0]] = [source_name(l.strip()) for l in f
                                                             if l.strip()]
    runs = sorted({r for v in rel.values() for r in v})
    if os.path.exists(args.out) and os.listdir(args.out):
        sys.exit(f"{args.out} exists and is not empty")
    print(f"{len(runs)} runs, {len(cols)} columns: {cols}")

    jobs = [(os.path.join(args.data_root, r), os.path.join(args.out, r + ".gz"), cols, args.extra_files)
            for r in runs]
    with Pool(args.workers) as pool:
        info = pool.map(export_one, jobs, chunksize=4)

    os.makedirs(os.path.join(args.out, "splits"))
    for name, lst in rel.items():
        with open(os.path.join(args.out, "splits", name + ".txt"), "w") as f:
            f.write("".join(r + ".gz\n" for r in lst))
    files = {r + ".gz": i for r, i in zip(runs, info)}
    by_hash = {}
    for r, i in files.items():
        by_hash.setdefault(i["sha256"], []).append(r)
    in_split = {r + ".gz": sorted(k for k, v in rel.items() if r in set(v)) for r in runs}
    duplicates = [[{"file": r, "splits": in_split[r]} for r in g]
                  for g in by_hash.values() if len(g) > 1]
    crossing = [g for g in duplicates
                if len({tuple(c["splits"]) for c in g}) > 1]
    if duplicates:
        print(f"note: {len(duplicates)} groups of byte-identical runs, "
              f"{len(crossing)} with copies in different splits (MANIFEST.json: duplicates)")
    manifest = {
        "format": "thermal_gnn_ode.dataset/1",
        "system_config": os.path.basename(os.path.normpath(args.config)),
        "columns": cols,
        "signals": {"time": system.signals.time_column, "plant": system.signals.plant,
                    "actuators": system.signals.actuators, "loops": system.signals.loops},
        "splits": {k: len(v) for k, v in rel.items()},
        "n_runs": len(runs),
        "total_bytes": int(sum(i["bytes"] for i in info)),
        "values": "copied verbatim (text) from the source CSVs; no rows dropped",
        "duplicates": duplicates,
        "files": files,
    }
    with open(os.path.join(args.out, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    with open(os.path.join(args.out, "SHA256SUMS"), "w") as f:
        for r, i in files.items():
            f.write(f"{i['sha256']}  {r}\n")
    print(f"wrote {len(runs)} files, {manifest['total_bytes'] / 1e6:.1f} MB, to {args.out}")

    if args.verify:
        vjobs = [(j[0], j[1], cols, args.config, args.signals) for j in jobs]
        with Pool(args.workers) as pool:
            ok = pool.map(verify_one, vjobs, chunksize=4)
        print(f"verify: {sum(ok)}/{len(ok)} runs identical (exported columns and read_trajectory)")


if __name__ == "__main__":
    main()
