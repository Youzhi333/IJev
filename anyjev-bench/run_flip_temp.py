#!/usr/bin/env python
"""Flip rate for Listwise and AnyJev-L0 at a readout temperature.

Reads the original order and one per-item shuffle (seed 1234), maps the
shuffled predictions back, and reports accuracy/ECE/Brier/NLL plus flip for
both baselines.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "AnyJev-repro"))

import run_extra_bench as E  # noqa: E402
from anyjev.backends.hf import HFBackend  # noqa: E402
from anyjev.state import render_state  # noqa: E402
from bench.tasks import get_task  # noqa: E402


def load_std(name, n, seed=0):
    task = get_task(name)
    test, _ = task.split(n, 0, seed)
    return [dict(state=s, qtext=task.question.text, options=list(task.question.options),
                 label=int(y), group=name, id=str(i))
            for i, (s, y) in enumerate(test)]


def load_items(args):
    if args.task == "banking20":
        return load_std("banking20", args.n, args.seed)
    if args.task == "newsgroups":
        return load_std("newsgroups", args.n, args.seed)
    if args.task == "mmlu_pro":
        return E.load_mmlu_pro(args.per_category, args.seed)
    if args.task == "typed_choices":
        return E.load_typed_choices()
    if args.task == "jevbench":
        return E.load_jevbench(os.path.join(HERE, "data", "jevbench"))
    raise SystemExit(args.task)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--n", type=int, default=799)
    ap.add_argument("--per-category", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temp", type=float, required=True)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    backend = HFBackend(args.model, device="cuda", dtype=args.dtype,
                        batch_size=args.batch_size)
    reader = E.Reader(backend, backend.tokenizer)
    items = load_items(args)
    for it in items:
        it["state"] = render_state(it["state"])
    y = np.asarray([it["label"] for it in items])
    ident = [list(range(len(it["options"]))) for it in items]

    t0 = time.perf_counter()
    raw_o, l0_o = E.baseline(reader, items, ident, beta=args.beta, temp=args.temp)
    items_s, perms = E.shuffled_copy(items, 1234)
    raw_s, l0_s = E.baseline(reader, items_s, ident, beta=args.beta, temp=args.temp)
    raw_s = [E.map_back_vec(raw_s[i], perms[i]) for i in range(len(items))]
    l0_s = [E.map_back_vec(l0_s[i], perms[i]) for i in range(len(items))]
    secs = time.perf_counter() - t0

    sraw = E.block(raw_o, y, raw_s)
    sl0 = E.block(l0_o, y, l0_s)
    res = {"model": args.model, "task": args.task, "n": len(items),
           "seed": args.seed, "temp": args.temp, "beta": args.beta,
           "shuffle_seed": 1234, "dtype": args.dtype,
           "batch_size": args.batch_size, "seconds": secs,
           "labels": y.tolist(),
           "raw": {k: float(v) for k, v in sraw.items()},
           "l0": {k: float(v) for k, v in sl0.items()}}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(res, fh)
    print("wrote", args.out, "raw", {k: round(v, 3) for k, v in res["raw"].items()},
          "l0", {k: round(v, 3) for k, v in res["l0"].items()}, flush=True)


if __name__ == "__main__":
    main()
