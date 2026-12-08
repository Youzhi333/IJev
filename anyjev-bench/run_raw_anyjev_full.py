"""Raw listwise and AnyJev-L0 on the full Banking20 test pool (799 items).

Uses the seed-0 shuffle order, so the first 300 rows match the existing
n=300 experiments.  Both original and shuffled option orders are evaluated.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("ANYJEV_REPRO", os.path.join(os.path.dirname(_HERE), "AnyJev-repro")))
sys.path.insert(0, _HERE)


def _default_device() -> str:
    """ANYJEV_DEVICE, else CUDA if present, else MPS, else CPU."""
    env = os.environ.get("ANYJEV_DEVICE")
    if env:
        return env
    import torch
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"

from anyjev import Decider, Question  # noqa: E402
from anyjev.backends.hf import HFBackend  # noqa: E402
from anyjev.calibrate import marginalize  # noqa: E402
from bench import metrics  # noqa: E402
from bench.tasks import get_task  # noqa: E402
from invariantjev import read_listwise  # noqa: E402


def map_back(probs, perm):
    out = np.empty_like(probs)
    for j, orig in enumerate(perm):
        out[:, orig] = probs[:, j]
    return out


def run_order(backend, states, q, options):
    out = {}
    t0 = time.perf_counter()
    out["raw"] = read_listwise(backend, states, q.text, options)
    print(f"  raw done {time.perf_counter()-t0:.1f}s", flush=True)
    t0 = time.perf_counter()
    dec = Decider(backend, prior="batch", record_content_free=False)
    decs = dec.decide_batch(states, q, level="L0")
    out["AnyJev-L0"] = np.stack([d.probs for d in decs])
    out["AnyJev-L0-perm"] = np.stack([
        marginalize(d.diagnostics["p_pos_raw"], d.diagnostics["perms"], "logmean")
        for d in decs
    ])
    print(f"  AnyJev done {time.perf_counter()-t0:.1f}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="../models/Qwen3-4B")
    ap.add_argument("--task", default="banking20")
    ap.add_argument("--n", type=int, default=799)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle-seed", type=int, default=1234)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--device", default=_default_device())
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    backend = HFBackend(args.model, device=args.device, dtype=args.dtype,
                        batch_size=args.batch_size)
    task = get_task(args.task)
    rng = random.Random(args.seed)
    idx = list(range(len(task.items)))
    rng.shuffle(idx)
    idx = idx[:args.n]
    states = [task.items[i][0] for i in idx]
    labels = [task.items[i][1] for i in idx]
    options = list(task.question.options)

    rng2 = random.Random(args.shuffle_seed)
    perm = list(range(len(options)))
    rng2.shuffle(perm)
    shuffled_options = [options[i] for i in perm]
    q_shuffled = Question.choice(task.question.text, shuffled_options,
                                 name=task.question.name)

    orig = run_order(backend, states, task.question, options)
    print("order original done", flush=True)
    shuf = run_order(backend, states, q_shuffled, shuffled_options)
    print("order shuffled done", flush=True)

    results = {"model": args.model, "task": args.task, "n": args.n,
               "seed": args.seed, "shuffle_seed": args.shuffle_seed,
               "dtype": args.dtype, "batch_size": args.batch_size,
               "methods": {}}
    print(f"{'method':<18}{'acc':>8}{'flip':>8}{'ece':>8}{'brier':>8}{'nll':>8}")
    for name in ("raw", "AnyJev-L0", "AnyJev-L0-perm"):
        po = orig[name]
        ps = map_back(shuf[name], perm)
        s = metrics.summarize(po, labels, ps)
        results["methods"][name] = s
        print(f"{name:<18}{s['acc']:8.3f}{s['flip']:8.3f}"
              f"{s['ece']:8.3f}{s['brier']:8.3f}{s['nll']:8.3f}")

    items = {"model": args.model, "task": args.task, "n": args.n,
             "seed": args.seed, "shuffle_seed": args.shuffle_seed,
             "options": options, "shuffle_perm": perm,
             "labels": labels, "states": states, "methods": {}}
    for name in ("raw", "AnyJev-L0", "AnyJev-L0-perm"):
        items["methods"][name] = {
            "orig": orig[name].tolist(),
            "shuf": shuf[name].tolist(),
            "shuf_back": map_back(shuf[name], perm).tolist(),
            "pred_orig": orig[name].argmax(1).tolist(),
            "pred_shuf": shuf[name].argmax(1).tolist(),
        }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    items_path = (args.out[:-5] if args.out.endswith(".json") else args.out) + "_items.json"
    with open(items_path, "w") as fh:
        json.dump(items, fh)
    results["items_file"] = items_path
    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=1)
    print("wrote", items_path)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
