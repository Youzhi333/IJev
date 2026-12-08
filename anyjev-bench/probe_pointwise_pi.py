"""Recompute the plain pointwise pi / candidate sets for diagnostics only.

The pointwise prompt is list-free, so pi is invariant to the external option
order; one order is enough.  Uses the same config as the earlier 1.7B n=300
run (float16, batch 32) so its m distribution can be checked against the
recorded m_values before comparing diagnostics with the cyclic run.
"""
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

from anyjev.backends.hf import HFBackend  # noqa: E402
from bench.tasks import get_task  # noqa: E402
from invariantjev import InvariantJev, softmax  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="banking20")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="../models/Qwen3-1.7B")
    ap.add_argument("--device", default=_default_device())
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    backend = HFBackend(args.model, device=args.device, dtype=args.dtype,
                        batch_size=args.batch_size)
    task = get_task(args.task)
    idx = list(range(len(task.items)))
    random.Random(args.seed).shuffle(idx)
    idx = idx[args.offset:args.offset + args.n]
    states = [task.items[i][0] for i in idx]
    labels = [task.items[i][1] for i in idx]
    options = list(task.question.options)

    inv = InvariantJev(backend, alpha=0.99, k_min=3, prior="none", beta=0.0)
    t0 = time.perf_counter()
    f = inv._plain_f(states, task.question.text, options)
    seconds = time.perf_counter() - t0
    pi = softmax(f)
    plans = [inv._consider(pi[i], options) for i in range(len(states))]

    out = {"model": args.model, "task": args.task, "n": args.n, "seed": args.seed,
           "offset": args.offset, "indices": idx, "states": states,
           "dtype": args.dtype, "batch_size": args.batch_size,
           "seconds": seconds, "labels": labels, "options": options,
           "f": f.tolist(), "pi": pi.tolist(),
           "pred": pi.argmax(1).tolist(),
           "C": [c for c, _ in plans],
           "m": [len(c) for c, _ in plans]}
    with open(args.out, "w") as fh:
        json.dump(out, fh)
    m = np.array(out["m"])
    print(f"plain pointwise pi: {seconds:.1f}s, m mean={m.mean():.2f} "
          f"median={np.median(m):.0f} max={m.max()}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
