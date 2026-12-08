"""Run InvariantJev and its baselines on a bench task.

Example:
  python run_invariantjev.py --model ../models/Qwen3-1.7B --task banking20 --n 100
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

from invariantjev import InvariantJev, read_listwise  # noqa: E402


def map_back(probs: np.ndarray, perm) -> np.ndarray:
    """probs columns follow perm[j] = original index at new position j."""
    out = np.empty_like(probs)
    for j, orig in enumerate(perm):
        out[:, orig] = probs[:, j]
    return out


def run_order(backend, states, q, options, cfg, only_invariant=False, only_runoff=False):
    """Methods on one option order; returns probs in that order."""
    t0 = time.perf_counter()
    out = {}
    times = {}

    if only_runoff:
        runoff = InvariantJev(backend, alpha=cfg["alpha"], k_min=cfg["k_min"],
                              beta=0.0, prior="none")
        t = time.perf_counter()
        out["Runoff"] = runoff.decide_batch(states, q.text, options)
        times["Runoff"] = time.perf_counter() - t
        out["_times"] = times
        return out

    if not only_invariant:
        t = time.perf_counter()
        out["Listwise"] = read_listwise(backend, states, q.text, options)
        times["Listwise"] = time.perf_counter() - t

        d = Decider(backend, prior="batch", record_content_free=False)
        t = time.perf_counter()
        decs = d.decide_batch(states, q, level="L0")
        out["AnyJev-L0"] = np.stack([dec.probs for dec in decs])
        out["AnyJev-L0-perm"] = np.stack([
            marginalize(dec.diagnostics["p_pos_raw"], dec.diagnostics["perms"], "logmean")
            for dec in decs
        ])
        times["AnyJev-L0"] = time.perf_counter() - t
        times["AnyJev-L0-perm"] = times["AnyJev-L0"]

        runoff = InvariantJev(backend, alpha=cfg["alpha"], k_min=cfg["k_min"],
                              beta=0.0, prior="none")
        t = time.perf_counter()
        out["Runoff"] = runoff.decide_batch(states, q.text, options)
        times["Runoff"] = time.perf_counter() - t

    inv = InvariantJev(backend, alpha=cfg["alpha"], k_min=cfg["k_min"],
                       beta=cfg["beta"], prior=cfg["prior"],
                       probes=cfg["probe_states"], min_prior_n=cfg["min_prior_n"],
                       pointwise_cyclic=cfg["pointwise_cyclic"],
                       pointwise_cycle_mode=cfg["pointwise_cycle_mode"],
                       pointwise_shared=cfg["pointwise_shared"],
                       verbose=True)
    t = time.perf_counter()
    out["InvariantJev"], meta = inv.decide_batch(
        states, q.text, options, return_meta=True
    )
    times["InvariantJev"] = time.perf_counter() - t
    out["_meta"] = {"m_mean": float(np.mean([m["m"] for m in meta])),
                    "m_values": [int(m["m"]) for m in meta],
                    "prior": inv.prior, "beta": inv.beta,
                    "prior_used_share": float(np.mean([m["prior_used"] for m in meta])),
                    "seconds": time.perf_counter() - t0}
    out["_meta_items"] = meta
    out["_times"] = times
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", default="banking20")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle-seed", type=int, default=1234)
    ap.add_argument("--alpha", type=float, default=0.99)
    ap.add_argument("--k-min", type=int, default=3)
    ap.add_argument("--beta", type=float, default=None,
                    help="prior strength; default 0.75 for batch, 1.0 for content-free")
    ap.add_argument("--prior", default="content_free",
                    choices=["content_free", "batch", "none"])
    ap.add_argument("--min-prior-n", type=int, default=8,
                    help="batch-prior minimum states per candidate-set size")
    ap.add_argument("--probes", type=int, default=1, choices=[1, 3])
    ap.add_argument("--only-invariant", action="store_true",
                    help="skip Listwise/AnyJev/Runoff; run only InvariantJev")
    ap.add_argument("--only-runoff", action="store_true",
                    help="run only the Runoff baseline")
    ap.add_argument("--full-set", action="store_true",
                    help="set the consideration set to all K options")
    ap.add_argument("--pointwise-cyclic", action="store_true",
                    help="average pointwise yes/no log-odds over cyclic option-list orders")
    ap.add_argument("--pointwise-cycle-mode", default="pointwise",
                    choices=["pointwise", "text", "input"],
                    help="base order for cyclic pointwise scoring")
    ap.add_argument("--no-pointwise-shared", action="store_true",
                    help="use full prompts instead of the shared-prefix path")
    ap.add_argument("--device", default=_default_device())
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-save-items", action="store_true",
                    help="skip the per-item predictions file")
    args = ap.parse_args()

    probe_states = ("",)
    if args.probes == 3:
        probe_states = ("N/A", "", "[MASK]")
    beta = args.beta
    if beta is None:
        beta = 0.75 if args.prior == "batch" else 1.0
    cfg = {"alpha": args.alpha, "k_min": args.k_min, "beta": beta,
           "prior": args.prior, "min_prior_n": args.min_prior_n,
           "pointwise_cyclic": args.pointwise_cyclic,
           "pointwise_cycle_mode": args.pointwise_cycle_mode,
           "pointwise_shared": not args.no_pointwise_shared,
           "probe_states": probe_states}

    backend = HFBackend(args.model, device=args.device, dtype=args.dtype,
                        batch_size=args.batch_size)
    task = get_task(args.task)
    test, _ = task.split(args.n, 0, args.seed)
    states = [s for s, _ in test]
    labels = [y for _, y in test]
    options = list(task.question.options)
    if args.full_set:
        args.alpha = 0.0
        args.k_min = len(options)
    cfg["alpha"], cfg["k_min"] = args.alpha, args.k_min

    rng = random.Random(args.shuffle_seed)
    perm = list(range(len(options)))
    rng.shuffle(perm)
    shuffled_options = [options[i] for i in perm]
    q_shuffled = Question.choice(task.question.text, shuffled_options,
                                 name=task.question.name)

    orig = run_order(backend, states, task.question, options, cfg,
                     only_invariant=args.only_invariant, only_runoff=args.only_runoff)
    print("order original done", flush=True)
    shuf = run_order(backend, states, q_shuffled, shuffled_options, cfg,
                     only_invariant=args.only_invariant, only_runoff=args.only_runoff)
    print("order shuffled done", flush=True)

    res_beta = 0.0 if args.only_runoff else beta
    res_prior = "none" if args.only_runoff else args.prior
    results = {
        "model": args.model, "task": args.task, "n": args.n, "seed": args.seed,
        "shuffle_seed": args.shuffle_seed, "device": args.device,
        "dtype": args.dtype, "batch_size": args.batch_size,
        "alpha": args.alpha, "k_min": args.k_min, "beta": res_beta,
        "prior": res_prior, "min_prior_n": args.min_prior_n,
        "pointwise_cyclic": args.pointwise_cyclic,
        "pointwise_cycle_mode": args.pointwise_cycle_mode,
        "pointwise_shared": not args.no_pointwise_shared,
        "full_set": args.full_set, "only_invariant": args.only_invariant,
        "probes": list(probe_states), "methods": {},
        "times_per_order_s": {**orig["_times"], **{k + "_shuf": v for k, v in shuf["_times"].items()}},
    }
    print(f"task={args.task} n={args.n} model={os.path.basename(args.model)}")
    print(f"{'method':<18}{'acc':>8}{'flip':>8}{'ece':>8}{'brier':>8}{'nll':>8}")
    names = (("Runoff",) if args.only_runoff else
             ("InvariantJev",) if args.only_invariant else
             ("Listwise", "AnyJev-L0-perm", "AnyJev-L0", "Runoff", "InvariantJev"))
    for name in names:
        po = orig[name]
        ps = map_back(shuf[name], perm)
        summary = metrics.summarize(po, labels, ps)
        results["methods"][name] = summary
        print(f"{name:<18}{summary['acc']:8.3f}{summary['flip']:8.3f}"
              f"{summary['ece']:8.3f}{summary['brier']:8.3f}{summary['nll']:8.3f}")
    if "_meta" in orig:
        results["invariantjev_meta"] = orig["_meta"]
    for k, v in orig["_times"].items():
        print(f"time {k:<14}{v:8.1f}s per order")
    if "_meta" in orig:
        print(f"InvariantJev mean candidate set m={orig['_meta']['m_mean']:.2f}, "
              f"time={orig['_meta']['seconds']:.1f}s per order")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        if not args.no_save_items:
            items_path = (args.out[:-5] if args.out.endswith(".json") else args.out) + "_items.json"
            items = {
                "model": args.model, "task": args.task, "n": args.n,
                "seed": args.seed, "shuffle_seed": args.shuffle_seed,
                "alpha": args.alpha, "k_min": args.k_min, "beta": res_beta,
                "prior": res_prior, "min_prior_n": args.min_prior_n,
                "pointwise_cyclic": args.pointwise_cyclic,
                "pointwise_cycle_mode": args.pointwise_cycle_mode,
                "pointwise_shared": not args.no_pointwise_shared,
                "full_set": args.full_set,
                "options": options, "labels": labels, "states": states,
                "shuffle_perm": perm,
                "methods": {
                    name: {
                        "orig": orig[name].tolist(),
                        "shuf": shuf[name].tolist(),
                        "shuf_back": map_back(shuf[name], perm).tolist(),
                        "pred_orig": orig[name].argmax(1).tolist(),
                        "pred_shuf": shuf[name].argmax(1).tolist(),
                    }
                    for name in names
                },
            }
            if "_meta_items" in orig:
                items["invariantjev_meta"] = {
                    "orig": orig["_meta_items"],
                    "shuf": shuf["_meta_items"],
                }
            with open(items_path, "w") as f:
                json.dump(items, f)
            results["items_file"] = items_path
            print("wrote", items_path)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
