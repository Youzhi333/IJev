#!/usr/bin/env python
"""Effect of readout temperature on AnyJev-L0 and IJev."""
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
from bench import metrics  # noqa: E402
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


def temp_softmax(x, tau):
    x = np.asarray(x, dtype=np.float64)
    x = x / tau
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--n", type=int, default=799)
    ap.add_argument("--per-category", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tau", type=float, required=True)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--max-rounds", type=int, default=20)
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
    f = reader.pointwise(items)
    pi = [temp_softmax(x, args.tau) for x in f]
    orders = [E.sort_by_dist(pi[i], it["options"]) for i, it in enumerate(items)]
    init_orders = [list(o) for o in orders]

    raw_lp = reader.listings(items, orders)
    raw = {key: temp_softmax(v, args.tau) for key, v in raw_lp.items()}
    priors = E.compute_priors(raw, items)
    l0 = E.cyclic_decision(raw, items, orders, priors, args.beta)
    P = E.pad_stack(l0)
    l0_metrics = metrics.summarize(P, y, P)

    R, secs = [], []
    for t in range(args.max_rounds):
        t0 = time.perf_counter()
        raw_lp = reader.listings(items, orders)
        raw = {key: temp_softmax(v, args.tau) for key, v in raw_lp.items()}
        priors = E.compute_priors(raw, items)
        r = E.cyclic_decision(raw, items, orders, priors, args.beta)
        orders = [E.sort_by_dist(r[i], it["options"]) for i, it in enumerate(items)]
        R.append(r)
        secs.append(time.perf_counter() - t0)
        if (t + 1) % 5 == 0:
            print(f"{args.task} tau={args.tau} round {t+1}/{args.max_rounds}", flush=True)

    uni = E.all_rules(R)["avg_all"]
    Pm = E.pad_stack(uni)
    s = metrics.summarize(Pm, y, Pm)
    best = None
    for T in range(1, len(R) + 1):
        for rule, rows in E.all_rules(R[:T]).items():
            PP = E.pad_stack(rows)
            mm = metrics.summarize(PP, y, PP)
            cand = (mm["acc"], -mm["nll"], T, rule)
            if best is None or cand[:2] > best[:2]:
                best = cand
                best_m = {k: float(mm[k]) for k in ("acc", "ece", "brier", "nll")}
    res = {"model": args.model, "task": args.task, "n": len(items),
           "tau": args.tau, "beta": args.beta, "rounds_run": len(R),
           "dtype": args.dtype, "batch_size": args.batch_size,
           "initial_orders": init_orders, "labels": y.tolist(),
           "round_seconds": secs,
           "l0": {k: float(l0_metrics[k]) for k in ("acc", "ece", "brier", "nll")},
           "metrics": {k: float(s[k]) for k in ("acc", "ece", "brier", "nll")},
           "best": {"T": best[2], "rule": best[3], **best_m},
           "r_hist": [[x.tolist() for x in rt] for rt in R]}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(res, fh)
    print("wrote", args.out, "L0", {k: round(v, 3) for k, v in res["l0"].items()},
          "IJev", {k: round(v, 3) for k, v in res["metrics"].items()})


if __name__ == "__main__":
    main()
