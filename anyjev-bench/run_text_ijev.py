#!/usr/bin/env python
"""IJev started from the text-sorted (lexicographic) invariant order."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--n", type=int, default=799)
    ap.add_argument("--per-category", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--temp", type=float, default=1.0,
                    help="readout temperature applied to listing probabilities")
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
    orders = [sorted(range(len(it["options"])), key=lambda j: it["options"][j])
              for it in items]
    init_orders = [list(o) for o in orders]

    R, changed, secs = [], [], []
    for t in range(args.max_rounds):
        r, orders, sec = E.run_round(reader, items, orders, args.beta, temp=args.temp)
        R.append(r)
        secs.append(sec)
        changed.append(int(sum(a != b for a, b in zip(
            orders, init_orders if t == 0 else prev_orders))))
        prev_orders = [list(o) for o in orders]
        if (t + 1) % 5 == 0:
            print(f"{args.task} {args.model.split('/')[-1]} round {t+1}/{args.max_rounds} "
                  f"changed {changed[-1]}/{len(items)}", flush=True)

    changed_hist = changed
    uni = E.all_rules(R)["avg_all"]
    P = E.pad_stack(uni)
    s = metrics.summarize(P, y, P)
    best = None
    for T in range(1, len(R) + 1):
        for rule, rows in E.all_rules(R[:T]).items():
            P = E.pad_stack(rows)
            mm = metrics.summarize(P, y, P)
            cand = (mm["acc"], -mm["nll"], T, rule)
            if best is None or cand[:2] > best[:2]:
                best = cand
                best_m = {k: float(mm[k]) for k in ("acc", "ece", "brier", "nll")}
    res = {"model": args.model, "task": args.task, "n": len(items),
           "seed": args.seed, "beta": args.beta, "temp": args.temp,
           "max_rounds": args.max_rounds,
           "rounds_run": len(R), "dtype": args.dtype, "batch_size": args.batch_size,
           "init": "text", "initial_orders": init_orders,
           "labels": y.tolist(), "changed_hist": changed_hist,
           "round_seconds": secs, "r_hist": [[x.tolist() for x in rt] for rt in R],
           "metrics": {k: float(s[k]) for k in ("acc", "ece", "brier", "nll")},
           "best": {"T": best[2], "rule": best[3], **best_m}}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(res, fh)
    print("wrote", args.out, {k: round(v, 4) for k, v in res["metrics"].items()})


if __name__ == "__main__":
    main()
