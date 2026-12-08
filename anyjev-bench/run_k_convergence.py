#!/usr/bin/env python
"""Convergence study of IJev on items with exactly K options.

Two prior modes:
  batch : the published method, prior recomputed each round (items coupled).
  fixed : the round-1 prior is frozen, so each item's order follows a
          deterministic map on the K! orders and must cycle within K!+1 steps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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


def load_pool(k):
    items = []
    for it in E.load_typed_choices():
        if len(it["options"]) == k:
            it = dict(it); it["group"] = "typed"
            items.append(it)
    for it in E.load_jevbench(os.path.join(HERE, "data", "jevbench")):
        if len(it["options"]) == k:
            it = dict(it); it["group"] = "jevbench"
            items.append(it)
    for it in E.load_mmlu_pro(100, 0):
        if len(it["options"]) == k:
            it = dict(it); it["group"] = "mmlu_pro"
            items.append(it)
    return items


def state_hash(orders):
    h = hashlib.blake2b(digest_size=16)
    for o in orders:
        h.update(bytes(int(x) for x in o))
    return h.digest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--max-rounds", type=int, required=True)
    ap.add_argument("--prior-mode", choices=["batch", "fixed"], default="batch")
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    backend = HFBackend(args.model, device="cuda", dtype=args.dtype,
                        batch_size=args.batch_size)
    reader = E.Reader(backend, backend.tokenizer)
    items = load_pool(args.k)
    for it in items:
        it["state"] = render_state(it["state"])
    y = np.asarray([it["label"] for it in items])

    f = reader.pointwise(items)
    pi = [E.softmax(x) for x in f]
    orders = [E.sort_by_dist(pi[i], it["options"]) for i, it in enumerate(items)]

    seen_item = [{tuple(o): 0} for o in orders]
    first_repeat = [None] * len(items)
    period = [None] * len(items)
    fixed = [False] * len(items)
    joint = {state_hash(orders): 0}
    joint_repeat = None
    changed_hist, time_hist = [], []
    r_hist = []
    frozen = None

    for t in range(1, args.max_rounds + 1):
        t0 = time.perf_counter()
        raw_lp = reader.listings(items, orders)
        raw = {key: E.softmax(v) for key, v in raw_lp.items()}
        priors = E.compute_priors(raw, items)
        if args.prior_mode == "fixed":
            if frozen is None:
                frozen = priors
            priors = frozen
        r = E.cyclic_decision(raw, items, orders, priors, args.beta)
        r_hist.append([x.tolist() for x in r])
        new_orders = [E.sort_by_dist(r[i], it["options"]) for i, it in enumerate(items)]
        changed = int(sum(a != b for a, b in zip(orders, new_orders)))
        changed_hist.append(changed)
        time_hist.append(time.perf_counter() - t0)

        for i, o in enumerate(new_orders):
            key = tuple(o)
            if first_repeat[i] is None and key in seen_item[i]:
                first_repeat[i] = t
                period[i] = t - seen_item[i][key]
            if first_repeat[i] is None:
                seen_item[i][key] = t
            if tuple(new_orders[i]) == tuple(orders[i]):
                fixed[i] = True
        orders = new_orders
        h = state_hash(orders)
        if joint_repeat is None and h in joint:
            joint_repeat = {"t": t, "period": t - joint[h]}
        if joint_repeat is None:
            joint[h] = t
        if joint_repeat is not None:
            break
        if args.prior_mode == "fixed" and all(x is not None for x in first_repeat):
            break
        if t % 10 == 0:
            print(f"K={args.k} {args.prior_mode} round {t}/{args.max_rounds} "
                  f"changed {changed}/{len(items)} joint_repeat {joint_repeat}", flush=True)

    R = [[np.asarray(x) for x in rt] for rt in r_hist]
    uni = E.all_rules(R)["avg_all"]
    P = E.pad_stack(uni)
    s = metrics.summarize(P, y, P)
    best = None
    for T in range(1, len(R) + 1):
        for rule, rows in E.all_rules(R[:T]).items():
            mm = metrics.summarize(E.pad_stack(rows), y, E.pad_stack(rows))
            cand = (mm["acc"], -mm["nll"], T, rule)
            if best is None or cand[:2] > best[:2]:
                best = cand
                best_m = {k: float(mm[k]) for k in ("acc", "ece", "brier", "nll")}

    fr = [x for x in first_repeat if x is not None]
    res = {
        "model": args.model, "k": args.k, "n": len(items),
        "prior_mode": args.prior_mode, "beta": args.beta,
        "max_rounds": args.max_rounds, "rounds_run": len(R),
        "k_factorial": math.factorial(args.k),
        "first_repeat": first_repeat, "period": period, "fixed_point": fixed,
        "joint_repeat": joint_repeat, "changed_hist": changed_hist,
        "round_seconds": time_hist,
        "frac_fixed": float(np.mean(fixed)),
        "frac_repeat": len(fr) / len(items),
        "median_first_repeat": float(np.median(fr)) if fr else None,
        "max_first_repeat": int(max(fr)) if fr else None,
        "period_counts": {str(p): int(sum(1 for x in period if x == p)) for p in set(period) if p},
        "metrics_Tmax": {k: float(s[k]) for k in ("acc", "ece", "brier", "nll")},
        "best": {"T": best[2], "rule": best[3], **best_m},
        "r_hist": r_hist, "labels": y.tolist(),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(res, fh)
    print("wrote", args.out, json.dumps({k: res[k] for k in
          ("n", "rounds_run", "frac_fixed", "frac_repeat", "median_first_repeat",
           "max_first_repeat", "joint_repeat", "period_counts")}))


if __name__ == "__main__":
    main()
