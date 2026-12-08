#!/usr/bin/env python
"""IJev with iterative option pruning (speedup study).

After round 0 (pointwise pi) and after every cyclic round, remove at most k of
the lowest-probability surviving options whose probability is below tau, while
never dropping below p options.  The cyclic average then runs only over the
surviving set.  Removed options get probability zero, so accuracy/NLL include
the recall risk.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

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


def prune(probs, current, k, p, tau):
    """Remove at most k lowest-probability options below tau, floor p."""
    order = sorted(current, key=lambda j: (probs[j], j))
    removed = 0
    keep = list(current)
    for j in order:
        if removed >= k or len(keep) <= p:
            break
        if probs[j] < tau:
            keep.remove(j)
            removed += 1
        else:
            break
    return sorted(keep, key=lambda j: (-probs[j], j))


def map_probs(probs_by_shift, order, K, beta, prior_by_shift):
    m = len(order)
    lp = np.zeros(K)
    cnt = np.zeros(K)
    for s in range(m):
        p = np.clip(np.asarray(probs_by_shift[s], dtype=np.float64), E.EPS, None)
        if beta > 0 and prior_by_shift.get(s) is not None:
            b = np.clip(prior_by_shift[s], E.EPS, None)
            p = np.clip(p / b ** beta, E.EPS, None)
            p = p / p.sum()
        for j in range(m):
            gidx = order[(s + j) % m]
            lp[gidx] += np.log(p[j])
            cnt[gidx] += 1
    r = np.zeros(K)
    valid = cnt > 0
    r[valid] = np.exp(lp[valid] / cnt[valid])
    tot = r.sum()
    return r / tot if tot > 0 else np.full(K, 1.0 / K)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--n", type=int, default=799)
    ap.add_argument("--per-category", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--p", type=int, required=True)
    ap.add_argument("--tau", type=str, default="1e-8",
                    help="fixed threshold, or 'dyn' for 1e-12/1e-10/1e-8/1e-6")
    ap.add_argument("--tau0", type=float, default=1e-12)
    ap.add_argument("--temp", type=float, default=1.0,
                    help="readout temperature (not the pruning threshold)")
    ap.add_argument("--init", default="pointwise", choices=["pointwise", "text"],
                    help="initial order; text mode starts pruning after round 1")
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--max-rounds", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dynamic = args.tau == "dyn"
    tau_fixed = None if dynamic else float(args.tau)
    # dynamic schedule by quarter of the round budget (round 1-indexed)
    q = max(1, args.max_rounds // 4)
    sched = [1e-12] * q + [1e-10] * q + [1e-8] * q + [1e-6] * (args.max_rounds - 3 * q)

    backend = HFBackend(args.model, device="cuda", dtype=args.dtype,
                        batch_size=args.batch_size)
    reader = E.Reader(backend, backend.tokenizer)
    items = load_items(args)
    for it in items:
        it["state"] = render_state(it["state"])
    y = np.asarray([it["label"] for it in items])
    K = max(len(it["options"]) for it in items)
    def tsoftmax(x):
        x = np.asarray(x, dtype=np.float64) / args.temp
        x = x - np.max(x, axis=-1, keepdims=True)
        e = np.exp(x)
        return e / e.sum(axis=-1, keepdims=True)
    if args.init == "text":
        # Lexicographic (text-sorted) initial order; no pointwise pass and no
        # round-0 pruning. Pruning starts after the first cyclic round.
        orders = [sorted(range(len(it["options"])), key=lambda j: it["options"][j])
                  for it in items]
        pi = None
    else:
        f = reader.pointwise(items)
        pi = [tsoftmax(x) for x in f]
        sets = [prune(pi[i], list(range(len(it["options"]))), args.k, args.p, args.tau0)
                for i, it in enumerate(items)]
        orders = [sorted(s, key=lambda j: (-pi[i][j], items[i]["options"][j]))
                  for i, s in enumerate(sets)]

    R, opt_hist, time_hist, removed_hist = [], [], [], []
    start = time.perf_counter()
    for t in range(args.max_rounds):
        tau_t = sched[t] if dynamic else tau_fixed
        t0 = time.perf_counter()
        raw_lp = reader.listings(items, orders)
        raw = {key: tsoftmax(v) for key, v in raw_lp.items()}
        # priors over (group, m, shift): pool items with the same current set size
        by_m, by_gm = defaultdict(list), defaultdict(list)
        for i, it in enumerate(items):
            m = len(orders[i])
            by_m[m].append(i)
            by_gm[(it["group"], m)].append(i)
        pri = {}
        for m, idxs in by_m.items():
            if len(idxs) < 2:
                continue
            for s in range(m):
                b = np.stack([raw[(i, s)] for i in idxs]).mean(0)
                b = np.clip(b, E.EPS, None)
                pri[("m", m, s)] = b / b.sum()
        for (g, m), idxs in by_gm.items():
            if len(idxs) < 8:
                continue
            for s in range(m):
                b = np.stack([raw[(i, s)] for i in idxs]).mean(0)
                b = np.clip(b, E.EPS, None)
                pri[("g", g, m, s)] = b / b.sum()
        r = []
        for i, it in enumerate(items):
            m = len(orders[i])
            pr = {}
            for s in range(m):
                b = pri.get(("g", it["group"], m, s))
                if b is None:
                    b = pri.get(("m", m, s))
                pr[s] = b
            r.append(map_probs([raw[(i, s)] for s in range(m)], orders[i], K, args.beta, pr))
        R.append(r)
        time_hist.append(time.perf_counter() - t0)
        opt_hist.append(np.mean([len(o) for o in orders]))
        # prune with this round's distribution, then reorder survivors
        new_orders = []
        removed = 0
        for i, it in enumerate(items):
            keep = prune(r[i], orders[i], args.k, args.p, tau_t)
            removed += len(orders[i]) - len(keep)
            new_orders.append(sorted(keep, key=lambda j: (-r[i][j], it["options"][j])))
        removed_hist.append(removed)
        orders = new_orders
        if (t + 1) % 5 == 0:
            print(f"{args.task} k={args.k} p={args.p} tau={args.tau} round {t+1}/"
                  f"{args.max_rounds} mean set {opt_hist[-1]:.1f}", flush=True)

    Rm = [E.pad_stack(rr) for rr in R]
    final = Rm[-1]
    s_final = metrics.summarize(final, y, final)
    uni = np.mean(np.stack(Rm), axis=0)
    s_uni = metrics.summarize(uni, y, uni)
    best = None
    for T in range(1, len(Rm) + 1):
        for rule, rows in E.all_rules(Rm[:T]).items():
            Pp = E.pad_stack(rows)
            mm = metrics.summarize(Pp, y, Pp)
            cand = (mm["acc"], -mm["nll"], T, rule)
            if best is None or cand[:2] > best[:2]:
                best = cand
                best_m = {k: float(mm[k]) for k in ("acc", "ece", "brier", "nll")}
    surv = [y[i] in set(orders[i]) for i in range(len(items))]
    res = {"model": args.model, "task": args.task, "n": len(items), "K": K,
           "seed": args.seed, "init": args.init, "k": args.k, "p": args.p, "tau": args.tau,
           "tau0": args.tau0, "temp": args.temp, "beta": args.beta, "max_rounds": args.max_rounds,
           "rounds_run": len(R), "dtype": args.dtype, "batch_size": args.batch_size,
           "labels": y.tolist(), "options_hist": opt_hist,
           "removed_hist": removed_hist, "round_seconds": time_hist,
           "total_seconds": time.perf_counter() - start,
           "recall": float(np.mean(surv)),
           "final": {k: float(s_final[k]) for k in ("acc", "ece", "brier", "nll")},
           "uniform": {k: float(s_uni[k]) for k in ("acc", "ece", "brier", "nll")},
           "best": {"T": best[2], "rule": best[3], **best_m}}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(res, fh)
    print("wrote", args.out, "recall", res["recall"],
          "uniform", {k: round(v, 3) for k, v in res["uniform"].items()},
          "mean set", round(float(np.mean(opt_hist[-5:])), 2))


if __name__ == "__main__":
    main()
