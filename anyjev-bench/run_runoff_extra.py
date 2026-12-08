#!/usr/bin/env python
"""Runoff, Runoff+prior, and Runoff-initialized iteration on any benchmark.

Runoff (no prior): pointwise consideration set covering 99% of the pointwise
mass (at least k_min options), cyclic comparisons over that set, no label prior.
Runoff+prior applies the same batch position prior as IJev (beta=1.0).
Runoff+iter uses Runoff as round 1 and then runs full-set IJev rounds.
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


def consideration(pi, alpha, k_min):
    order = np.argsort(-pi)
    c = np.cumsum(pi[order])
    k = int(np.searchsorted(c, alpha) + 1)
    k = max(k_min, min(k, len(pi)))
    return order[:k].tolist()


def priors_over_m(probs, items, cands, min_group=8, min_k=2):
    by_m, by_gm = defaultdict(list), defaultdict(list)
    for i, it in enumerate(items):
        m = len(cands[i])
        by_m[m].append(i)
        by_gm[(it["group"], m)].append(i)
    pri = {}
    for m, idxs in by_m.items():
        if len(idxs) < min_k:
            continue
        for s in range(m):
            b = np.stack([probs[(i, s)] for i in idxs]).mean(0)
            b = np.clip(b, E.EPS, None)
            pri[("m", m, s)] = b / b.sum()
    for (g, m), idxs in by_gm.items():
        if len(idxs) < min_group:
            continue
        for s in range(m):
            b = np.stack([probs[(i, s)] for i in idxs]).mean(0)
            b = np.clip(b, E.EPS, None)
            pri[("g", g, m, s)] = b / b.sum()
    return pri


def runoff_rows(probs, items, cands, beta, pi):
    pri = priors_over_m(probs, items, cands) if beta > 0 else {}
    out = []
    for i, it in enumerate(items):
        m = len(cands[i])
        K = len(it["options"])
        lp = np.zeros(K)
        cnt = np.zeros(K)
        for s in range(m):
            p = np.clip(probs[(i, s)], E.EPS, None)
            if beta > 0:
                b = pri.get(("g", it["group"], m, s))
                if b is None:
                    b = pri.get(("m", m, s))
                if b is not None:
                    p = np.clip(p / np.clip(b, E.EPS, None) ** beta, E.EPS, None)
                    p = p / p.sum()
            for j in range(m):
                gidx = cands[i][(s + j) % m]
                lp[gidx] += np.log(p[j])
                cnt[gidx] += 1
        log_r = np.full(K, -np.inf)
        valid = cnt > 0
        log_r[valid] = lp[valid] / cnt[valid]
        r = np.exp(log_r)
        tot = r.sum()
        if not np.isfinite(tot) or tot <= 0:
            r = np.zeros(K)
            r[cands[i]] = 1.0
            tot = r.sum()
        r = r / tot
        row = np.asarray(pi[i], dtype=np.float64).copy()
        row[cands[i]] = row[cands[i]].sum() * r[cands[i]]
        out.append(row / row.sum())
    return out


def temp_softmax(x, temp):
    """Softmax with readout temperature (temp=1 is the standard E.softmax)."""
    x = np.asarray(x, dtype=np.float64) / temp
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def runoff_probs(reader, items, cands, beta, pi, temp=1.0):
    raw_lp = reader.listings(items, cands)
    probs = {k: temp_softmax(v, temp) for k, v in raw_lp.items()}
    return runoff_rows(probs, items, cands, beta, pi), cands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--n", type=int, default=799)
    ap.add_argument("--per-category", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=0.99)
    ap.add_argument("--k-min", type=int, default=3)
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--both", action="store_true",
                    help="compute Runoff (beta=0) and Runoff+prior (beta=1) in one pass")
    ap.add_argument("--max-rounds", type=int, default=0,
                    help="0 = single pass; otherwise total rounds including Runoff")
    ap.add_argument("--iter-beta", type=float, default=1.0,
                    help="prior strength for rounds 2..T of the Runoff-init iteration")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--temp", type=float, default=1.0,
                    help="readout temperature applied to pointwise and listing probabilities")
    ap.add_argument("--device", default=E._default_device())
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    backend = HFBackend(args.model, device=args.device, dtype=args.dtype,
                        batch_size=args.batch_size)
    reader = E.Reader(backend, backend.tokenizer)
    items = load_items(args)
    for it in items:
        it["state"] = render_state(it["state"])
    y = np.asarray([it["label"] for it in items])
    t0 = time.perf_counter()
    f = reader.pointwise(items)
    pi = [temp_softmax(x, args.temp) for x in f]
    cands = [consideration(p, args.alpha, args.k_min) for p in pi]
    betas = [0.0, 1.0] if args.both else [args.beta]
    raw_lp = reader.listings(items, cands)
    probs = {k: temp_softmax(v, args.temp) for k, v in raw_lp.items()}
    rows_by_beta = {b: runoff_rows(probs, items, cands, b, pi) for b in betas}
    r0 = rows_by_beta[betas[0]]
    pass_s = time.perf_counter() - t0

    res = {"model": args.model, "task": args.task, "n": len(items), "seed": args.seed,
           "alpha": args.alpha, "k_min": args.k_min, "beta": args.beta,
           "temp": args.temp,
           "max_rounds": args.max_rounds, "dtype": args.dtype,
           "batch_size": args.batch_size, "pass_seconds": pass_s,
           "m_mean": float(np.mean([len(c) for c in cands])),
           "labels": y.tolist(), "options": items[0]["options"] if len(set(len(i["options"]) for i in items)) == 1 else None,
           "candidates": cands, "r0": [r.tolist() for r in r0]}

    if args.max_rounds <= 0:
        res["variants"] = {}
        for b in betas:
            P = E.pad_stack(rows_by_beta[b])
            s = metrics.summarize(P, y, P)
            res["variants"][f"beta{b}"] = {**{k: float(s[k]) for k in ("acc", "ece", "brier", "nll")}, "flip": 0.0}
        res["metrics"] = res["variants"][f"beta{args.beta}"]
        res["rounds_run"] = 1
    else:
        orders = [E.sort_by_dist(r0[i], it["options"]) for i, it in enumerate(items)]
        R = [r0]
        t_hist = []
        for t in range(1, args.max_rounds):
            r, orders, sec = E.run_round(reader, items, orders, beta=args.iter_beta)
            R.append(r)
            t_hist.append(sec)
        res["rounds_run"] = len(R)
        res["round_seconds"] = t_hist
        res["r_hist"] = [[r.tolist() for r in rt] for rt in R]
        rules = E.all_rules(R)
        best = None
        for T in range(1, len(R) + 1):
            rr = E.all_rules(R[:T])
            for rule, rows in rr.items():
                P = E.pad_stack(rows)
                s = metrics.summarize(P, y, P)
                cand = (s["acc"], -s["nll"], T, rule)
                if best is None or cand[:2] > best[:2]:
                    best = cand
                    best_m = {k: float(s[k]) for k in ("acc", "ece", "brier", "nll")}
        res["best"] = {"T": best[2], "rule": best[3], **best_m, "flip": 0.0}
        uni = E.all_rules(R)["avg_all"]
        P = E.pad_stack(uni)
        s = metrics.summarize(P, y, P)
        res["metrics"] = {k: float(s[k]) for k in ("acc", "ece", "brier", "nll")}
        res["metrics"]["flip"] = 0.0

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(res, fh)
    print(args.task, args.model.split("/")[-1], "m_mean %.2f" % res["m_mean"],
          "metrics", {k: round(v, 4) for k, v in res["metrics"].items()}, flush=True)


if __name__ == "__main__":
    main()
