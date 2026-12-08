#!/usr/bin/env python
"""Iterative InvariantJev on benchmarks with per-item option sets.

The main pipeline (iterative_fullset.py) assumes one option list for the whole
task.  MMLU-Pro, Typed Decisions and JevBench give each question its own option
list (and K varies), so this runner generalizes the same one-round operator:

  * pointwise pi per item (yes/no log-odds);
  * for each item, cyclic shifts of its current order, with the batch label
    prior estimated per (question-group, K, shift) from the same evaluation
    batch (label-free), falling back to a K-only prior;
  * log-average over shifts, softmax, re-sort, repeat for T rounds;
  * average round rules (uniform/log/exp/last-5).

Baselines (raw listwise and AnyJev-L0 = cyclic average + batch prior) are run on
the original order and on one per-item shuffle for the flip rate.  Iterative
runs are original-order only; flip is 0 by Proposition 1.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("ANYJEV_REPRO", os.path.join(os.path.dirname(_HERE), "AnyJev-repro")))
sys.path.insert(0, _HERE)

from anyjev.backends.hf import HFBackend  # noqa: E402
from anyjev.question import Question  # noqa: E402
from anyjev.readout import build_prompt, map_label_tokens, render_chat  # noqa: E402
from anyjev.state import render_state  # noqa: E402
from bench import metrics  # noqa: E402
from invariantjev import EPS, LETTERS, softmax  # noqa: E402


def _default_device() -> str:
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


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def load_banking20(n: int, seed: int) -> List[dict]:
    from bench.tasks import get_task
    task = get_task("banking20")
    idx = list(range(len(task.items)))
    random.Random(seed).shuffle(idx)
    idx = idx[:n]
    return [dict(state=task.items[i][0], qtext=task.question.text,
                 options=list(task.question.options), label=task.items[i][1],
                 group="banking20", id=str(i)) for i in idx]


def load_mmlu_pro(n_per_category: int = 100, seed: int = 0) -> List[dict]:
    from datasets import load_dataset
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    by: Dict[str, List[int]] = defaultdict(list)
    for i, row in enumerate(ds):
        by[row["category"]].append(i)
    rng = random.Random(seed)
    idx: List[int] = []
    for cat in sorted(by):
        pool = sorted(by[cat])
        idx += rng.sample(pool, min(n_per_category, len(pool)))
    items, skipped = [], 0
    for i in idx:
        r = ds[i]
        opts = [str(o) for o in r["options"]]
        if len(opts) < 2 or len(set(opts)) != len(opts) or any(o == "" for o in opts):
            skipped += 1
            continue
        items.append(dict(state=r["question"],
                          qtext="What is the correct answer to the question?",
                          options=opts, label=int(r["answer_index"]),
                          group=str(r["category"]), id=str(r["question_id"])))
    print(f"MMLU-Pro: {len(items)} items ({n_per_category}/category, seed {seed}), "
          f"skipped {skipped}", flush=True)
    return items


def load_typed_choices() -> List[dict]:
    from datasets import load_dataset
    ds = load_dataset("LocalLLaMA/typed-decisions", "all", split="test")
    items = []
    for row in ds:
        state = json.loads(row["state"])
        qs = json.loads(row["questions"])
        gold = json.loads(row["gold"])
        for qname, spec in qs.items():
            if spec.get("type") != "choice":
                continue
            crit = spec["criteria"]
            if isinstance(crit, dict):
                keys = list(crit.keys())
                opts = [f"{k}: {crit[k]}" for k in keys]
            else:
                keys = [str(c) for c in crit]
                opts = keys
            g = gold.get(qname, {})
            lab = str(g.get("label"))
            if lab not in keys:
                continue
            items.append(dict(state=state, qtext=spec["instructions"], options=opts,
                              label=keys.index(lab), group=f"{row['workflow']}/{qname}",
                              id=f"{row['id']}/{qname}"))
    print(f"Typed Decisions: {len(items)} choice questions", flush=True)
    return items


def load_jevbench(root: str) -> List[dict]:
    items = []
    for path in sorted(glob.glob(os.path.join(root, "datasets/public/*.jsonl"))):
        for line in open(path):
            if not line.strip():
                continue
            rec = json.loads(line)
            q = rec["question"]
            if q.get("type") != "choice":
                continue
            crit = q["criteria"]
            labels = list(crit)
            rubric = {k: (v or k) for k, v in crit.items()}
            text = q["instructions"] + "\nAllowed answers and rubric: " + json.dumps(rubric, ensure_ascii=False)
            state = rec["state"] if isinstance(rec["state"], str) else json.dumps(rec["state"], ensure_ascii=False)
            items.append(dict(state=state, qtext=text, options=labels,
                              label=labels.index(str(rec["expected"])),
                              group=f"K{len(labels)}", id=str(rec["id"])))
    print(f"JevBench: {len(items)} public choice items", flush=True)
    return items


# --------------------------------------------------------------------------
# reads
# --------------------------------------------------------------------------
class Reader:
    def __init__(self, backend, tok):
        self.backend = backend
        self.tok = tok
        self._ids: Dict[int, List[int]] = {}
        self.yes_ids = map_label_tokens(tok, ["Yes", "No"])

    def ids(self, k: int) -> List[int]:
        if k not in self._ids:
            self._ids[k] = map_label_tokens(self.tok, list(LETTERS[:k]))
        return self._ids[k]

    def _read(self, prompts: List[str], ids: List[List[int]]) -> List[np.ndarray]:
        pairs = sorted(zip(prompts, ids), key=lambda t: t[0])
        lps = self.backend.next_token_logprobs([p for p, _ in pairs], [i for _, i in pairs])
        return [np.asarray(lp, dtype=np.float64) for lp in lps]

    def pointwise(self, items: List[dict]) -> List[np.ndarray]:
        prompts, keys = [], []
        for i, it in enumerate(items):
            for j, opt in enumerate(it["options"]):
                pq = Question.noul(
                    f"{it['qtext']} Candidate answer: {opt}. Is this candidate the correct answer?",
                    name="pointwise")
                prompts.append(render_chat(self.tok, build_prompt(it["state"], pq, (0, 1))))
                keys.append((i, j))
        order = sorted(range(len(prompts)), key=lambda x: prompts[x])
        lps = self.backend.next_token_logprobs([prompts[x] for x in order],
                                               [self.yes_ids] * len(order))
        f = [np.empty(len(it["options"]), dtype=np.float64) for it in items]
        for x, lp in zip(order, lps):
            i, j = keys[x]
            f[i][j] = lp[0] - lp[1]
        return f

    def listings(self, items: List[dict], orders: List[List[int]]) -> Dict[tuple, np.ndarray]:
        prompts, ids, keys = [], [], []
        for i, it in enumerate(items):
            base = orders[i]
            k = len(base)
            lab_ids = self.ids(k)
            for s in range(k):
                listing = base[s:] + base[:s]
                q = Question.choice(it["qtext"], [it["options"][j] for j in listing],
                                    name="cyclic")
                prompts.append(render_chat(self.tok, build_prompt(it["state"], q, tuple(range(k)))))
                ids.append(lab_ids)
                keys.append((i, s))
        order = sorted(range(len(prompts)), key=lambda x: prompts[x])
        lps = self.backend.next_token_logprobs([prompts[x] for x in order],
                                               [ids[x] for x in order])
        out = {}
        for x, lp in zip(order, lps):
            out[keys[x]] = np.asarray(lp, dtype=np.float64)
        return out


_PRIOR_MIN_GROUP = 8
_PRIOR_MIN_K = 2


def compute_priors(raw: Dict[tuple, np.ndarray], items: List[dict]):
    """Position priors per (group,K,shift), with a K-only fallback. Label-free."""
    by_k, by_g = defaultdict(list), defaultdict(list)
    for i, it in enumerate(items):
        k = len(it["options"])
        by_k[k].append(i)
        by_g[(it["group"], k)].append(i)
    priors = {}
    for k, idxs in by_k.items():
        if len(idxs) < _PRIOR_MIN_K:
            continue
        for s in range(k):
            b = np.stack([raw[(i, s)] for i in idxs]).mean(axis=0)
            b = np.clip(b, EPS, None)
            priors[("k", k, s)] = b / b.sum()
    for (g, k), idxs in by_g.items():
        if len(idxs) < _PRIOR_MIN_GROUP:
            continue
        for s in range(k):
            b = np.stack([raw[(i, s)] for i in idxs]).mean(axis=0)
            b = np.clip(b, EPS, None)
            priors[("g", g, k, s)] = b / b.sum()
    return priors


def prior_for(priors, item, k, s, beta):
    if beta == 0:
        return None
    pr = priors.get(("g", item["group"], k, s))
    if pr is None:
        pr = priors.get(("k", k, s))
    return pr


def cyclic_decision(raw, items, orders, priors, beta):
    """One cyclic-average decision from an input order (no re-sorting)."""
    r = []
    for i, it in enumerate(items):
        k = len(it["options"])
        base = orders[i]
        log_r = np.zeros(k, dtype=np.float64)
        for s in range(k):
            listing = base[s:] + base[:s]
            p = np.array(raw[(i, s)], dtype=np.float64)
            pr = prior_for(priors, it, k, s, beta)
            if pr is not None:
                p = np.clip(p / pr ** beta, EPS, None)
                p = p / p.sum()
            lp = np.log(np.clip(p, EPS, None))
            for j, opt in enumerate(listing):
                log_r[opt] += lp[j]
        log_r /= k
        r.append(softmax(log_r))
    return r


def sort_by_dist(row: np.ndarray, options: List[str]) -> List[int]:
    return sorted(range(len(options)), key=lambda k: (-float(row[k]), options[k]))


def temp_softmax(x, temp=1.0):
    """Softmax with an optional readout temperature (temp=1 is the standard one)."""
    if temp == 1.0:
        return softmax(x)
    x = np.asarray(x, dtype=np.float64) / temp
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def run_round(reader: Reader, items, orders, beta, temp=1.0):
    t0 = time.perf_counter()
    raw_lp = reader.listings(items, orders)
    raw = {k: temp_softmax(v, temp) for k, v in raw_lp.items()}
    priors = compute_priors(raw, items)
    r = cyclic_decision(raw, items, orders, priors, beta)
    new_orders = [sort_by_dist(r[i], it["options"]) for i, it in enumerate(items)]
    return r, new_orders, time.perf_counter() - t0


def baseline(reader: Reader, items, orders, beta, temp=1.0):
    """Raw (shift 0) and AnyJev-L0 for one input order."""
    raw_lp = reader.listings(items, orders)
    raw = {k: temp_softmax(v, temp) for k, v in raw_lp.items()}
    priors = compute_priors(raw, items)
    raw_p = [raw[(i, 0)] for i in range(len(items))]
    l0 = cyclic_decision(raw, items, orders, priors, beta)
    return raw_p, l0


# --------------------------------------------------------------------------
# rules and metrics
# --------------------------------------------------------------------------
def pad_stack(rows):
    """Pad ragged per-item probability rows with zeros for the shared metrics."""
    if isinstance(rows, np.ndarray):
        return rows
    K = max(len(x) for x in rows)
    out = np.zeros((len(rows), K), dtype=np.float64)
    for i, x in enumerate(rows):
        out[i, :len(x)] = x
    return out


def expavg(rs, tau):
    T = len(rs)
    w = np.exp(-(T - np.arange(1, T + 1)) / tau)
    w /= w.sum()
    return np.sum(np.stack(rs) * w[:, None], axis=0)


def all_rules(R):
    """R[t][i] is the round-t distribution for item i (variable K). Returns
    rule name -> list of per-item distributions."""
    T, N = len(R), len(R[0])
    out = {
        "last": [R[-1][i] for i in range(N)],
        "avg_all": [np.mean([R[t][i] for t in range(T)], axis=0) for i in range(N)],
        "logavg_all": [softmax(np.mean([np.log(np.clip(R[t][i], EPS, None))
                                        for t in range(T)], axis=0)) for i in range(N)],
    }
    if T > 1:
        out["avg_skip_first"] = [np.mean([R[t][i] for t in range(1, T)], axis=0)
                                 for i in range(N)]
    if T >= 5:
        out["avg_last5"] = [np.mean([R[t][i] for t in range(T - 5, T)], axis=0)
                            for i in range(N)]
    out["expavg_tau10"] = [expavg([R[t][i] for t in range(T)], 10) for i in range(N)]
    out["expavg_tau20"] = [expavg([R[t][i] for t in range(T)], 20) for i in range(N)]
    return out


def block(P, y, flipP=None):
    Pm = pad_stack(P)
    Fm = pad_stack(flipP) if flipP is not None else None
    s = metrics.summarize(Pm, y, Fm)
    keys = ("acc", "flip", "ece", "brier", "nll") if Fm is not None else ("acc", "ece", "brier", "nll")
    return {k: float(s[k]) for k in keys}


def shuffled_copy(items, seed=1234):
    rng = random.Random(seed)
    out, perms = [], []
    for it in items:
        k = len(it["options"])
        perm = rng.sample(range(k), k)
        opts = [it["options"][p] for p in perm]
        out.append(dict(it, options=opts, label=perm.index(it["label"])))
        perms.append(perm)
    return out, perms


def map_back_vec(p, perm):
    out = np.zeros_like(p)
    for j, orig in enumerate(perm):
        out[orig] = p[j]
    return out


def back_to_orig(P, perm):
    out = np.empty_like(P)
    for j, orig in enumerate(perm):
        out[:, orig] = P[:, j]
    return out


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", required=True,
                    choices=["banking20", "mmlu_pro", "typed_choices", "jevbench"])
    ap.add_argument("--n", type=int, default=None, help="debug limit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-category", type=int, default=100)
    ap.add_argument("--jevbench-root", default=os.path.join(_HERE, "data", "jevbench"))
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--anyjev-beta", type=float, default=1.0,
                    help="label-prior strength for the AnyJev-L0 baseline")
    ap.add_argument("--max-rounds", type=int, default=20)
    ap.add_argument("--prior-min-group", type=int, default=8,
                    help="min states for a (group,K,shift) prior")
    ap.add_argument("--prior-min-k", type=int, default=2,
                    help="min states for a K-pooled prior")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--device", default=_default_device())
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-save-items", action="store_true")
    args = ap.parse_args()
    global _PRIOR_MIN_GROUP, _PRIOR_MIN_K
    _PRIOR_MIN_GROUP = args.prior_min_group
    _PRIOR_MIN_K = args.prior_min_k

    if args.task == "banking20":
        items = load_banking20(args.n or 300, args.seed)
    elif args.task == "mmlu_pro":
        items = load_mmlu_pro(args.per_category, args.seed)
    elif args.task == "typed_choices":
        items = load_typed_choices()
    else:
        items = load_jevbench(args.jevbench_root)
    if args.n and args.task != "banking20":
        rng = random.Random(args.seed)
        items = rng.sample(items, min(args.n, len(items)))
    if not items:
        raise SystemExit("no items")
    for it in items:                      # Typed Decisions states are dicts
        it["state"] = render_state(it["state"])

    backend = HFBackend(args.model, device=args.device, dtype=args.dtype,
                        batch_size=args.batch_size)
    reader = Reader(backend, backend.tokenizer)

    labels = np.asarray([it["label"] for it in items])
    k_hist = defaultdict(int)
    for it in items:
        k_hist[len(it["options"])] += 1
    print(f"task={args.task} n={len(items)} K={dict(sorted(k_hist.items()))}", flush=True)

    # pointwise pi -> initial canonical order
    t0 = time.perf_counter()
    f = reader.pointwise(items)
    pi = [softmax(x) for x in f]
    pi_seconds = time.perf_counter() - t0
    orders = [sort_by_dist(pi[i], it["options"]) for i, it in enumerate(items)]
    print(f"pointwise pi: {pi_seconds/60:.1f} min", flush=True)

    # baselines: original order and one per-item shuffle
    ident = [list(range(len(it["options"]))) for it in items]
    raw_o, l0_o = baseline(reader, items, ident, args.anyjev_beta)
    items_s, perms = shuffled_copy(items, 1234)
    raw_s, l0_s = baseline(reader, items_s, ident, args.anyjev_beta)
    raw_s = [map_back_vec(raw_s[i], perms[i]) for i in range(len(items))]
    l0_s = [map_back_vec(l0_s[i], perms[i]) for i in range(len(items))]
    print("baselines done", flush=True)

    # iterative
    R, time_hist, changed_hist, orders_hist = [], [], [], []
    orders = [list(o) for o in orders]
    for t in range(1, args.max_rounds + 1):
        r, new_orders, sec = run_round(reader, items, orders, args.beta)
        changed = sum(int(a != b) for a, b in zip(orders, new_orders))
        R.append(r); time_hist.append(sec); changed_hist.append(changed)
        orders_hist.append([list(o) for o in new_orders])
        m = block(r, labels)
        print(f"round {t}: changed={changed}/{len(items)} time={sec/60:.2f}min "
              f"acc={m['acc']:.4f} ece={m['ece']:.4f} brier={m['brier']:.4f} "
              f"nll={m['nll']:.4f}", flush=True)
        orders = new_orders
        if changed == 0:
            print(f"fixed point at round {t}", flush=True)
            break
        # stop on an exactly repeated order signature (cycle)
        sig = tuple(tuple(o) for o in orders)
        if sig in {tuple(tuple(o) for o in h) for h in orders_hist[:-1]}:
            print(f"cycle detected at round {t}", flush=True)
            break

    rules = {name: block(P, labels) for name, P in all_rules(R).items()}
    raw_m = block(raw_o, labels, raw_s)
    l0_m = block(l0_o, labels, l0_s)

    out = {"model": args.model, "task": args.task, "n": len(items),
           "k_hist": dict(sorted(k_hist.items())), "seed": args.seed,
           "per_category": args.per_category if args.task == "mmlu_pro" else None,
           "beta": args.beta, "max_rounds": args.max_rounds,
           "rounds_run": len(R), "dtype": args.dtype, "batch_size": args.batch_size,
           "device": args.device, "pi_seconds": pi_seconds,
           "time_hist_s": time_hist, "changed_hist": changed_hist,
           "raw": raw_m, "AnyJev-L0": l0_m, "rules": rules,
           "labels": labels.tolist()}
    print("\nrule                    acc     ece   brier     nll")
    for name, m in rules.items():
        print(f"{name:<20}{m['acc']:7.4f}{m['ece']:8.4f}{m['brier']:8.4f}{m['nll']:8.4f}")
    print(f"{'Listwise':<20}{raw_m['acc']:7.4f}{raw_m['ece']:8.4f}{raw_m['brier']:8.4f}{raw_m['nll']:8.4f}"
          f"  flip={raw_m['flip']:.4f}")
    print(f"{'AnyJev-L0':<20}{l0_m['acc']:7.4f}{l0_m['ece']:8.4f}{l0_m['brier']:8.4f}{l0_m['nll']:8.4f}"
          f"  flip={l0_m['flip']:.4f}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    items_path = (args.out[:-5] if args.out.endswith(".json") else args.out) + "_items.json"
    if not args.no_save_items:
        out["r_hist"] = [[x.tolist() for x in r] for r in R]
        out["options"] = [it["options"] for it in items]
        out["states"] = [it["state"] for it in items]
        out["qtext"] = [it["qtext"] for it in items]
        out["raw_probs"] = [x.tolist() for x in raw_o]
        out["raw_probs_shuf_back"] = [x.tolist() for x in raw_s]
        out["l0_probs"] = [x.tolist() for x in l0_o]
        out["l0_probs_shuf_back"] = [x.tolist() for x in l0_s]
        with open(items_path, "w") as fh:
            json.dump(out, fh)
        print("wrote", items_path)
    small = {k: v for k, v in out.items()
             if k not in ("r_hist", "options", "states", "qtext", "raw_probs",
                          "raw_probs_shuf_back", "l0_probs", "l0_probs_shuf_back", "labels")}
    with open(args.out, "w") as fh:
        json.dump(small, fh, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
