"""Iterated full-set InvariantJev.

One round is exactly the full-set InvariantJev decision (batch prior beta):
start from an option order, read the K cyclic rotations of that order, apply
the label prior to each listing, log-average the corrected distributions, and
softmax.  The resulting distribution is used to re-sort the option list, and
the round is repeated.  Stops on a fixed point, a detected cycle, or the round
limit.  Saves every round and evaluates last-round vs averaged-round rules.

Round 1 with the plain-pi initial order reproduces
`plain_fullset_matched_n300_4B_batch_beta1_fp16.json`.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Dict, List, Tuple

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
from anyjev.question import Question  # noqa: E402
from anyjev.readout import build_prompt, map_label_tokens, render_chat  # noqa: E402
from bench import metrics  # noqa: E402
from bench.tasks import get_task  # noqa: E402
from invariantjev import EPS, LETTERS, softmax  # noqa: E402


def read_keyed(backend, items: List[Tuple[str, List[int], tuple]]) -> Dict[tuple, np.ndarray]:
    """Read (prompt, ids, key) items after sorting by prompt, so the batch
    composition is a function of the prompt set only."""
    if not items:
        return {}
    items = sorted(items, key=lambda x: x[0])
    lps = backend.next_token_logprobs([p for p, _, _ in items],
                                      [ids for _, ids, _ in items])
    return {key: np.asarray(lp, dtype=np.float64)
            for (_, _, key), lp in zip(items, lps)}


def sort_by_dist(r_row: np.ndarray, options) -> List[int]:
    """Canonical order: descending probability, option text as tie-break."""
    return sorted(range(len(options)), key=lambda k: (-float(r_row[k]), options[k]))


def run_round(backend, tok, states, question_text, options, orders,
              *, beta: float, round_no: int, verbose: bool = True):
    """One full-set InvariantJev round. Returns (r, new_orders, elapsed)."""
    t0 = time.perf_counter()
    n, k = len(states), len(options)
    ids = map_label_tokens(tok, list(LETTERS[:k]))
    items: List[Tuple[str, List[int], tuple]] = []
    for i, state in enumerate(states):
        base = orders[i]
        for s in range(k):
            listing = base[s:] + base[:s]
            q = Question.choice(question_text, [options[j] for j in listing],
                                name="iter_fullset")
            prompt = render_chat(tok, build_prompt(state, q, tuple(range(k))))
            items.append((prompt, ids, (i, s)))

    logp = read_keyed(backend, items)
    raw_p = {key: softmax(lp) for key, lp in logp.items()}

    # Batch label prior per rotation slot (full set: one m=20 group).
    prior: Dict[int, np.ndarray] = {}
    if beta != 0:
        for s in range(k):
            ps = np.stack([raw_p[(i, s)] for i in range(n)])
            b = ps.mean(axis=0)
            b = np.clip(b, EPS, None)
            prior[s] = b / b.sum()

    r = np.empty((n, k), dtype=np.float64)
    for i in range(n):
        base = orders[i]
        log_r = np.zeros(k, dtype=np.float64)
        for s in range(k):
            listing = base[s:] + base[:s]
            p = np.array(raw_p[(i, s)], dtype=np.float64)
            if beta != 0:
                p = np.clip(p / prior[s] ** beta, EPS, None)
                p = p / p.sum()
            lp = np.log(np.clip(p, EPS, None))
            for j, opt_idx in enumerate(listing):
                log_r[opt_idx] += lp[j]
        log_r /= k
        r[i] = softmax(log_r)

    new_orders = [sort_by_dist(r[i], options) for i in range(n)]
    elapsed = time.perf_counter() - t0
    if verbose:
        changed = sum(int(a != b) for a, b in zip(orders, new_orders))
        print(f"round {round_no}: changed={changed}/{n} "
              f"time={elapsed/60:.1f}min", flush=True)
    return r, new_orders, elapsed


def sig(orders) -> tuple:
    return tuple(tuple(o) for o in orders)


def extend_cycle(r_hist: List[np.ndarray], first_seen: Dict[tuple, int],
                 orders_hist: List[List[List[int]]], round_now: int,
                 max_rounds: int):
    """If the order after round `round_now` was seen before after round j,
    simulate the r sequence out to max_rounds. Returns (extra_r, cycle info)."""
    s_now = sig(orders_hist[-1])
    if s_now not in first_seen:
        return [], None
    j = first_seen[s_now]              # orders_hist index (0-based)
    # orders after round t (1-based) = orders_hist[t]; r for round t = r_hist[t-1]
    # O_t = O_j  => r_{t+1} = r_{j+1}
    p = round_now - j
    extra = []
    for u in range(round_now + 1, max_rounds + 1):
        src = j + 1 + ((u - (j + 1)) % p)   # 1-based round index
        extra.append(r_hist[src - 1])
    return extra, {"first_seen_round": j, "detected_round": round_now,
                   "period": p}


def summarize_rules(r_hist, extra_r, labels, *, max_rounds):
    """Evaluate candidate decision rules over the observed/simulated rounds."""
    def ev(name, P):
        s = metrics.summarize(P, labels, P)
        return name, P, {k: float(s[k]) for k in ("acc", "flip", "ece", "brier", "nll")}

    all_r = r_hist + extra_r
    t = len(r_hist)
    rules = []
    rules.append(ev("last_observed", r_hist[-1]))
    rules.append(ev("avg_all_observed", np.mean(np.stack(r_hist), axis=0)))
    if t > 1:
        rules.append(ev("avg_skip_first", np.mean(np.stack(r_hist[1:]), axis=0)))
    rules.append(ev("logavg_all_observed",
                    softmax(np.mean(np.stack([np.log(np.clip(x, EPS, None))
                                              for x in r_hist]), axis=0))))
    if t >= 5:
        rules.append(ev("avg_last5_observed",
                       np.mean(np.stack(r_hist[-5:]), axis=0)))
    # majority vote of argmax over observed rounds
    preds = np.stack([x.argmax(1) for x in r_hist])          # [T, N]
    maj = np.zeros_like(r_hist[0])
    for i in range(maj.shape[0]):
        counts = np.bincount(preds[:, i], minlength=maj.shape[1])
        maj[i, counts.argmax()] = 1.0
    rules.append(ev("majority_vote_observed", maj))

    if extra_r:
        all_r = r_hist + extra_r
        rules.append(ev(f"last_at_round{max_rounds}", all_r[-1]))
        rules.append(ev(f"avg_all_rounds1_{max_rounds}",
                        np.mean(np.stack(all_r), axis=0)))
        rules.append(ev(f"avg_rounds2_{max_rounds}",
                        np.mean(np.stack(all_r[1:]), axis=0)))
        rules.append(ev(f"logavg_all_rounds1_{max_rounds}",
                        softmax(np.mean(np.stack([np.log(np.clip(x, EPS, None))
                                                  for x in all_r]), axis=0))))
    return rules


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="../models/Qwen3-4B")
    ap.add_argument("--task", default="banking20")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pi", required=True, help="plain pointwise pi JSON")
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--max-rounds", type=int, default=20)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--device", default=_default_device())
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-save-items", action="store_true")
    args = ap.parse_args()

    backend = HFBackend(args.model, device=args.device, dtype=args.dtype,
                        batch_size=args.batch_size)
    tok = backend.tokenizer
    task = get_task(args.task)
    idx = list(range(len(task.items)))
    random.Random(args.seed).shuffle(idx)
    idx = idx[args.offset:args.offset + args.n]
    states = [task.items[i][0] for i in idx]
    labels = [task.items[i][1] for i in idx]
    options = list(task.question.options)
    k = len(options)

    pi_doc = json.load(open(args.pi))
    pi = np.array(pi_doc["pi"])
    if len(pi) != len(states):
        raise SystemExit(f"pi rows {len(pi)} != states {len(states)}")
    if "labels" in pi_doc and list(pi_doc["labels"]) != labels:
        raise SystemExit("pi labels do not match the requested item range")
    orders = [sort_by_dist(pi[i], options) for i in range(len(states))]
    initial_orders = [list(o) for o in orders]
    orders_hist: List[List[List[int]]] = []
    r_hist: List[np.ndarray] = []
    changed_hist: List[int] = []
    time_hist: List[float] = []
    first_seen = {sig(orders): 0}          # order *before* round 1 = index 0
    round_start = 0

    state_path = args.out + ".state.json"
    if args.resume and os.path.exists(state_path):
        st = json.load(open(state_path))
        orders = st["orders"]
        orders_hist = st["orders_hist"]
        r_hist = [np.array(x) for x in st["r_hist"]]
        changed_hist = st["changed_hist"]
        time_hist = st["time_hist"]
        round_start = st["rounds_done"]
        initial_orders = st.get("initial_orders", initial_orders)
        first_seen = {sig(initial_orders): 0}
        first_seen.update({tuple(tuple(x) for x in o): i
                           for i, o in enumerate(orders_hist)})
        first_seen[sig(orders)] = round_start
        print(f"resumed after {round_start} rounds", flush=True)

    cycle = None
    for t in range(round_start + 1, args.max_rounds + 1):
        r, new_orders, elapsed = run_round(
            backend, tok, states, task.question.text, options, orders,
            beta=args.beta, round_no=t, verbose=True)
        m = metrics.summarize(r, labels, r)
        print(f"  round {t} output: acc={m['acc']:.4f} ece={m['ece']:.4f} "
              f"brier={m['brier']:.4f} nll={m['nll']:.4f}", flush=True)
        changed = sum(int(a != b) for a, b in zip(orders, new_orders))
        r_hist.append(r)
        orders_hist.append(new_orders)
        changed_hist.append(changed)
        time_hist.append(elapsed)
        orders = new_orders
        s = sig(orders)
        if s in first_seen:
            cycle = {"first_seen_round": first_seen[s], "detected_round": t,
                     "period": t - first_seen[s]}
            print(f"cycle detected at round {t}: {cycle}", flush=True)
        else:
            first_seen[s] = t

        st = {"rounds_done": t, "orders": orders,
              "initial_orders": initial_orders, "orders_hist": orders_hist,
              "r_hist": [x.tolist() for x in r_hist],
              "changed_hist": changed_hist, "time_hist": time_hist,
              "cycle": cycle}
        with open(state_path, "w") as fh:
            json.dump(st, fh)

        if changed == 0:
            print(f"fixed point at round {t}", flush=True)
            break
        if cycle is not None:
            break

    extra_r, cyc = (extend_cycle(r_hist, first_seen, orders_hist,
                                 len(r_hist), args.max_rounds)
                    if cycle is not None else ([], None))
    rules = summarize_rules(r_hist, extra_r, labels, max_rounds=args.max_rounds)

    print("\nrule                         acc     ece   brier     nll")
    for name, _, m in rules:
        print(f"{name:<28}{m['acc']:7.4f}{m['ece']:8.4f}{m['brier']:8.4f}{m['nll']:8.4f}")
    best = max(rules, key=lambda x: (x[2]["acc"], -x[2]["nll"]))
    print(f"\nbest by acc then nll: {best[0]}", flush=True)

    out = {"model": args.model, "task": args.task, "n": args.n,
           "offset": args.offset, "seed": args.seed, "pi_file": args.pi, "beta": args.beta,
           "dtype": args.dtype, "batch_size": args.batch_size,
           "max_rounds": args.max_rounds,
           "rounds_run": len(r_hist), "changed_hist": changed_hist,
           "time_hist_s": time_hist, "cycle": cycle,
           "rules": {name: m for name, _, m in rules},
           "best_rule": best[0], "labels": labels, "options": options}
    if not args.no_save_items:
        out["r_hist"] = [x.tolist() for x in r_hist]
        out["extra_r"] = [x.tolist() for x in extra_r]
        out["orders_hist"] = orders_hist
        items_path = (args.out[:-5] if args.out.endswith(".json") else args.out) + "_items.json"
        with open(items_path, "w") as fh:
            json.dump(out, fh)
        print("wrote", items_path)
    out_small = {key: val for key, val in out.items()
                 if key not in ("r_hist", "extra_r", "orders_hist")}
    with open(args.out, "w") as fh:
        json.dump(out_small, fh, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
