"""Mechanics checks for the per-item-option runner (no model weights).

The fake backend returns log-probs that depend only on the prompt string, so any
dependence on the option order is a bug in the decision rule.
"""
import hashlib
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("ANYJEV_REPRO", os.path.join(os.path.dirname(_HERE), "AnyJev-repro")))
sys.path.insert(0, _HERE)

from transformers import AutoTokenizer  # noqa: E402

import run_extra_bench as R  # noqa: E402


class FakeBackend:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def next_token_logprobs(self, prompts, token_ids):
        out = []
        for prompt, ids in zip(prompts, token_ids):
            h = hashlib.sha256(prompt.encode("utf-8")).digest()
            rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
            out.append(rng.normal(size=len(ids)).astype(np.float64))
        return out


def main():
    tok = AutoTokenizer.from_pretrained(
        os.environ.get("ANYJEV_TEST_MODEL",
                       "Qwen/Qwen3-1.7B"))
    backend = FakeBackend(tok)
    reader = R.Reader(backend, tok)

    items = [
        dict(state="state one", qtext="Which option is correct?",
             options=["alpha", "beta", "gamma"], label=1, group="g1", id="0"),
        dict(state="state two", qtext="Which option is correct?",
             options=["delta", "epsilon", "zeta", "eta"], label=3, group="g2", id="1"),
        dict(state="state three", qtext="Which option is correct?",
             options=["one", "two", "three", "four"], label=0, group="g2", id="2"),
    ]
    labels = np.array([it["label"] for it in items])

    f = reader.pointwise(items)
    assert [len(x) for x in f] == [3, 4, 4]
    pi = [R.softmax(x) for x in f]
    orders = [R.sort_by_dist(pi[i], it["options"]) for i, it in enumerate(items)]
    r, new_orders, _ = R.run_round(reader, items, orders, beta=1.0)
    assert len(r) == len(items) and all(abs(x.sum() - 1) < 1e-12 for x in r)
    assert all(sorted(o) == list(range(len(it["options"]))) for o, it in zip(new_orders, items))

    # order invariance: permute each item's options (and its label), run again,
    # map back, and require the same distribution.
    items_s, perms = R.shuffled_copy(items, seed=7)
    f2 = reader.pointwise(items_s)
    pi2 = [R.softmax(x) for x in f2]
    orders2 = [R.sort_by_dist(pi2[i], it["options"]) for i, it in enumerate(items_s)]
    r2, _, _ = R.run_round(reader, items_s, orders2, beta=1.0)
    for i, perm in enumerate(perms):
        back = np.empty_like(r2[i])
        for j, orig in enumerate(perm):
            back[orig] = r2[i][j]
        assert np.allclose(r[i], back, atol=1e-12), f"item {i} not order-invariant"

    # baselines and rules run end to end
    ident = [list(range(len(it["options"]))) for it in items]
    raw_o, l0_o = R.baseline(reader, items, ident, 0.75)
    raw_s, l0_s = R.baseline(reader, items_s, ident, 0.75)
    assert len(raw_o) == len(items) and len(l0_o) == len(items)
    l0_s = [R.map_back_vec(l0_s[i], perms[i]) for i in range(len(items))]
    m = R.block(raw_o, labels, l0_s)
    assert 0.0 <= m["flip"] <= 1.0
    rules = R.all_rules([r] * 6)
    assert "expavg_tau20" in rules and "avg_last5" in rules
    assert all(len(x) == len(it["options"]) for x, it in zip(rules["avg_all"], items))
    print("all per-item-option mechanics checks passed")


if __name__ == "__main__":
    main()
