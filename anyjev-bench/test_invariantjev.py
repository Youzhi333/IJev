"""Mechanics checks for InvariantJev using a deterministic fake backend.

No model is loaded: the backend returns log-probs that depend only on the prompt
string and the requested token ids, so any dependence on option order is a bug in
the decision rule, not in the model.
"""
import hashlib
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("ANYJEV_REPRO", os.path.join(os.path.dirname(_HERE), "AnyJev-repro")))
sys.path.insert(0, _HERE)

from transformers import AutoTokenizer  # noqa: E402

from invariantjev import InvariantJev, softmax  # noqa: E402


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
        os.environ.get(
            "ANYJEV_TEST_MODEL",
            "Qwen/Qwen3-1.7B",
        )
    )
    backend = FakeBackend(tok)
    states = ["state one", "state two", "state three", "state four"]
    options = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
    q = "Which option is correct?"

    # 1. order invariance under a permutation of the option list
    perm = [4, 1, 5, 0, 3, 2]
    shuffled = [options[i] for i in perm]
    inv = InvariantJev(backend, alpha=0.99, k_min=3, beta=1.0,
                       prior="content_free", probes=("N/A", "", "[MASK]"))
    p0, meta0 = inv.decide_batch(states, q, options, return_meta=True)
    p1, meta1 = inv.decide_batch(states, q, shuffled, return_meta=True)
    p1_back = np.empty_like(p1)
    for j, orig in enumerate(perm):
        p1_back[:, orig] = p1[:, j]
    assert np.allclose(p0, p1_back, atol=1e-12), "not order-invariant"
    assert np.allclose(p0.sum(1), 1.0), "rows do not sum to 1"
    assert np.isfinite(p0).all(), "non-finite probabilities"

    # 2. pointwise pi permutes with the options
    pi0 = inv.pointwise_pi(states, q, options)
    pi1 = inv.pointwise_pi(states, q, shuffled)
    pi1_back = np.empty_like(pi1)
    for j, orig in enumerate(perm):
        pi1_back[:, orig] = pi1[:, j]
    assert np.allclose(pi0, pi1_back), "pointwise scores depend on order"

    # 3. consideration set is the top set under the pointwise ranking
    for i in range(len(states)):
        chosen, perms = inv._consider(pi0[i], options)
        assert len(chosen) >= 3 and len(chosen) <= len(options)
        assert len(perms) == len(chosen)
        assert sum(len(p) for p in perms) == len(chosen) ** 2
        assert all(sorted(p) == list(range(len(chosen))) for p in perms)

    # 4. full set: m = K, and still invariant
    full = InvariantJev(backend, alpha=0.0, k_min=len(options), beta=1.0,
                        prior="content_free", probes=("N/A", "", "[MASK]"))
    pf, meta = full.decide_batch(states, q, options, return_meta=True)
    assert all(m["m"] == len(options) for m in meta), "full set is not K"
    assert np.allclose(pf.sum(1), 1.0) and np.isfinite(pf).all()
    pf1 = full.decide_batch(states, q, shuffled)
    pf1_back = np.empty_like(pf1)
    for j, orig in enumerate(perm):
        pf1_back[:, orig] = pf1[:, j]
    assert np.allclose(pf, pf1_back), "full set is not invariant"

    # 5. beta=0 is the uncorrected Runoff candidate average
    runoff = InvariantJev(backend, alpha=0.99, k_min=3, beta=0.0, prior="none")
    pr = runoff.decide_batch(states, q, options)
    assert np.allclose(pr.sum(1), 1.0) and np.isfinite(pr).all()
    assert not np.allclose(pr, p0), "prior correction has no effect on fake data"

    # 6. outside the consideration set, the final mass is pi
    for i, m in enumerate(meta0):
        C = m["C"]
        outside = [k for k in range(len(options)) if k not in C]
        if outside:
            assert np.allclose(p0[i, outside], pi0[i, outside])

    # 7. numeric parity with AnyJev's own prior correction
    from anyjev.calibrate.contextual import apply_contextual

    rng = np.random.default_rng(0)
    p_raw = softmax(rng.normal(size=(3, 5)))
    prior = softmax(rng.normal(size=(3, 5)))
    for beta in (1.0, 0.75):
        ours = np.clip(p_raw / np.clip(prior, 1e-12, None) ** beta, 1e-12, None)
        ours = ours / ours.sum(axis=-1, keepdims=True)
        ref = apply_contextual(p_raw, prior ** beta)
        assert np.allclose(ours, ref, atol=1e-12), f"prior parity failed at beta={beta}"

    # 8. batch prior: invariance, normalization, and min_prior_n fallback
    many = [f"state {i}" for i in range(10)]
    batch = InvariantJev(backend, alpha=0.0, k_min=len(options), beta=0.75,
                         prior="batch", min_prior_n=8)
    pb, mb = batch.decide_batch(many, q, options, return_meta=True)
    assert np.allclose(pb.sum(1), 1.0) and np.isfinite(pb).all()
    assert all(m["prior_used"] for m in mb), "batch prior was not used"
    pb_sh = batch.decide_batch(many, q, shuffled)
    pb_sh_back = np.empty_like(pb_sh)
    for j, orig in enumerate(perm):
        pb_sh_back[:, orig] = pb_sh[:, j]
    assert np.allclose(pb, pb_sh_back), "batch-prior variant is not invariant"

    fallback = InvariantJev(backend, alpha=0.0, k_min=len(options), beta=0.75,
                            prior="batch", min_prior_n=100)
    pf2, mf2 = fallback.decide_batch(many, q, options, return_meta=True)
    assert not any(m["prior_used"] for m in mf2), "fallback did not trigger"
    uncorrected = InvariantJev(backend, alpha=0.0, k_min=len(options),
                               prior="none")
    pn = uncorrected.decide_batch(many, q, options)
    assert np.allclose(pf2, pn), "batch prior with too few states is not uncorrected"

    # 9. cyclic pointwise variant (text base order) is also input-order-invariant
    cyc = InvariantJev(backend, alpha=0.99, k_min=3, beta=1.0,
                       prior="content_free", probes=("N/A", "", "[MASK]"),
                       pointwise_cyclic=True, pointwise_cycle_mode="text")
    pc0 = cyc.decide_batch(states, q, options)
    pc1 = cyc.decide_batch(states, q, shuffled)
    pc1_back = np.empty_like(pc1)
    for j, orig in enumerate(perm):
        pc1_back[:, orig] = pc1[:, j]
    assert np.allclose(pc0, pc1_back), "cyclic pointwise variant is not invariant"
    assert np.allclose(pc0.sum(1), 1.0) and np.isfinite(pc0).all()

    print("all InvariantJev mechanics checks passed")
    m0 = [m["m"] for m in meta0]
    print("consideration sizes:", m0, "full-set size:", len(options))


if __name__ == "__main__":
    main()
