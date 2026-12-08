"""InvariantJev: Runoff's consider/choose with AnyJev's L0 label-prior correction.

The pointwise stage scores each option alone (a yes/no question).  The candidate
stage reads the cyclic shifts of the pointwise ranking, applies AnyJev's
label-prior correction to each listing, and marginalizes over the shifts.  The
prior is estimated label-free from probe states with the same question/listing.
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REPRO = os.environ.get(
    "ANYJEV_REPRO",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "AnyJev-repro"),
)
if REPRO not in sys.path:
    sys.path.insert(0, REPRO)

from anyjev.question import Question  # noqa: E402
from anyjev.readout import (  # noqa: E402
    answer_labels,
    build_prompt,
    map_label_tokens,
    render_chat,
)

EPS = 1e-12
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


class InvariantJev:
    """Pointwise consideration set + cyclic candidates + AnyJev label prior."""

    def __init__(
        self,
        backend,
        *,
        alpha: float = 0.99,
        k_min: int = 3,
        beta: Optional[float] = None,
        prior: str = "content_free",
        probes: Sequence[str] = ("",),
        min_prior_n: int = 8,
        pointwise_cyclic: bool = False,
        pointwise_cycle_mode: str = "pointwise",
        pointwise_shared: bool = True,
        verbose: bool = False,
    ):
        if prior not in ("none", "content_free", "batch"):
            raise ValueError("prior must be 'none', 'content_free' or 'batch'")
        if min_prior_n < 1:
            raise ValueError("min_prior_n must be at least 1")
        if pointwise_cycle_mode not in ("pointwise", "text", "input"):
            raise ValueError("pointwise_cycle_mode must be 'pointwise', 'text' or 'input'")
        self.backend = backend
        self.tok = backend.tokenizer
        self.alpha = alpha
        self.k_min = k_min
        # AnyJev's defaults: batch prior 0.75, content-free prior 1.0.
        self.beta = (0.75 if prior == "batch" else 1.0) if beta is None else float(beta)
        self.prior = prior
        self.probes = tuple(probes)
        self.min_prior_n = int(min_prior_n)
        self.pointwise_cyclic = bool(pointwise_cyclic)
        self.pointwise_cycle_mode = pointwise_cycle_mode
        self.pointwise_shared = bool(pointwise_shared)
        self.verbose = bool(verbose)
        self.yes_ids = map_label_tokens(self.tok, ["Yes", "No"])
        self._label_ids: Dict[int, List[int]] = {}

    def _ids(self, m: int) -> List[int]:
        if m not in self._label_ids:
            self._label_ids[m] = map_label_tokens(self.tok, list(LETTERS[:m]))
        return self._label_ids[m]

    def _read(self, pairs: List[Tuple[str, List[int]]]) -> List[np.ndarray]:
        if not pairs:
            return []
        lps = self.backend.next_token_logprobs(
            [p for p, _ in pairs], [ids for _, ids in pairs]
        )
        return [np.asarray(lp, dtype=np.float64) for lp in lps]

    def _read_keyed(self, items: List[Tuple[str, List[int], tuple]]) -> Dict[tuple, np.ndarray]:
        """Read (prompt, ids, key) items after sorting by prompt text.

        The sort makes the batch composition a function of the prompt set, not of
        the option order, so a shuffled run sends identical batches to the model.
        """
        if not items:
            return {}
        items = sorted(items, key=lambda item: item[0])
        lps = self._read([(p, ids) for p, ids, _ in items])
        return {key: lp for (_, _, key), lp in zip(items, lps)}

    def _plain_f(
        self, states: Sequence[str], question_text: str, options: Sequence[str]
    ) -> np.ndarray:
        """List-free pointwise log-odds, [N, K]."""
        items: List[Tuple[str, List[int], tuple]] = []
        for i, state in enumerate(states):
            for j, opt in enumerate(options):
                pq = Question.noul(
                    f"{question_text} Candidate answer: {opt}. "
                    "Is this candidate the correct answer?",
                    name="pointwise",
                )
                prompt = render_chat(self.tok, build_prompt(state, pq, (0, 1)))
                items.append((prompt, self.yes_ids, (i, j)))
        got = self._read_keyed(items)
        n, k = len(states), len(options)
        f = np.empty((n, k), dtype=np.float64)
        for i in range(n):
            for j in range(k):
                lp = got[(i, j)]
                # log-odds of yes against no; renormalizing over the two labels
                # subtracts the same constant from both and cancels here.
                f[i, j] = lp[0] - lp[1]
        return f

    def _cyclic_pointwise_f(
        self, states: Sequence[str], question_text: str, options: Sequence[str]
    ) -> np.ndarray:
        """List-aware pointwise log-odds, cyclically averaged over K list orders.

        For each option o and each cyclic shift of the base order, the prompt shows
        the full option list in that order and asks whether o is the correct answer;
        the next-token yes/no log-odds are read. The K log-odds per option are
        averaged, and the averaged log-odds are softmaxed over options.
        """
        k = len(options)
        n = len(states)
        f0 = (self._plain_f(states, question_text, options)
              if self.pointwise_cycle_mode == "pointwise" else None)
        bases = [self._pointwise_base(i, options, f0) for i in range(n)]

        if self.pointwise_shared and hasattr(self.backend, "score_shared"):
            # One prefix forward per (state, cyclic order); K short candidate
            # suffixes share its KV cache. Process states in chunks so the
            # prefix/suffix plans for 300 states never sit in memory at once.
            acc = np.zeros((n, k), dtype=np.float64)
            chunk_states = 20
            for start in range(0, n, chunk_states):
                groups: List[Tuple[str, List[str]]] = []
                keys: List[Tuple[int, int]] = []
                for i in range(start, min(start + chunk_states, n)):
                    state = states[i]
                    base = bases[i]
                    for s in range(k):
                        order = base[s:] + base[:s]
                        listing = "\n".join(f"{LETTERS[j]}. {options[order[j]]}"
                                            for j in range(k))
                        user_prefix = (f"{question_text}\nOptions:\n{listing}\n"
                                       "Candidate answer:")
                        suffix0 = f" {options[0]}. Is this candidate the correct answer?"
                        pq0 = Question.noul(user_prefix + suffix0,
                                            name="pointwise_cyclic")
                        full0 = render_chat(self.tok, build_prompt(state, pq0, (0, 1)))
                        idx = full0.index(suffix0)
                        prefix = full0[:idx]
                        tail = full0[idx + len(suffix0):]
                        suffixes = [
                            f" {options[o]}. Is this candidate the correct answer?" + tail
                            for o in range(k)
                        ]
                        groups.append((prefix, suffixes))
                        keys.append((i, s))
                results = self.backend.score_shared(groups,
                                                    [self.yes_ids] * len(groups))
                for (i, s), lps in zip(keys, results):
                    for o, lp in enumerate(lps):
                        acc[i, o] += lp[0] - lp[1]
                if self.verbose:
                    print(f"cyclic pointwise {min(start + chunk_states, n)}/{n}",
                          flush=True)
                del groups, keys, results
                if self.backend.model.device.type == "mps":
                    import torch
                    torch.mps.empty_cache()
            return acc / k

        out = np.empty((n, k), dtype=np.float64)
        for i, state in enumerate(states):
            base = bases[i]
            items: List[Tuple[str, List[int], tuple]] = []
            for s in range(k):
                order = base[s:] + base[:s]
                listing = "\n".join(f"{LETTERS[j]}. {options[order[j]]}"
                                    for j in range(k))
                for o in range(k):
                    qtext = (f"{question_text}\nOptions:\n{listing}\n"
                             f"Candidate answer: {options[o]}. "
                             "Is this candidate the correct answer?")
                    pq = Question.noul(qtext, name="pointwise_cyclic")
                    items.append((render_chat(self.tok, build_prompt(state, pq, (0, 1))),
                                  self.yes_ids, (s, o)))
            got = self._read_keyed(items)
            f_i = np.empty((k, k), dtype=np.float64)
            for s in range(k):
                for o in range(k):
                    lp = got[(s, o)]
                    f_i[s, o] = lp[0] - lp[1]
            out[i] = f_i.mean(axis=0)
        return out

    def _pointwise_base(self, i: int, options: Sequence[str], f0) -> List[int]:
        k = len(options)
        if self.pointwise_cycle_mode == "pointwise":
            return sorted(range(k), key=lambda j: (-f0[i, j], options[j]))
        if self.pointwise_cycle_mode == "text":
            return sorted(range(k), key=lambda j: options[j])
        return list(range(k))

    def pointwise_pi(
        self, states: Sequence[str], question_text: str, options: Sequence[str]
    ) -> np.ndarray:
        """[N, K] pointwise distribution over the options."""
        if self.pointwise_cyclic:
            return softmax(self._cyclic_pointwise_f(states, question_text, options))
        return softmax(self._plain_f(states, question_text, options))

    def _consider(
        self, pi_row: np.ndarray, options: Sequence[str]
    ) -> Tuple[List[int], List[List[int]]]:
        """Canonical consideration set and the cyclic perms of its listing."""
        order = sorted(range(len(options)), key=lambda k: (-pi_row[k], options[k]))
        chosen: List[int] = []
        mass = 0.0
        for k in order:
            chosen.append(k)
            mass += float(pi_row[k])
            if mass >= self.alpha and len(chosen) >= self.k_min:
                break
        chosen = sorted(chosen, key=lambda k: (-pi_row[k], options[k]))
        m = len(chosen)
        perms = [[(s + j) % m for j in range(m)] for s in range(m)]
        return chosen, perms

    def decide_batch(
        self,
        states: Sequence[str],
        question_text: str,
        options: Sequence[str],
        *,
        return_meta: bool = False,
    ):
        pi = self.pointwise_pi(states, question_text, options)
        plans = [self._consider(pi[i], options) for i in range(len(states))]

        real_items: List[Tuple[str, List[int], tuple]] = []
        probe_items: List[Tuple[str, List[int], tuple]] = []
        for i, (chosen, perms) in enumerate(plans):
            m = len(chosen)
            cq = Question.choice(
                question_text, [options[k] for k in chosen], name="candidate"
            )
            ids = self._ids(m)
            for s, perm in enumerate(perms):
                real_items.append(
                    (render_chat(self.tok, build_prompt(states[i], cq, perm)), ids, (i, s))
                )
                if self.prior == "content_free" and self.beta != 0:
                    for qi, p in enumerate(self.probes):
                        probe_items.append(
                            (render_chat(self.tok, build_prompt(p, cq, perm)), ids,
                             (i, s, qi))
                        )

        real_p = {key: softmax(lp)
                  for key, lp in self._read_keyed(real_items).items()}
        probe_acc: Dict[Tuple[int, int], List[np.ndarray]] = {}
        for key, lp in self._read_keyed(probe_items).items():
            probe_acc.setdefault((key[0], key[1]), []).append(softmax(lp))
        probe_p = {key: np.mean(vals, axis=0) for key, vals in probe_acc.items()}

        # AnyJev's batch prior: the mean position distribution of the real states
        # in the batch, per listing, grouped by candidate-set size m. It needs no
        # extra reads. Groups smaller than min_prior_n get no correction.
        batch_prior: Dict[Tuple[int, int], Optional[np.ndarray]] = {}
        if self.prior == "batch" and self.beta != 0:
            groups: Dict[int, List[int]] = {}
            for i, (chosen, _) in enumerate(plans):
                groups.setdefault(len(chosen), []).append(i)
            for m, idxs in groups.items():
                for s in range(m):
                    b = None
                    if len(idxs) >= self.min_prior_n:
                        ps = np.stack([real_p[(i, s)] for i in idxs])
                        b = ps.mean(axis=0)
                        b = np.clip(b, EPS, None)
                        b = b / b.sum()
                    for i in idxs:
                        batch_prior[(i, s)] = b

        out = np.empty_like(pi)
        meta = []
        for i, (chosen, perms) in enumerate(plans):
            m = len(chosen)
            log_r = np.zeros(m, dtype=np.float64)
            used_prior = False
            for s, perm in enumerate(perms):
                p = np.array(real_p[(i, s)], dtype=np.float64)
                if self.prior == "content_free" and self.beta != 0:
                    # Match AnyJev's content_free_prior + apply_contextual:
                    # normalize the probe mean, divide, then clip before renormalizing.
                    b = np.clip(probe_p[(i, s)], EPS, None)
                    b = b / b.sum()
                    p = np.clip(p / b ** self.beta, EPS, None)
                    p = p / p.sum()
                    used_prior = True
                elif self.prior == "batch" and self.beta != 0:
                    b = batch_prior.get((i, s))
                    if b is not None:
                        p = np.clip(p / b ** self.beta, EPS, None)
                        p = p / p.sum()
                        used_prior = True
                log_p = np.log(np.clip(p, EPS, None))
                for j, cand_idx in enumerate(perm):
                    log_r[cand_idx] += log_p[j]
            log_r /= m
            r = softmax(log_r)
            row = pi[i].copy()
            row[chosen] = float(pi[i, chosen].sum()) * r
            out[i] = row
            meta.append({"C": chosen, "m": m, "r": r.tolist(), "perms": perms,
                         "pi": pi[i].tolist(),
                         "prior": self.prior, "prior_used": used_prior})
        return (out, meta) if return_meta else out


def read_listwise(backend, states, question_text, options):
    """Plain listwise readout in the given option order (Runoff/AnyJev baseline)."""
    tok = backend.tokenizer
    q = Question.choice(question_text, options, name="listwise")
    ids = map_label_tokens(tok, answer_labels(q))
    pairs = [(render_chat(tok, build_prompt(s, q, tuple(range(len(options))))), ids)
             for s in states]
    lps = backend.next_token_logprobs([p for p, _ in pairs], [i for _, i in pairs])
    return np.stack([softmax(lp) for lp in lps])
