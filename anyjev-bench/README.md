# Code

Run everything from `anyjev-bench/`. The vendored library in `AnyJev-repro/`
provides the Hugging Face backend (`anyjev`) and benchmark loaders/priors
(`bench`).

## Entry points

| Script | Purpose |
|---|---|
| `run_temperature.py` | IJev, pointwise initialization, any readout temperature; stores per-round distributions. |
| `run_text_ijev.py` | IJev with lexicographic (text) initialization. |
| `run_prune_ijev.py` | IJev with iterative option pruning; `--init pointwise` or `--init text`. |
| `run_runoff_extra.py` | Runoff, Runoff+prior, and Runoff-initialized iteration. |
| `run_raw_temp.py` | Listwise (shift-0) and AnyJev-L0 at a given temperature. |
| `run_flip_temp.py` | Flip rate for the two baselines under one per-item shuffle (seed 1234). |
| `run_invariantjev.py` | Full-pool Banking20/Newsgroups runs (standard tasks). |
| `run_raw_anyjev_full.py` | Temperature-1 AnyJev baselines on full pools. |
| `run_k_convergence.py` | Fixed-point/cycle experiment by option count (frozen vs batch prior). |
| `run_4bit.py` | 4-bit NF4 wrapper for the Qwen3-14B scale check. |
| `iterative_fullset.py`, `probe_pointwise_pi.py` | Full-pool iterative and pointwise runners. |
| `invariantjev.py` | Core definitions: cyclic shifts, log-space average, invariance helpers. |

## Tests

`test_invariantjev.py` and `test_extra_bench.py` check invariance mechanics with
a deterministic fake backend (no GPU). They need only a tokenizer; set
`ANYJEV_TEST_MODEL` to a local tokenizer path for offline runs, otherwise
`Qwen/Qwen3-1.7B` is used.

## Notes

- `--tau` means readout temperature in `run_temperature.py`, but in
  `run_prune_ijev.py` `--tau` is the pruning threshold and `--temp` is the
  readout temperature. This follows the paper's notation (τ for temperature,
  ε for the pruning threshold).
- Batch sizes used in the paper: 64 for Qwen3-1.7B, 32 for Qwen3-4B, 8 for
  Qwen3-8B and Mistral-7B, 16 for Phi-3.5-mini, except JevBench where 8, 4, 2,
  2 and 4 were used. Any fitting size gives the same predictions.
- All priors are label-free and estimated from the listing batch; no training
  or calibration split is used.
