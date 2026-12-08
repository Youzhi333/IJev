# IJev: Order-Invariant Decisions via Iterated Cyclic Reordering

Code for **IJev**, a label-free decision procedure for System One (next-token
readout) choice models. IJev starts from a canonical invariant option order,
repeatedly reorders the options by a cyclic-averaged, label-prior-corrected
distribution, and returns the average of the round distributions. Every iterate
is exactly input-order-invariant. An optional pruning step removes
low-probability options during the iteration to reduce the number of listwise
reads.

This repository contains the experiment code, the public JevBench items used in
the paper, and aggregated results for all 25 model–benchmark cells.

## Highlights

- **Zero flip rate by construction.** Listwise and AnyJev-L0 change their top-1
  answer under an input shuffle on 8–60% and 6–40% of items respectively; IJev
  is 0.0 in every cell.
- **Accuracy with invariance.** At readout temperature τ = 3, IJev with text
  initialization and iterative pruning attains the highest average accuracy for
  every model and the best mean ECE/Brier, beating AnyJev-L0 on accuracy in
  18/25 cells and raw Listwise in 23/25.
- **Cheaper options.** Pruned IJev costs 3.3–5.1× less per decision than the
  unpruned 20-round run, and a single Runoff-style prior-corrected pass costs
  ~20× less than the full iteration.

## Repository layout

```
anyjev-bench/        experiment runners and shared IJev code
  data/jevbench/     public JevBench choice items (MIT)
AnyJev-repro/        vendored AnyJev library and benchmark loaders (Apache-2.0)
results/             metrics_summary.json and schema
scripts/             example command lines
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.11, PyTorch 2.6.0 (CUDA 12.4), transformers 4.57.6, and a
single NVIDIA RTX 4090 D (24 GB).

## Models and data

Download the instruction-tuned checkpoints from Hugging Face and place them
under `models/` at the repository root:

- `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`
- `mistralai/Mistral-7B-Instruct-v0.3`
- `microsoft/Phi-3.5-mini-instruct`

Datasets are loaded through the Hugging Face `datasets` library:

- Banking20: `mteb/banking77` (top-20 intents, all 799 test items)
- Newsgroups: `SetFit/20_newsgroups` (300-item sample)
- MMLU-Pro: `TIGER-Lab/MMLU-Pro` (100 items per category, 1,400 total)
- Typed Decisions: `LocalLLaMA/typed-decisions` (all 600 choice items)
- JevBench: public items included in `anyjev-bench/data/jevbench`

No training or calibration data are used; all priors are estimated label-free.

## Quick start

Run commands from `anyjev-bench/`. Example for Banking20 with Qwen3-1.7B:

```bash
cd anyjev-bench

# Listwise and AnyJev-L0 at temperature 3
python run_raw_temp.py --model ../models/Qwen3-1.7B --task banking20 --n 799 \
    --temp 3.0 --batch-size 64 --out ../out/raw_banking20.json

# Flip rate of the two baselines
python run_flip_temp.py --model ../models/Qwen3-1.7B --task banking20 --n 799 \
    --temp 3.0 --batch-size 64 --out ../out/flip_banking20.json

# IJev, pointwise initialization (all horizons are stored)
python run_temperature.py --model ../models/Qwen3-1.7B --task banking20 --n 799 \
    --tau 3.0 --max-rounds 20 --batch-size 64 --out ../out/ijev_banking20.json

# IJev, text initialization
python run_text_ijev.py --model ../models/Qwen3-1.7B --task banking20 --n 799 \
    --temp 3.0 --max-rounds 20 --batch-size 64 --out ../out/ijev_text_banking20.json

# Iterative pruning (k=5, floor p=4, epsilon=1e-2)
python run_prune_ijev.py --model ../models/Qwen3-1.7B --task banking20 --n 799 \
    --init text --k 5 --p 4 --tau 1e-2 --temp 3.0 --max-rounds 20 \
    --batch-size 64 --out ../out/prune_text_banking20.json

# Runoff and Runoff+prior (single pass)
python run_runoff_extra.py --model ../models/Qwen3-1.7B --task banking20 --n 799 \
    --temp 3.0 --alpha 0.99 --k-min 3 --both --batch-size 64 \
    --out ../out/runoff_banking20.json
```

For Newsgroups use `--n 300`; for MMLU-Pro use `--per-category 100`. Typed
Decisions and JevBench take no extra flags. Note that `--tau` is the readout
temperature in `run_temperature.py`, but the pruning threshold in
`run_prune_ijev.py` (where `--temp` sets the readout temperature); this follows
the paper's notation (τ for temperature, ε for pruning).

See `scripts/reproduce_examples.sh` for a ready-to-edit sequence, and
`anyjev-bench/README.md` for the full list of entry points.

## Tests

Two mechanics tests use a deterministic fake backend and need no GPU or model
weights (only a tokenizer; set `ANYJEV_TEST_MODEL` to a local path for offline
use):

```bash
cd anyjev-bench
python test_invariantjev.py
python test_extra_bench.py
```

## Results

`results/metrics_summary.json` contains per-cell accuracy, ECE, Brier, NLL,
flip, pruning recall/set size, Runoff variants, horizons T = 1, 2, 5, 10, 15,
20 for both initializations, and measured runtimes. The schema is documented in
`results/README.md`.

Reference values at τ = 3, averaged over the 25 cells:

| method | Acc | ECE | Brier | NLL |
|---|---|---|---|---|
| Listwise (raw) | 57.8 | 0.269 | 0.668 | 1.902 |
| AnyJev-L0 | 60.4 | 0.176 | 0.568 | 1.389 |
| Runoff + prior | 57.6 | 0.165 | 0.601 | 1.600 |
| IJev + prune (text init) | **61.7** | **0.110** | **0.530** | **1.339** |

## Hardware and runtime

All experiments ran on one RTX 4090 D. A 20-round iteration costs about 3.1 s
per decision on Banking20 with Qwen3-1.7B and 12 s with Qwen3-8B; pruning
reduces this by 3.3–5.1×. The full 25-cell campaign takes roughly 60 GPU hours.

## Acknowledgements

We thank the AnyJev authors for releasing the AnyJev library and benchmark
code under Apache-2.0; this work builds on that implementation and uses
AnyJev-L0 as its one-pass baseline. We also thank the JevBench authors for the
public evaluation items.

## Third-party code and data

- `AnyJev-repro/` — AnyJev library and benchmark loaders, Apache-2.0; see
  `AnyJev-repro/LICENSE` and `AnyJev-repro/CREDITS.md`.
- `anyjev-bench/data/jevbench/` — public JevBench items, MIT; see its LICENSE.

## License

MIT for the IJev code; see `LICENSE`. Third-party components retain their own
licenses.

## Citation

If you use this code, please cite:

```bibtex
@article{zhang2026ijev,
  title={{IJev}: {O}rder-Invariant Decisions via Iterated Cyclic Reordering},
  author={Youzhi Zhang},
  year={2026},
  journal={arXiv preprint arXiv: 2611.01015}
}
```
