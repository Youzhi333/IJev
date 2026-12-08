# Results

## `metrics_summary.json`

Top-level keys:

- `cells`: one entry per `task/model`, with
  - `listwise`, `anyjev_l0`: accuracy, ECE, Brier, NLL and flip at τ=3;
  - `runoff.beta0`, `runoff.beta1`: Runoff without and with the label prior,
    plus `pass_seconds`, `n` and mean consideration-set size `m_mean`;
  - `prune_pointwise`, `prune_text`: pruning metrics, gold retention, mean
    surviving set over the last five rounds, and round time;
  - `pointwise`, `text`: IJev metrics at T = 1, 2, 5, 10, 15, 20;
  - `runtime`: seconds per decision at those horizons, pruning times, and the
    pointwise-pass time where available. `pointwise_includes_pi` says whether
    the pointwise pass is included (text initialization never has one).
- `temperature_sweep_qwen3_1.7B`: means over the five benchmarks of AnyJev-L0
  and IJev (uniform T=20) for τ = 0.5, 0.75, 1, 1.5, 2, 3, 4.

Metrics follow the paper's definitions: Acc/Flip in percent; ECE with 15
equal-mass bins; Brier summed over options; NLL of the gold option.
