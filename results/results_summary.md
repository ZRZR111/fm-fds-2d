# Experiment Results Summary

[中文版](results_summary_zh.md)

## Setup

- 2D Conditional Flow Matching with a 3-hidden-layer MLP, trained from scratch.
- Fixed seed: 42.
- Main dataset: 8-Gaussian; 3,000 training steps, batch size 512.
- Main sampler: 50 Euler solver steps; FDS uses 4 candidates per step and
  `sigma_max=0.15`.
- 2,048 generated samples per method.
- The matched-forward Euler baseline uses 250 solver steps because FDS with
  4 candidates makes 250 velocity-field evaluations per sample.
- The matched-forward comparison is not a strict compute match: FDS also
  computes exact divergence using two vector-Jacobian products per solver
  step. Wall-clock time is reported separately.

## 8-Gaussian Results

| Method | MMD (lower is better) | Support coverage (higher is better) | Modes covered | Velocity evaluations/sample | Time (s) |
|---|---:|---:|---:|---:|---:|
| Euler, 50 steps | 0.000412 | 0.888184 | 8 | 50 | 0.0892 |
| FDS, M=1 | 0.000388 | 0.445801 | 8 | 100 | 0.3986 |
| FDS, M=4 | 0.005268 | 0.301270 | 8 | 250 | 0.8547 |
| FDS, M=8 | 0.017900 | 0.236328 | 8 | 450 | 1.4017 |
| Euler, 250 steps | 0.000376 | 0.885742 | 8 | 250 | 0.4213 |

Increasing the number of FDS candidates did not improve these metrics. All
methods visited all eight nearest-center modes, but support coverage and MMD
show that mode count alone does not capture sample quality.

## Two-Moons Validation

This second run used 3,000 training steps, batch size 512, 50 solver steps for
the equal-step comparison, and 2,048 generated samples.

| Method | MMD (lower is better) | Support coverage (higher is better) | Velocity evaluations/sample | Time (s) |
|---|---:|---:|---:|---:|
| Euler, 50 steps | 0.001723 | 0.886230 | 50 | 0.1035 |
| FDS, M=4 | 0.260718 | 0.014160 | 250 | 1.0249 |
| Euler, 250 steps | 0.001755 | 0.880859 | 250 | 0.5262 |

## Interpretation and Limitations

For these small learned vector fields and the fixed perturbation scale,
divergence-based state refinement substantially degraded coverage on both
datasets, while taking more Euler steps maintained comparable quality.
Therefore, this experiment does not demonstrate an improvement from FDS; it is
a negative result for this setup. Exact autograd divergence was checked
against finite differences on a test batch; the maximum absolute difference
was approximately `1.2e-5`.

These are single-seed results on synthetic 2D distributions. The velocity
evaluation count excludes the extra divergence backward passes, so time and
VJP counts must be considered when comparing compute.

## Follow-up: Sigma and Time-Truncation Ablation

The following 2-by-2 experiment keeps the trained model, seed, candidate count
(`M=4`), number of solver steps, and linear perturbation schedule fixed. It
changes only `sigma_max` and the interval during which FDS refinement is
enabled. FDS is applied only at steps with `t < T_trunc`.

| Method | MMD (lower is better) | Support coverage (higher is better) | Velocity evaluations/sample | Divergence VJPs/batch | Time (s) |
|---|---:|---:|---:|---:|---:|
| Euler, 50 steps | 0.000412 | 0.888184 | 50 | 0 | 0.0810 |
| FDS, σ=0.01, T=0.5 | 0.000557 | 0.762695 | 150 | 50 | 0.4401 |
| FDS, σ=0.01, T=1.0 | 0.000511 | 0.705566 | 250 | 100 | 0.7975 |
| FDS, σ=0.15, T=0.5 | 0.009443 | 0.359375 | 150 | 50 | 0.4460 |
| FDS, σ=0.15, T=1.0 | 0.005268 | 0.301270 | 250 | 100 | 0.8294 |
| Euler, matched forwards for T=0.5 | 0.000381 | 0.887695 | 150 | 0 | 0.2417 |
| Euler, matched forwards for T=1.0 | 0.000376 | 0.885742 | 250 | 0 | 0.4052 |

Reducing `sigma_max` from 0.15 to 0.01 substantially improved both metrics.
For each fixed sigma, truncating refinement to `t < 0.5` improved support
coverage, although MMD did not improve in both cases. The best FDS setting in
this small sweep (`sigma_max=0.01`, `T_trunc=0.5`) still did not match Euler:
its support coverage was 0.763 versus 0.888 for 50-step Euler. Thus the results
support sensitivity to perturbation scale and refinement timing, not a claim
that FDS has been made superior.

The implementation uses a linear schedule
`sigma_t = sigma_max * (1 - t)` throughout this sweep. The cited FDS work
reports a cosine schedule and early-stage truncation in its image-model
experiments, and uses a checkerboard for its 2D illustration; those settings
are not directly comparable to this 8-Gaussian experiment. In this code, each
8-Gaussian component has standard deviation 0.15, its centers lie on a circle
of radius 2, and adjacent centers are about 1.53 apart. Consequently,
`sigma_max=0.15` is on the scale of a component's standard deviation, while
the paper's sigma value should not be transferred without accounting for the
different data and coordinate scales.
