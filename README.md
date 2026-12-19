# Flow Matching with FDS-Inspired Sampling

[中文版](README_zh.md)

This project compares Euler sampling with an FDS-inspired, divergence-based
state refinement on two synthetic 2D distributions. It trains a small
Conditional Flow Matching MLP from scratch and does not require pretrained
weights, a GPU, or external datasets.

## Requirements

- Python 3.10+
- PyTorch
- NumPy
- Matplotlib

## Run

```powershell
python .\fm_fds_experiment.py
```

The default run trains on 8-Gaussian data, then compares:

- Euler with 50 steps
- FDS-inspired refinement with 50 solver steps and 4 random candidates per step
- Euler with 250 steps, matching the FDS method's velocity-field forward
  evaluations per sample

Outputs are written to `results\`: `results.csv` contains the metrics, and one
PNG figure is saved for each dataset. The CSV is updated after each method, so
completed measurements remain available if a later run is interrupted. The 2D
vector-field divergence is calculated exactly with automatic differentiation.
FDS requires additional gradient computation, so velocity-field evaluation
counts and wall-clock time are reported separately; the matched-forward-count
Euler baseline is not a claim of strictly matched compute.

Run the candidate-count ablation with:

```powershell
python .\fm_fds_experiment.py --candidate-sweep 1 4 8
```

Run a sigma-by-truncation sweep while keeping the linear perturbation schedule:

```powershell
python .\fm_fds_experiment.py --sigma-sweep 0.01 0.15 --truncation-sweep 0.5 1.0 --output fds_ablation_results
```

`--truncation-sweep` applies FDS only while `t < T`; later steps use the Euler
update without candidate refinement. The sweep writes a matched-velocity-forward
Euler baseline for each distinct truncation budget. This experiment holds the
linear sigma schedule fixed and is not a full reproduction of the paper's
cosine-schedule configuration.

Run the optional second dataset with:

```powershell
python .\fm_fds_experiment.py --datasets two_moons
```

For a quick smoke test:

```powershell
python .\fm_fds_experiment.py --datasets 8gaussians --train-steps 50 --steps 5 --candidates 2 --samples 128 --output smoke_results
```

## Metrics

- `mmd_rbf`: RBF-kernel maximum mean discrepancy; lower is better.
- `support_coverage`: fraction of reference points covered by generated samples
  within the reference set's 95th-percentile nearest-neighbor radius; higher is
  better.
- `modes_covered`: number of the eight target Gaussian modes represented in
  generated samples; reported for 8-Gaussian data.
- `velocity_evaluations_per_sample`: velocity-field forward evaluations per
  generated sample.
- `divergence_vjp_calls_per_batch`: exact-divergence backward calls per
  sampling batch; this is extra computation not represented by the forward
  evaluation count.
- `wall_clock_seconds`: elapsed sampling time for the configured batch.

The experiment is a small-scale validation of FDS's inference-time idea, not a
reproduction of the paper's image-generation experiments. Results can vary
with training steps, random seed, solver steps, candidate count, and
perturbation scale.
