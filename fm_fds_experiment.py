"""A small, reproducible Flow Matching and FDS-inspired sampling study."""

from __future__ import annotations

import argparse
import csv
import math
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn


class VelocityMLP(nn.Module):
    def __init__(self, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat((x, t), dim=-1))


def sample_target(name: str, count: int, generator: torch.Generator) -> torch.Tensor:
    if name == "8gaussians":
        angles = torch.arange(8, dtype=torch.float32) * (2 * math.pi / 8)
        centers = 2.0 * torch.stack((angles.cos(), angles.sin()), dim=1)
        labels = torch.randint(0, 8, (count,), generator=generator)
        noise = 0.15 * torch.randn(count, 2, generator=generator)
        return centers[labels] + noise

    if name == "two_moons":
        labels = torch.randint(0, 2, (count,), generator=generator)
        angles = math.pi * torch.rand(count, generator=generator)
        upper = torch.stack((angles.cos(), angles.sin()), dim=1)
        lower = torch.stack((1 - angles.cos(), 0.5 - angles.sin()), dim=1)
        points = torch.where(labels[:, None] == 0, upper, lower)
        return points + 0.08 * torch.randn(count, 2, generator=generator)

    raise ValueError(f"Unknown dataset: {name}")


def train_model(
    name: str,
    steps: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> tuple[VelocityMLP, torch.Tensor]:
    data_generator = torch.Generator().manual_seed(seed + 1)
    training_data = sample_target(name, 100_000, data_generator)
    model = VelocityMLP().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    noise_generator = torch.Generator(device=device).manual_seed(seed + 2)

    model.train()
    for _ in range(steps):
        indices = torch.randint(
            training_data.shape[0], (batch_size,), generator=data_generator
        )
        x1 = training_data[indices].to(device)
        x0 = torch.randn(batch_size, 2, generator=noise_generator, device=device)
        t = torch.rand(batch_size, 1, generator=noise_generator, device=device)
        xt = (1 - t) * x0 + t * x1
        target_velocity = x1 - x0

        prediction = model(xt, t)
        loss = torch.mean((prediction - target_velocity) ** 2)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    model.eval()
    return model, training_data


def divergence(
    model: VelocityMLP, x: torch.Tensor, t: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return exact per-point divergence and velocity for a 2D vector field."""
    x_with_grad = x.detach().requires_grad_(True)
    velocity = model(x_with_grad, t)
    grad_x = torch.autograd.grad(
        velocity[:, 0].sum(), x_with_grad, retain_graph=True
    )[0][:, 0]
    grad_y = torch.autograd.grad(velocity[:, 1].sum(), x_with_grad)[0][:, 1]
    return grad_x + grad_y, velocity.detach()


@torch.no_grad()
def euler_sample(
    model: VelocityMLP,
    count: int,
    steps: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    generator = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(count, 2, generator=generator, device=device)
    dt = 1.0 / steps
    for index in range(steps):
        t = torch.full((count, 1), index * dt, device=device)
        x = x + dt * model(x, t)
    return x, steps


def fds_sample(
    model: VelocityMLP,
    count: int,
    steps: int,
    candidates: int,
    sigma_max: float,
    t_trunc: float,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, int, int]:
    generator = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(count, 2, generator=generator, device=device)
    dt = 1.0 / steps
    nfe = 0
    divergence_vjp_calls = 0

    for index in range(steps):
        t_value = index * dt
        if t_value >= t_trunc:
            t = torch.full((count, 1), t_value, device=device)
            with torch.no_grad():
                x = x + dt * model(x, t)
            nfe += 1
            continue

        t = torch.full((count * (candidates + 1), 1), t_value, device=device)
        sigma = sigma_max * (1.0 - t_value)
        perturbations = sigma * torch.randn(
            count, candidates, 2, generator=generator, device=device
        )
        proposals = torch.cat((x[:, None, :], x[:, None, :] + perturbations), dim=1)
        proposals = proposals.reshape(-1, 2)

        with torch.enable_grad():
            scores, velocities = divergence(model, proposals, t)
        nfe += candidates + 1
        divergence_vjp_calls += 2
        scores = scores.reshape(count, candidates + 1)
        velocities = velocities.reshape(count, candidates + 1, 2)
        selected = scores.argmin(dim=1)
        rows = torch.arange(count, device=device)
        selected_x = proposals.reshape(count, candidates + 1, 2)[rows, selected]
        selected_velocity = velocities[rows, selected]
        x = selected_x + dt * selected_velocity

    return x.detach(), nfe, divergence_vjp_calls


def mmd_rbf(x: torch.Tensor, y: torch.Tensor) -> float:
    with torch.no_grad():
        bandwidth = torch.median(torch.pdist(y))
        bandwidth = bandwidth.clamp_min(1e-4)
        gamma = 1.0 / (2 * bandwidth.square())
        xx = torch.exp(-gamma * torch.cdist(x, x).square()).mean()
        yy = torch.exp(-gamma * torch.cdist(y, y).square()).mean()
        xy = torch.exp(-gamma * torch.cdist(x, y).square()).mean()
        return float((xx + yy - 2 * xy).clamp_min(0).cpu())


def support_coverage(samples: torch.Tensor, reference: torch.Tensor) -> float:
    with torch.no_grad():
        reference_distances = torch.cdist(reference, reference)
        reference_distances.fill_diagonal_(float("inf"))
        radius = torch.quantile(reference_distances.min(dim=1).values, 0.95)
        generated_distances = torch.cdist(reference, samples)
        return float((generated_distances.min(dim=1).values <= radius).float().mean())


def mode_coverage(samples: torch.Tensor) -> int:
    angles = torch.arange(8, dtype=samples.dtype, device=samples.device) * (
        2 * math.pi / 8
    )
    centers = 2.0 * torch.stack((angles.cos(), angles.sin()), dim=1)
    assigned = torch.cdist(samples, centers).argmin(dim=1)
    return int(torch.unique(assigned).numel())


def save_plot(
    name: str,
    reference: torch.Tensor,
    samples_by_method: dict[str, torch.Tensor],
    path: Path,
) -> None:
    figure, axes = plt.subplots(1, len(samples_by_method) + 1, figsize=(4 * (len(samples_by_method) + 1), 4))
    plots = [("Target", reference)] + list(samples_by_method.items())
    for axis, (title, points) in zip(axes, plots):
        axis.scatter(points[:, 0], points[:, 1], s=3, alpha=0.55)
        axis.set_title(title)
        axis.set_aspect("equal", adjustable="datalim")
        axis.grid(alpha=0.2)
    figure.suptitle(name)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def run_experiment(args: argparse.Namespace) -> None:
    device = torch.device("cpu")
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    def save_results() -> None:
        if not rows:
            return
        fieldnames = sorted({key for row in rows for key in row})
        with (output_dir / "results.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    for dataset_index, name in enumerate(args.datasets):
        seed = args.seed + dataset_index * 100
        model, _ = train_model(
            name, args.train_steps, args.batch_size, seed, device
        )
        reference_generator = torch.Generator().manual_seed(seed + 3)
        reference = sample_target(name, args.samples, reference_generator).to(device)

        methods: list[tuple[str, int, int, float, float]] = [
            ("Euler", args.steps, 0, 0.0, 0.0)
        ]
        if args.sigma_sweep or args.truncation_sweep:
            sigma_values = args.sigma_sweep or [args.sigma_max]
            truncation_values = args.truncation_sweep or [args.truncation]
            matched_steps_seen: set[int] = set()
            for sigma_max in sigma_values:
                for t_trunc in truncation_values:
                    method = f"FDS (M={args.candidates}, sigma={sigma_max:g}, T={t_trunc:g})"
                    methods.append(
                        (method, args.steps, args.candidates, sigma_max, t_trunc)
                    )
                    active_steps = sum(
                        index / args.steps < t_trunc for index in range(args.steps)
                    )
                    matched_steps = args.steps + active_steps * args.candidates
                    if matched_steps not in matched_steps_seen:
                        matched_name = (
                            f"Euler (matched forwards, T={t_trunc:g})"
                        )
                        methods.append(
                            (matched_name, matched_steps, 0, 0.0, t_trunc)
                        )
                        matched_steps_seen.add(matched_steps)
        else:
            methods.extend(
                [
                    (
                        f"FDS (M={args.candidates})",
                        args.steps,
                        args.candidates,
                        args.sigma_max,
                        args.truncation,
                    ),
                    (
                        "Euler (matched velocity forwards)",
                        args.steps * (args.candidates + 1),
                        0,
                        0.0,
                        args.truncation,
                    ),
                ]
            )
        if args.candidate_sweep:
            existing_methods = {method[0] for method in methods}
            for candidate_count in args.candidate_sweep:
                method = f"FDS (M={candidate_count})"
                if method not in existing_methods:
                    methods.append(
                        (
                            method,
                            args.steps,
                            candidate_count,
                            args.sigma_max,
                            args.truncation,
                        )
                    )

        generated: dict[str, torch.Tensor] = {}
        for method, sampling_steps, candidate_count, sigma_max, t_trunc in methods:
            start = time.perf_counter()
            if candidate_count:
                samples, nfe, divergence_vjp_calls = fds_sample(
                    model,
                    args.samples,
                    sampling_steps,
                    candidate_count,
                    sigma_max,
                    t_trunc,
                    seed + 4,
                    device,
                )
            else:
                samples, nfe = euler_sample(
                    model, args.samples, sampling_steps, seed + 4, device
                )
                divergence_vjp_calls = 0
            elapsed = time.perf_counter() - start
            generated[method] = samples.cpu()
            row: dict[str, object] = {
                "dataset": name,
                "method": method,
                "solver_steps": sampling_steps,
                "candidates_per_step": candidate_count,
                "sigma_max": sigma_max,
                "t_trunc": t_trunc,
                "velocity_evaluations_per_sample": nfe,
                "divergence_vjp_calls_per_batch": divergence_vjp_calls,
                "wall_clock_seconds": round(elapsed, 4),
                "seed": seed,
                "training_steps": args.train_steps,
                "mmd_rbf": round(mmd_rbf(samples, reference), 6),
                "support_coverage": round(support_coverage(samples, reference), 6),
            }
            if name == "8gaussians":
                row["modes_covered"] = mode_coverage(samples)
            rows.append(row)
            save_results()
            print(
                f"{name}: {method} complete "
                f"(velocity evaluations/sample={nfe}, time={elapsed:.2f}s)"
            )

        save_plot(name, reference.cpu(), generated, output_dir / f"{name}.png")
        print(f"Finished {name}")

    print(f"Results saved to {output_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("8gaussians", "two_moons"),
        default=("8gaussians",),
    )
    parser.add_argument("--train-steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--candidates", type=int, default=4)
    parser.add_argument("--candidate-sweep", nargs="+", type=int, default=None)
    parser.add_argument("--sigma-max", type=float, default=0.15)
    parser.add_argument("--truncation", type=float, default=1.0)
    parser.add_argument("--sigma-sweep", nargs="+", type=float, default=None)
    parser.add_argument("--truncation-sweep", nargs="+", type=float, default=None)
    parser.add_argument("--samples", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="results")
    args = parser.parse_args()
    if args.train_steps <= 0 or args.batch_size <= 0 or args.steps <= 0:
        parser.error("train-steps, batch-size, and steps must be positive")
    if args.candidates <= 0 or args.sigma_max < 0 or args.samples < 2:
        parser.error("candidates must be positive, sigma-max non-negative, and samples >= 2")
    if args.candidate_sweep and any(value <= 0 for value in args.candidate_sweep):
        parser.error("candidate-sweep values must be positive")
    if args.truncation < 0 or args.truncation > 1:
        parser.error("truncation must be between 0 and 1")
    if args.sigma_sweep and any(value < 0 for value in args.sigma_sweep):
        parser.error("sigma-sweep values must be non-negative")
    if args.truncation_sweep and any(
        value < 0 or value > 1 for value in args.truncation_sweep
    ):
        parser.error("truncation-sweep values must be between 0 and 1")
    return args


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    run_experiment(args)


if __name__ == "__main__":
    main()
