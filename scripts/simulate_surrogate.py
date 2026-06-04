#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from cstr_sim import CSTRInputs, CSTRState
from cstr_sim.torch_model import (
    FEATURE_CENTER,
    FEATURE_SCALE,
    build_surrogate,
    normalize_features,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate CSTR dynamics with a trained neural-network RHS surrogate."
    )
    parser.add_argument("--model", type=Path, default=Path("outputs/cstr_surrogate.pt"))
    parser.add_argument("--minutes", type=float, default=10.0)
    parser.add_argument("--dt", type=float, default=0.01, help="Integration step in minutes.")
    parser.add_argument("--ca0", type=float, default=CSTRState.concentration)
    parser.add_argument("--t0", type=float, default=CSTRState.temperature)
    parser.add_argument("--caf", type=float, default=CSTRInputs.feed_concentration)
    parser.add_argument("--tf", type=float, default=CSTRInputs.feed_temperature)
    parser.add_argument("--tc", type=float, default=CSTRInputs.coolant_temperature)
    parser.add_argument("--step-time", type=float, default=2.0)
    parser.add_argument(
        "--step-target",
        choices=("coolant", "feed", "reactor"),
        default="coolant",
        help="Temperature to change at --step-time.",
    )
    step_group = parser.add_mutually_exclusive_group()
    step_group.add_argument("--step-delta", type=float, default=-10.0, help="Temperature change in K.")
    step_group.add_argument("--step-value", type=float, help="Absolute temperature after the step.")
    parser.add_argument("--csv", type=Path, default=Path("outputs/cstr_surrogate_step.csv"))
    parser.add_argument("--plot", type=Path, default=Path("outputs/cstr_surrogate_step.png"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_model(path: Path, device: torch.device) -> tuple[torch.nn.Module, torch.Tensor, torch.Tensor]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing surrogate checkpoint: {path}. Train one with "
            "`python scripts/train_surrogate.py --epochs 2000 --samples 20000`."
        )

    checkpoint = torch.load(path, map_location=device)
    model = build_surrogate().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    target_mean = checkpoint.get("target_mean", torch.zeros(2)).to(device=device, dtype=torch.float32)
    target_scale = checkpoint.get("target_scale", torch.ones(2)).to(device=device, dtype=torch.float32)

    saved_center = checkpoint.get("feature_center")
    saved_scale = checkpoint.get("feature_scale")
    expected_center = torch.tensor(FEATURE_CENTER, dtype=torch.float32)
    expected_scale = torch.tensor(FEATURE_SCALE, dtype=torch.float32)
    if saved_center is not None and not torch.allclose(saved_center.cpu(), expected_center):
        raise ValueError("Checkpoint feature_center does not match the current simulator.")
    if saved_scale is not None and not torch.allclose(saved_scale.cpu(), expected_scale):
        raise ValueError("Checkpoint feature_scale does not match the current simulator.")

    return model, target_mean, target_scale


def apply_temperature_step(
    target: str,
    step_value: float | None,
    step_delta: float,
    state: torch.Tensor,
    inputs: dict[str, float],
) -> None:
    if target == "reactor":
        old_value = state[1].item()
        state[1] = step_value if step_value is not None else old_value + step_delta
        return

    key = "coolant_temperature" if target == "coolant" else "feed_temperature"
    old_value = inputs[key]
    inputs[key] = step_value if step_value is not None else old_value + step_delta


def nn_rhs(
    model: torch.nn.Module,
    target_mean: torch.Tensor,
    target_scale: torch.Tensor,
    state: torch.Tensor,
    inputs: dict[str, float],
) -> torch.Tensor:
    features = torch.tensor(
        [[
            state[0].item(),
            state[1].item(),
            inputs["feed_concentration"],
            inputs["feed_temperature"],
            inputs["coolant_temperature"],
        ]],
        dtype=torch.float32,
        device=state.device,
    )
    with torch.no_grad():
        return (model(normalize_features(features))[0] * target_scale + target_mean).to(dtype=torch.float32)


def rk4_nn_step(
    model: torch.nn.Module,
    target_mean: torch.Tensor,
    target_scale: torch.Tensor,
    state: torch.Tensor,
    inputs: dict[str, float],
    dt: float,
) -> torch.Tensor:
    k1 = nn_rhs(model, target_mean, target_scale, state, inputs)
    k2 = nn_rhs(model, target_mean, target_scale, state + 0.5 * dt * k1, inputs)
    k3 = nn_rhs(model, target_mean, target_scale, state + 0.5 * dt * k2, inputs)
    k4 = nn_rhs(model, target_mean, target_scale, state + dt * k3, inputs)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def main() -> None:
    args = parse_args()
    if args.minutes <= 0:
        raise ValueError("minutes must be positive")
    if args.dt <= 0:
        raise ValueError("dt must be positive")

    device = torch.device(args.device)
    model, target_mean, target_scale = load_model(args.model, device)
    state = torch.tensor([args.ca0, args.t0], dtype=torch.float32, device=device)
    inputs = {
        "feed_concentration": args.caf,
        "feed_temperature": args.tf,
        "coolant_temperature": args.tc,
    }

    rows: list[tuple[float, float, float, float, float, float]] = []
    stepped = False
    steps = int(torch.ceil(torch.tensor(args.minutes / args.dt)).item())

    for index in range(steps + 1):
        time_min = index * args.dt
        if not stepped and time_min >= args.step_time:
            apply_temperature_step(args.step_target, args.step_value, args.step_delta, state, inputs)
            stepped = True

        rows.append((
            time_min,
            state[0].item(),
            state[1].item(),
            inputs["feed_concentration"],
            inputs["feed_temperature"],
            inputs["coolant_temperature"],
        ))

        if index < steps:
            state = rk4_nn_step(model, target_mean, target_scale, state, inputs, args.dt)

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_min", "C_A_mol_L", "T_K", "C_Af_mol_L", "T_f_K", "T_c_K"])
        writer.writerows(rows)

    args.plot.parent.mkdir(parents=True, exist_ok=True)
    times = [row[0] for row in rows]
    concentrations = [row[1] for row in rows]
    temperatures = [row[2] for row in rows]
    if args.step_target == "feed":
        stepped_temperatures = [row[4] for row in rows]
        stepped_label = "T_f (K)"
    elif args.step_target == "reactor":
        stepped_temperatures = temperatures
        stepped_label = "T step (K)"
    else:
        stepped_temperatures = [row[5] for row in rows]
        stepped_label = "T_c (K)"

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 7))
    axes[0].plot(times, concentrations, color="#2563eb")
    axes[0].set_ylabel("C_A (mol/L)")
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(times, temperatures, color="#dc2626")
    axes[1].set_ylabel("T (K)")
    axes[1].grid(True, alpha=0.3)
    axes[2].plot(times, stepped_temperatures, color="#16a34a")
    axes[2].set_ylabel(stepped_label)
    axes[2].set_xlabel("Time (min)")
    axes[2].grid(True, alpha=0.3)
    for axis in axes:
        axis.axvline(args.step_time, color="#111827", linestyle="--", linewidth=1.0, alpha=0.75)
    fig.tight_layout()
    fig.savefig(args.plot, dpi=160)

    print(
        f"final C_A={rows[-1][1]:.6f} mol/L, T={rows[-1][2]:.6f} K; "
        f"wrote {args.csv} and {args.plot}"
    )


if __name__ == "__main__":
    main()
