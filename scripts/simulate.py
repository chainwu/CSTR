#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

from cstr_sim import CSTRInputs, CSTRState, simulate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulate the nonlinear CSTR model.")
    parser.add_argument("--minutes", type=float, default=10.0)
    parser.add_argument("--dt", type=float, default=0.01, help="Step size in minutes.")
    parser.add_argument("--ca0", type=float, default=0.87725295)
    parser.add_argument("--t0", type=float, default=324.47544343)
    parser.add_argument("--caf", type=float, default=1.0)
    parser.add_argument("--tf", type=float, default=350.0)
    parser.add_argument("--tc", type=float, default=300.0)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--plot", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    times, states = simulate(
        initial_state=CSTRState(args.ca0, args.t0),
        inputs=CSTRInputs(args.caf, args.tf, args.tc),
        minutes=args.minutes,
        dt=args.dt,
    )

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["time_min", "C_A_mol_L", "T_K"])
            writer.writerows(zip(times, states[:, 0], states[:, 1]))

    if args.plot:
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 6))
        axes[0].plot(times, states[:, 0], color="#2563eb")
        axes[0].set_ylabel("C_A (mol/L)")
        axes[0].grid(True, alpha=0.3)
        axes[1].plot(times, states[:, 1], color="#dc2626")
        axes[1].set_ylabel("T (K)")
        axes[1].set_xlabel("Time (min)")
        axes[1].grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=160)

    print(f"final C_A={states[-1, 0]:.6f} mol/L, T={states[-1, 1]:.6f} K")


if __name__ == "__main__":
    main()
