#!/usr/bin/env python
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from cstr_sim import CSTRInputs, CSTRState, simulate


def main() -> None:
    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    initial_state = CSTRState()
    minutes = 10.0
    dt = 0.01
    coolant_temperatures = [290.0, 295.0, 300.0, 305.0]

    results = []
    for coolant_temperature in coolant_temperatures:
        times, states = simulate(
            initial_state=initial_state,
            inputs=CSTRInputs(coolant_temperature=coolant_temperature),
            minutes=minutes,
            dt=dt,
        )
        results.append((coolant_temperature, times, states))

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for coolant_temperature, times, states in results:
        ax.plot(times, states[:, 0], linewidth=2, label=f"T_c = {coolant_temperature:.0f} K")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("C_A (mol/L)")
    ax.set_title("Concentration Response to Cooling-Water Temperature Steps")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "fig_2_7_concentration_response.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for coolant_temperature, times, states in results:
        ax.plot(times, states[:, 1], linewidth=2, label=f"T_c = {coolant_temperature:.0f} K")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("T (K)")
    ax.set_title("Reactor Temperature Response to Cooling-Water Temperature Steps")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "fig_2_8_temperature_response.png", dpi=180)
    plt.close(fig)

    for coolant_temperature, _, states in results:
        print(
            f"T_c={coolant_temperature:.0f} K: "
            f"final C_A={states[-1, 0]:.6f} mol/L, final T={states[-1, 1]:.6f} K"
        )


if __name__ == "__main__":
    main()
