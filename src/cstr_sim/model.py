from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CSTRParameters:
    """Nonlinear CSTR parameters. Time is in minutes."""

    flow_rate: float = 100.0  # L / min
    volume: float = 100.0  # L
    heat_of_reaction: float = -50_000.0  # J / mol
    pre_exponential: float = 7.2e10  # 1 / min
    activation_temperature: float = 8750.0  # K, equal to E / R
    density: float = 1000.0  # g / L
    heat_capacity: float = 0.239  # J / (g K)
    ua: float = 5.0e4  # J / (min K)

    @property
    def rho_cp(self) -> float:
        return self.density * self.heat_capacity


@dataclass(frozen=True)
class CSTRInputs:
    feed_concentration: float = 1.0  # mol / L
    feed_temperature: float = 350.0  # K
    coolant_temperature: float = 300.0  # K


@dataclass(frozen=True)
class CSTRState:
    concentration: float = 0.87725295  # mol / L
    temperature: float = 324.47544343  # K


def arrhenius_rate(state: np.ndarray, params: CSTRParameters) -> np.ndarray:
    ca = state[..., 0]
    temperature = state[..., 1]
    k = params.pre_exponential * np.exp(-params.activation_temperature / temperature)
    return k * ca


def rhs(
    state: np.ndarray,
    inputs: CSTRInputs = CSTRInputs(),
    params: CSTRParameters = CSTRParameters(),
) -> np.ndarray:
    """Return [dC_A/dt, dT/dt] for state [C_A, T]. Time is in minutes."""

    state = np.asarray(state, dtype=float)
    ca = state[..., 0]
    temperature = state[..., 1]
    reaction_rate = arrhenius_rate(state, params)

    residence = params.flow_rate / params.volume
    dca_dt = residence * (inputs.feed_concentration - ca) - reaction_rate
    reaction_heat = -(params.heat_of_reaction / params.rho_cp) * reaction_rate
    feed_heat = residence * (inputs.feed_temperature - temperature)
    coolant_heat = (
        params.ua
        / (params.rho_cp * params.volume)
        * (inputs.coolant_temperature - temperature)
    )
    dtemp_dt = feed_heat + reaction_heat + coolant_heat

    return np.stack([dca_dt, dtemp_dt], axis=-1)


def rk4_step(
    state: np.ndarray,
    dt: float,
    inputs: CSTRInputs = CSTRInputs(),
    params: CSTRParameters = CSTRParameters(),
) -> np.ndarray:
    k1 = rhs(state, inputs, params)
    k2 = rhs(state + 0.5 * dt * k1, inputs, params)
    k3 = rhs(state + 0.5 * dt * k2, inputs, params)
    k4 = rhs(state + dt * k3, inputs, params)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def simulate(
    initial_state: CSTRState = CSTRState(),
    inputs: CSTRInputs = CSTRInputs(),
    params: CSTRParameters = CSTRParameters(),
    minutes: float = 10.0,
    dt: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    if minutes <= 0:
        raise ValueError("minutes must be positive")
    if dt <= 0:
        raise ValueError("dt must be positive")

    steps = int(np.ceil(minutes / dt))
    times = np.linspace(0.0, steps * dt, steps + 1)
    states = np.empty((steps + 1, 2), dtype=float)
    states[0] = [initial_state.concentration, initial_state.temperature]

    for index in range(steps):
        states[index + 1] = rk4_step(states[index], dt, inputs, params)

    return times, states
