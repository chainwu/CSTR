from __future__ import annotations

from dataclasses import dataclass

import torch

FEATURE_CENTER = (0.6, 375.0, 1.0, 350.0, 300.0)
FEATURE_SCALE = (0.6, 75.0, 0.2, 20.0, 20.0)
FEATURE_LOW = (0.0, 300.0, 0.8, 330.0, 280.0)
FEATURE_HIGH = (1.2, 450.0, 1.2, 370.0, 320.0)


@dataclass(frozen=True)
class TorchCSTRParameters:
    flow_rate: float = 100.0
    volume: float = 100.0
    heat_of_reaction: float = -50_000.0
    pre_exponential: float = 7.2e10
    activation_temperature: float = 8750.0
    density: float = 1000.0
    heat_capacity: float = 0.239
    ua: float = 5.0e4

    @property
    def rho_cp(self) -> float:
        return self.density * self.heat_capacity


def tensor_constant(values: tuple[float, ...], device: torch.device | str) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32, device=device)


def normalize_features(features: torch.Tensor) -> torch.Tensor:
    center = tensor_constant(FEATURE_CENTER, features.device)
    scale = tensor_constant(FEATURE_SCALE, features.device)
    return (features - center) / scale


def cstr_rhs_torch(features: torch.Tensor, params: TorchCSTRParameters) -> torch.Tensor:
    """Return derivatives for columns [C_A, T, C_Af, T_f, T_c]."""

    ca = features[:, 0]
    temperature = features[:, 1]
    feed_concentration = features[:, 2]
    feed_temperature = features[:, 3]
    coolant_temperature = features[:, 4]

    reaction_rate = params.pre_exponential * torch.exp(
        -params.activation_temperature / temperature
    ) * ca
    residence = params.flow_rate / params.volume
    dca_dt = residence * (feed_concentration - ca) - reaction_rate
    dtemp_dt = (
        residence * (feed_temperature - temperature)
        - (params.heat_of_reaction / params.rho_cp) * reaction_rate
        + params.ua
        / (params.rho_cp * params.volume)
        * (coolant_temperature - temperature)
    )
    return torch.stack([dca_dt, dtemp_dt], dim=1)


def build_surrogate(in_features: int = 5, out_features: int = 2) -> torch.nn.Module:
    try:
        from physicsnemo.models.mlp.fully_connected import FullyConnected

        return FullyConnected(
            in_features=in_features,
            out_features=out_features,
            num_layers=4,
            layer_size=128,
        )
    except Exception:
        return torch.nn.Sequential(
            torch.nn.Linear(in_features, 128),
            torch.nn.SiLU(),
            torch.nn.Linear(128, 128),
            torch.nn.SiLU(),
            torch.nn.Linear(128, 128),
            torch.nn.SiLU(),
            torch.nn.Linear(128, out_features),
        )
