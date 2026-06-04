#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from cstr_sim.torch_model import (
    FEATURE_CENTER,
    FEATURE_HIGH,
    FEATURE_LOW,
    FEATURE_SCALE,
    TorchCSTRParameters,
    build_surrogate,
    cstr_rhs_torch,
    normalize_features,
    tensor_constant,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a PhysicsNeMo CSTR RHS surrogate.")
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--samples", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", type=Path, default=Path("outputs/cstr_surrogate.pt"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def sample_features(count: int, device: torch.device) -> torch.Tensor:
    low = tensor_constant(FEATURE_LOW, device)
    high = tensor_constant(FEATURE_HIGH, device)
    global_count = count // 2
    local_count = count - global_count

    global_features = low + (high - low) * torch.rand(global_count, 5, device=device)
    local_center = torch.tensor([0.87725295, 324.47544343, 1.0, 350.0, 300.0], device=device)
    local_scale = torch.tensor([0.08, 8.0, 0.03, 4.0, 8.0], device=device)
    local_features = local_center + local_scale * torch.randn(local_count, 5, device=device)
    local_features = torch.maximum(torch.minimum(local_features, high), low)
    steady_state = local_center.expand(16, 5)
    return torch.cat([global_features, local_features, steady_state], dim=0)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    params = TorchCSTRParameters()
    model = build_surrogate().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    features = sample_features(args.samples, device)
    sample_count = features.shape[0]
    targets = cstr_rhs_torch(features, params)
    target_mean = targets.mean(dim=0)
    target_scale = targets.std(dim=0).clamp_min(1.0)
    targets = (targets - target_mean) / target_scale

    for epoch in range(1, args.epochs + 1):
        indices = torch.randint(0, sample_count, (args.batch_size,), device=device)
        batch_features = features[indices]
        batch_targets = targets[indices]
        prediction = model(normalize_features(batch_features))
        loss = torch.nn.functional.mse_loss(prediction, batch_targets)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % 100 == 0:
            print(f"epoch={epoch:05d} loss={loss.item():.6e}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "target_mean": target_mean.detach().cpu(),
            "target_scale": target_scale.detach().cpu(),
            "feature_center": torch.tensor(FEATURE_CENTER),
            "feature_scale": torch.tensor(FEATURE_SCALE),
            "feature_low": torch.tensor(FEATURE_LOW),
            "feature_high": torch.tensor(FEATURE_HIGH),
            "device": str(device),
        },
        args.out,
    )
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
