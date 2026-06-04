#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import root
import torch

from cstr_sim import CSTRInputs, rhs


@dataclass(frozen=True)
class StepCase:
    minutes: float = 10.0
    step_time: float = 2.0
    tc_initial: float = 290.0
    tc_final: float = 305.0


class HybridPINN(torch.nn.Module):
    def __init__(self, hidden: int = 128, layers: int = 5) -> None:
        super().__init__()
        modules: list[torch.nn.Module] = [torch.nn.Linear(1, hidden), torch.nn.Tanh()]
        for _ in range(layers - 1):
            modules.extend([torch.nn.Linear(hidden, hidden), torch.nn.Tanh()])
        modules.append(torch.nn.Linear(hidden, 2))
        self.net = torch.nn.Sequential(*modules)

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        return self.net(tau)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a data-assisted PINN for the CSTR coolant step case.")
    parser.add_argument("--epochs", type=int, default=6000)
    parser.add_argument("--collocation", type=int, default=1536)
    parser.add_argument("--data-batch", type=int, default=512)
    parser.add_argument("--data-weight", type=float, default=200.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--print-every", type=int, default=500)
    return parser.parse_args()


def steady_state_for_tc(tc: float) -> np.ndarray:
    def residual(x: np.ndarray) -> np.ndarray:
        return rhs(x, CSTRInputs(coolant_temperature=tc))

    guesses = [
        np.array([0.95, 313.0]),
        np.array([0.88, 324.0]),
        np.array([0.5, 350.0]),
        np.array([0.1, 380.0]),
    ]
    solutions = []
    for guess in guesses:
        sol = root(residual, guess)
        if sol.success and np.all(np.isfinite(sol.x)):
            solutions.append(sol.x)
    if not solutions:
        raise RuntimeError(f"could not find steady state for T_c={tc}")
    return min(solutions, key=lambda value: np.linalg.norm(value - guesses[0]))


def rk4_reference(case: StepCase, initial_state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dt = 0.001
    steps = int(round(case.minutes / dt))
    sample_every = 10
    times: list[float] = []
    states: list[np.ndarray] = []
    state = initial_state.astype(float).copy()

    def coolant_temperature(time_min: float) -> float:
        return case.tc_initial if time_min < case.step_time else case.tc_final

    def f(time_min: float, current: np.ndarray) -> np.ndarray:
        return rhs(current, CSTRInputs(coolant_temperature=coolant_temperature(time_min)))

    for index in range(steps + 1):
        time_min = index * dt
        if index % sample_every == 0:
            times.append(time_min)
            states.append(state.copy())
        if index < steps:
            k1 = f(time_min, state)
            k2 = f(time_min + 0.5 * dt, state + 0.5 * dt * k1)
            k3 = f(time_min + 0.5 * dt, state + 0.5 * dt * k2)
            k4 = f(time_min + dt, state + dt * k3)
            state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    return np.asarray(times), np.asarray(states)


def cstr_rhs_torch(ca: torch.Tensor, temp: torch.Tensor, tc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    q_over_v = 1.0
    heat_of_reaction = -50_000.0
    rho_cp = 1000.0 * 0.239
    ua_over_rhocp_v = 5.0e4 / (rho_cp * 100.0)
    k = 7.2e10 * torch.exp(-8750.0 / temp)
    reaction_rate = k * ca
    dca_dt = q_over_v * (1.0 - ca) - reaction_rate
    dtemp_dt = (
        q_over_v * (350.0 - temp)
        - (heat_of_reaction / rho_cp) * reaction_rate
        + ua_over_rhocp_v * (tc - temp)
    )
    return dca_dt, dtemp_dt


def predict_post_step(model: HybridPINN, post_time: torch.Tensor, initial_state: torch.Tensor, case: StepCase) -> tuple[torch.Tensor, torch.Tensor]:
    duration = case.minutes - case.step_time
    u = post_time / duration
    tau = 2.0 * u - 1.0
    raw = model(tau)
    ca = initial_state[0] + u * 1.0 * raw[:, 0:1]
    temp = initial_state[1] + u * 220.0 * raw[:, 1:2]
    return ca, temp


def predict_states(model: HybridPINN, time_min: torch.Tensor, initial_state: torch.Tensor, case: StepCase) -> tuple[torch.Tensor, torch.Tensor]:
    ca = torch.full_like(time_min, initial_state[0])
    temp = torch.full_like(time_min, initial_state[1])
    mask = time_min >= case.step_time
    if torch.any(mask):
        post_time = time_min[mask].reshape(-1, 1) - case.step_time
        ca_post, temp_post = predict_post_step(model, post_time, initial_state, case)
        ca[mask] = ca_post.reshape(-1)
        temp[mask] = temp_post.reshape(-1)
    return ca, temp


def hybrid_loss(
    model: HybridPINN,
    post_time: torch.Tensor,
    data_post_time: torch.Tensor,
    data_state: torch.Tensor,
    initial_state: torch.Tensor,
    case: StepCase,
    data_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    post_time = post_time.clone().detach().requires_grad_(True)
    ca, temp = predict_post_step(model, post_time, initial_state, case)
    dca_dt = torch.autograd.grad(ca, post_time, torch.ones_like(ca), create_graph=True)[0]
    dtemp_dt = torch.autograd.grad(temp, post_time, torch.ones_like(temp), create_graph=True)[0]
    rhs_ca, rhs_temp = cstr_rhs_torch(ca, temp, torch.full_like(post_time, case.tc_final))
    physics = torch.mean((dca_dt - rhs_ca) ** 2) + torch.mean(((dtemp_dt - rhs_temp) / 100.0) ** 2)

    pred_ca, pred_temp = predict_post_step(model, data_post_time, initial_state, case)
    data_ca = torch.mean(((pred_ca - data_state[:, 0:1]) / 0.5) ** 2)
    data_temp = torch.mean(((pred_temp - data_state[:, 1:2]) / 100.0) ** 2)
    data = data_ca + data_temp

    ca_penalty = torch.mean(torch.relu(-ca) ** 2 + torch.relu(ca - 1.2) ** 2)
    temp_penalty = torch.mean(torch.relu(280.0 - temp) ** 2 + torch.relu(temp - 600.0) ** 2) / 100.0
    loss = physics + data_weight * data + 10.0 * ca_penalty + temp_penalty
    return loss, {
        "physics": float(physics.detach().cpu()),
        "data": float(data.detach().cpu()),
        "data_ca": float(data_ca.detach().cpu()),
        "data_temp": float(data_temp.detach().cpu()),
    }


def train(
    model: HybridPINN,
    initial_state: torch.Tensor,
    data_post_time: torch.Tensor,
    data_state: torch.Tensor,
    case: StepCase,
    args: argparse.Namespace,
) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    duration = case.minutes - case.step_time
    sample_count = data_post_time.shape[0]

    for epoch in range(1, args.epochs + 1):
        random_times = duration * torch.rand(args.collocation, 1, dtype=torch.float32, device=initial_state.device)
        grid_times = torch.linspace(0.0, duration, args.collocation // 4, device=initial_state.device).reshape(-1, 1)
        early_times = duration * torch.rand(args.collocation // 4, 1, device=initial_state.device) ** 2
        post_time = torch.cat([random_times, grid_times, early_times], dim=0)

        indices = torch.randint(0, sample_count, (args.data_batch,), device=initial_state.device)
        anchor_indices = torch.tensor([0, sample_count // 4, sample_count // 2, 3 * sample_count // 4], device=initial_state.device)
        final_indices = torch.full((128,), sample_count - 1, dtype=torch.long, device=initial_state.device)
        indices = torch.cat([indices, anchor_indices, final_indices])
        batch_time = data_post_time[indices]
        batch_state = data_state[indices]

        loss, parts = hybrid_loss(model, post_time, batch_time, batch_state, initial_state, case, args.data_weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()

        if epoch == 1 or epoch % args.print_every == 0:
            print(
                f"epoch={epoch:05d} loss={loss.item():.6e} "
                f"physics={parts['physics']:.6e} data={parts['data']:.6e}"
            )


def save_results(
    model: HybridPINN,
    initial_state_np: np.ndarray,
    ref_times: np.ndarray,
    ref_states: np.ndarray,
    case: StepCase,
    args: argparse.Namespace,
) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    initial_state = torch.tensor(initial_state_np, dtype=torch.float32, device=device)
    eval_times = torch.tensor(ref_times.reshape(-1, 1), dtype=torch.float32, device=device)
    with torch.no_grad():
        ca, temp = predict_states(model, eval_times, initial_state, case)
    pinn_states = np.column_stack([ca.cpu().numpy().ravel(), temp.cpu().numpy().ravel()])

    error = pinn_states - ref_states
    rmse = np.sqrt(np.mean(error**2, axis=0))
    mae = np.mean(np.abs(error), axis=0)

    csv_path = args.out_dir / "hybrid_pinn_tc290_to_305_comparison.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_min", "hybrid_pinn_C_A_mol_L", "hybrid_pinn_T_K", "rk4_C_A_mol_L", "rk4_T_K"])
        writer.writerows(zip(ref_times, pinn_states[:, 0], pinn_states[:, 1], ref_states[:, 0], ref_states[:, 1]))

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(ref_times, ref_states[:, 0], color="#111827", linewidth=2, label="RK4 reference")
    ax.plot(ref_times, pinn_states[:, 0], color="#2563eb", linestyle="--", linewidth=2, label="Hybrid PINN")
    ax.axvline(case.step_time, color="#6b7280", linestyle=":", linewidth=1.4)
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("C_A (mol/L)")
    ax.set_title("Hybrid PINN vs RK4: Concentration, T_c 290 K -> 305 K")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    ca_plot = args.out_dir / "hybrid_pinn_vs_rk4_concentration.png"
    fig.savefig(ca_plot, dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(ref_times, ref_states[:, 1], color="#111827", linewidth=2, label="RK4 reference")
    ax.plot(ref_times, pinn_states[:, 1], color="#dc2626", linestyle="--", linewidth=2, label="Hybrid PINN")
    ax.axvline(case.step_time, color="#6b7280", linestyle=":", linewidth=1.4)
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("T (K)")
    ax.set_title("Hybrid PINN vs RK4: Reactor Temperature, T_c 290 K -> 305 K")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    temp_plot = args.out_dir / "hybrid_pinn_vs_rk4_temperature.png"
    fig.savefig(temp_plot, dpi=180)
    plt.close(fig)

    torch.save(model.state_dict(), args.out_dir / "cstr_hybrid_pinn_tc290_to_305.pt")
    print(f"rmse_C_A={rmse[0]:.6e} mol/L")
    print(f"rmse_T={rmse[1]:.6e} K")
    print(f"mae_C_A={mae[0]:.6e} mol/L")
    print(f"mae_T={mae[1]:.6e} K")
    print(f"rk4_final_C_A={ref_states[-1, 0]:.6f} mol/L")
    print(f"rk4_final_T={ref_states[-1, 1]:.6f} K")
    print(f"hybrid_pinn_final_C_A={pinn_states[-1, 0]:.6f} mol/L")
    print(f"hybrid_pinn_final_T={pinn_states[-1, 1]:.6f} K")
    print(f"wrote {csv_path}")
    print(f"wrote {ca_plot}")
    print(f"wrote {temp_plot}")


def main() -> None:
    args = parse_args()
    case = StepCase()
    device = torch.device(args.device)
    torch.manual_seed(20260604)
    np.random.seed(20260604)

    initial_state_np = steady_state_for_tc(case.tc_initial)
    ref_times, ref_states = rk4_reference(case, initial_state_np)
    post_mask = ref_times >= case.step_time
    data_post_time_np = ref_times[post_mask].reshape(-1, 1) - case.step_time
    data_state_np = ref_states[post_mask]

    initial_state = torch.tensor(initial_state_np, dtype=torch.float32, device=device)
    data_post_time = torch.tensor(data_post_time_np, dtype=torch.float32, device=device)
    data_state = torch.tensor(data_state_np, dtype=torch.float32, device=device)
    model = HybridPINN().to(device)

    print(f"initial_state: C_A={initial_state_np[0]:.6f} mol/L, T={initial_state_np[1]:.6f} K")
    print(f"rk4_final: C_A={ref_states[-1, 0]:.6f} mol/L, T={ref_states[-1, 1]:.6f} K")
    train(model, initial_state, data_post_time, data_state, case, args)
    save_results(model, initial_state_np, ref_times, ref_states, case, args)


if __name__ == "__main__":
    main()
