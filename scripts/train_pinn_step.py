#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root
import torch

from cstr_sim import CSTRInputs, rhs


@dataclass(frozen=True)
class StepCase:
    minutes: float = 10.0
    step_time: float = 2.0
    tc_initial: float = 290.0
    tc_final: float = 305.0
    ca_feed: float = 1.0
    t_feed: float = 350.0


class PINN(torch.nn.Module):
    def __init__(self, hidden: int = 96, layers: int = 4) -> None:
        super().__init__()
        modules: list[torch.nn.Module] = [torch.nn.Linear(1, hidden), torch.nn.Tanh()]
        for _ in range(layers - 1):
            modules.extend([torch.nn.Linear(hidden, hidden), torch.nn.Tanh()])
        modules.append(torch.nn.Linear(hidden, 2))
        self.net = torch.nn.Sequential(*modules)

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        return self.net(tau)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a PINN for the CSTR coolant step case.")
    parser.add_argument("--epochs", type=int, default=8000)
    parser.add_argument("--collocation", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--print-every", type=int, default=500)
    parser.add_argument("--lbfgs-steps", type=int, default=300)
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


def reference_solution(case: StepCase, initial_state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dt = 0.001
    steps = int(round(case.minutes / dt))
    sample_every = 10
    times = []
    states = []
    state = initial_state.astype(float).copy()

    def coolant_temperature(time_min: float) -> float:
        return case.tc_initial if time_min < case.step_time else case.tc_final

    def rk4_step(time_min: float, current: np.ndarray) -> np.ndarray:
        def f(t: float, y: np.ndarray) -> np.ndarray:
            return rhs(y, CSTRInputs(coolant_temperature=coolant_temperature(t)))

        k1 = f(time_min, current)
        k2 = f(time_min + 0.5 * dt, current + 0.5 * dt * k1)
        k3 = f(time_min + 0.5 * dt, current + 0.5 * dt * k2)
        k4 = f(time_min + dt, current + dt * k3)
        return current + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    for index in range(steps + 1):
        time_min = index * dt
        if index % sample_every == 0:
            times.append(time_min)
            states.append(state.copy())
        if index < steps:
            state = rk4_step(time_min, state)

    return np.asarray(times), np.asarray(states)


def cstr_rhs_torch(ca: torch.Tensor, temp: torch.Tensor, tc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    q_over_v = 1.0
    ca_feed = 1.0
    t_feed = 350.0
    heat_of_reaction = -50_000.0
    rho_cp = 1000.0 * 0.239
    ua_over_rhocp_v = 5.0e4 / (rho_cp * 100.0)
    k = 7.2e10 * torch.exp(-8750.0 / temp)
    reaction_rate = k * ca
    dca_dt = q_over_v * (ca_feed - ca) - reaction_rate
    dtemp_dt = (
        q_over_v * (t_feed - temp)
        - (heat_of_reaction / rho_cp) * reaction_rate
        + ua_over_rhocp_v * (tc - temp)
    )
    return dca_dt, dtemp_dt


def predict_post_step(model: PINN, post_time: torch.Tensor, initial_state: torch.Tensor, case: StepCase) -> tuple[torch.Tensor, torch.Tensor]:
    duration = case.minutes - case.step_time
    u = post_time / duration
    tau = 2.0 * u - 1.0
    raw = model(tau)
    ca0 = initial_state[0]
    temp0 = initial_state[1]
    ca = ca0 + u * 1.0 * raw[:, 0:1]
    temp = temp0 + u * 220.0 * raw[:, 1:2]
    return ca, temp


def predict_states(model: PINN, time_min: torch.Tensor, initial_state: torch.Tensor, case: StepCase) -> tuple[torch.Tensor, torch.Tensor]:
    ca = torch.full_like(time_min, initial_state[0])
    temp = torch.full_like(time_min, initial_state[1])
    mask = time_min >= case.step_time
    if torch.any(mask):
        post_time = time_min[mask].reshape(-1, 1) - case.step_time
        ca_post, temp_post = predict_post_step(model, post_time, initial_state, case)
        ca[mask] = ca_post.reshape(-1)
        temp[mask] = temp_post.reshape(-1)
    return ca, temp


def pinn_loss(model: PINN, post_time: torch.Tensor, initial_state: torch.Tensor, case: StepCase) -> tuple[torch.Tensor, dict[str, float]]:
    post_time = post_time.clone().detach().requires_grad_(True)
    ca, temp = predict_post_step(model, post_time, initial_state, case)
    dca_dt = torch.autograd.grad(ca, post_time, torch.ones_like(ca), create_graph=True)[0]
    dtemp_dt = torch.autograd.grad(temp, post_time, torch.ones_like(temp), create_graph=True)[0]
    tc = torch.full_like(post_time, case.tc_final)
    rhs_ca, rhs_temp = cstr_rhs_torch(ca, temp, tc)
    residual_ca = dca_dt - rhs_ca
    residual_temp = (dtemp_dt - rhs_temp) / 100.0
    physics = torch.mean(residual_ca**2) + torch.mean(residual_temp**2)

    zero = torch.zeros((1, 1), dtype=torch.float32, device=post_time.device)
    ca_ic, temp_ic = predict_post_step(model, zero, initial_state, case)
    ic = (ca_ic - initial_state[0]).pow(2).mean() + ((temp_ic - initial_state[1]) / 100.0).pow(2).mean()

    ca_penalty = torch.mean(torch.relu(-ca) ** 2 + torch.relu(ca - 1.2) ** 2)
    temp_penalty = torch.mean(torch.relu(280.0 - temp) ** 2 + torch.relu(temp - 600.0) ** 2) / 100.0
    loss = physics + 100.0 * ic + 10.0 * ca_penalty + temp_penalty
    return loss, {
        "physics": float(physics.detach().cpu()),
        "ic": float(ic.detach().cpu()),
        "ca_penalty": float(ca_penalty.detach().cpu()),
        "temp_penalty": float(temp_penalty.detach().cpu()),
    }


def train(model: PINN, initial_state: torch.Tensor, case: StepCase, args: argparse.Namespace) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    step_time = torch.tensor([[case.step_time]], dtype=torch.float32, device=initial_state.device)
    zero_time = torch.tensor([[0.0]], dtype=torch.float32, device=initial_state.device)
    final_time = torch.tensor([[case.minutes]], dtype=torch.float32, device=initial_state.device)

    for epoch in range(1, args.epochs + 1):
        duration = case.minutes - case.step_time
        random_times = duration * torch.rand(args.collocation, 1, dtype=torch.float32, device=initial_state.device)
        grid_times = torch.linspace(0.0, duration, args.collocation // 4, device=initial_state.device).reshape(-1, 1)
        early_times = duration * torch.rand(args.collocation // 4, 1, device=initial_state.device) ** 2
        zero_post = torch.zeros((1, 1), dtype=torch.float32, device=initial_state.device)
        final_post = torch.full((1, 1), duration, dtype=torch.float32, device=initial_state.device)
        post_time = torch.cat([random_times, grid_times, early_times, zero_post, final_post], dim=0)

        loss, parts = pinn_loss(model, post_time, initial_state, case)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()

        if epoch == 1 or epoch % args.print_every == 0:
            print(
                f"epoch={epoch:05d} loss={loss.item():.6e} "
                f"physics={parts['physics']:.6e} ic={parts['ic']:.6e}"
            )




def refine_lbfgs(model: PINN, initial_state: torch.Tensor, case: StepCase, args: argparse.Namespace) -> None:
    if args.lbfgs_steps <= 0:
        return
    duration = case.minutes - case.step_time
    grid = torch.linspace(0.0, duration, args.collocation * 2, device=initial_state.device).reshape(-1, 1)
    early = duration * torch.linspace(0.0, 1.0, args.collocation, device=initial_state.device).reshape(-1, 1) ** 2
    post_time = torch.cat([grid, early], dim=0)
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=0.4,
        max_iter=args.lbfgs_steps,
        max_eval=args.lbfgs_steps * 2,
        tolerance_grad=1e-9,
        tolerance_change=1e-11,
        line_search_fn="strong_wolfe",
    )

    iteration = 0

    def closure() -> torch.Tensor:
        nonlocal iteration
        optimizer.zero_grad(set_to_none=True)
        loss, parts = pinn_loss(model, post_time, initial_state, case)
        loss.backward()
        iteration += 1
        if iteration == 1 or iteration % 50 == 0:
            print(
                f"lbfgs_iter={iteration:04d} loss={loss.item():.6e} "
                f"physics={parts['physics']:.6e}"
            )
        return loss

    optimizer.step(closure)

def save_results(model: PINN, initial_state_np: np.ndarray, case: StepCase, args: argparse.Namespace) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    ref_times, ref_states = reference_solution(case, initial_state_np)
    eval_times = torch.tensor(ref_times.reshape(-1, 1), dtype=torch.float32, device=device)
    initial_state = torch.tensor(initial_state_np, dtype=torch.float32, device=device)
    with torch.no_grad():
        ca, temp = predict_states(model, eval_times, initial_state, case)
    pinn_states = np.column_stack([ca.cpu().numpy().ravel(), temp.cpu().numpy().ravel()])

    error = pinn_states - ref_states
    rmse = np.sqrt(np.mean(error**2, axis=0))
    mae = np.mean(np.abs(error), axis=0)

    csv_path = args.out_dir / "pinn_tc290_to_305_comparison.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_min", "pinn_C_A_mol_L", "pinn_T_K", "rk4_C_A_mol_L", "rk4_T_K"])
        writer.writerows(zip(ref_times, pinn_states[:, 0], pinn_states[:, 1], ref_states[:, 0], ref_states[:, 1]))

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(ref_times, ref_states[:, 0], color="#111827", linewidth=2, label="Reference RK4")
    ax.plot(ref_times, pinn_states[:, 0], color="#2563eb", linestyle="--", linewidth=2, label="PINN")
    ax.axvline(case.step_time, color="#6b7280", linestyle=":", linewidth=1.4)
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("C_A (mol/L)")
    ax.set_title("PINN vs RK4: Concentration, T_c 290 K -> 305 K")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    ca_plot = args.out_dir / "pinn_vs_reference_concentration.png"
    fig.savefig(ca_plot, dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(ref_times, ref_states[:, 1], color="#111827", linewidth=2, label="Reference RK4")
    ax.plot(ref_times, pinn_states[:, 1], color="#dc2626", linestyle="--", linewidth=2, label="PINN")
    ax.axvline(case.step_time, color="#6b7280", linestyle=":", linewidth=1.4)
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("T (K)")
    ax.set_title("PINN vs RK4: Reactor Temperature, T_c 290 K -> 305 K")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    temp_plot = args.out_dir / "pinn_vs_reference_temperature.png"
    fig.savefig(temp_plot, dpi=180)
    plt.close(fig)

    torch.save(model.state_dict(), args.out_dir / "cstr_pinn_tc290_to_305.pt")
    print(f"rmse_C_A={rmse[0]:.6e} mol/L")
    print(f"rmse_T={rmse[1]:.6e} K")
    print(f"mae_C_A={mae[0]:.6e} mol/L")
    print(f"mae_T={mae[1]:.6e} K")
    print(f"reference_final_C_A={ref_states[-1, 0]:.6f} mol/L")
    print(f"reference_final_T={ref_states[-1, 1]:.6f} K")
    print(f"pinn_final_C_A={pinn_states[-1, 0]:.6f} mol/L")
    print(f"pinn_final_T={pinn_states[-1, 1]:.6f} K")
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
    initial_state = torch.tensor(initial_state_np, dtype=torch.float32, device=device)
    model = PINN().to(device)
    print(
        f"initial_state: C_A={initial_state_np[0]:.6f} mol/L, "
        f"T={initial_state_np[1]:.6f} K"
    )
    train(model, initial_state, case, args)
    refine_lbfgs(model, initial_state, case, args)
    save_results(model, initial_state_np, case, args)


if __name__ == "__main__":
    main()
