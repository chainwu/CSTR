# CSTR Dynamic Simulator with Neural-Network Surrogate

## 1. Project

This project models a non-isothermal continuous stirred tank reactor (CSTR) for
the first-order reaction:

```text
A -> B
-r_A = k C_A
k = k_0 exp(-(E/R) / T)
```

The reactor has two dynamic states:

- `C_A(t)`: concentration of reactant A, in `mol/L`
- `T(t)`: reactor temperature, in `K`

The main manipulated input is:

- `T_c(t)`: cooling-water temperature, in `K`

The project supports two simulation paths:

- A deterministic simulator that directly integrates the nonlinear CSTR mass and
  energy balance equations.
- A neural-network surrogate that learns the differential-equation right-hand
  side and then rolls the dynamics forward in time.

The goal is to apply coolant-temperature changes and observe the reactor
concentration and temperature responses, similar to textbook Figures 2.7 and
2.8.

## 2. Parameters

The CSTR model uses the following nominal conditions and physical parameters:

| Symbol | Description | Value |
| --- | --- | --- |
| `V` | Reactor volume | `100 L` |
| `q` | Volumetric flow rate | `100 L/min` |
| `C_A0` | Feed concentration | `1.0 mol/L` |
| `T_0` | Feed temperature | `350 K` |
| `T_c` | Nominal cooling-water temperature | `300 K` |
| `rho` | Fluid density | `1000 g/L` |
| `C_p` | Heat capacity | `0.239 J/(g K)` |
| `k_0` | Arrhenius pre-exponential factor | `7.2e10 min^-1` |
| `E/R` | Activation temperature | `8750 K` |
| `Delta H_r` | Heat of reaction | `-50000 J/mol` |
| `UA` | Overall heat-transfer coefficient times area | `5e4 J/(min K)` |

The stable nominal steady state used as the default initial condition is:

```text
C_A = 0.87725295 mol/L
T   = 324.47544343 K
```

## 3. Design Explain

The deterministic CSTR model is implemented in:

```text
src/cstr_sim/model.py
```

The mass balance is:

```text
dC_A/dt = (q/V)(C_A0 - C_A) - k C_A
```

The energy balance is:

```text
dT/dt = (q/V)(T_0 - T)
        + (-Delta H_r / (rho C_p)) k C_A
        + (UA / (rho C_p V))(T_c - T)
```

The deterministic simulator uses fourth-order Runge-Kutta integration to advance
`[C_A, T]` in time.

The neural-network model is implemented in:

```text
src/cstr_sim/torch_model.py
scripts/train_surrogate.py
scripts/simulate_surrogate.py
```

The neural network learns this mapping:

```text
[C_A, T, C_Af, T_f, T_c] -> [dC_A/dt, dT/dt]
```

During neural simulation, the trained model predicts derivatives at each time
step. The simulator then integrates those learned derivatives with RK4. This
allows the model to simulate dynamic responses, for example a step change in
cooling-water temperature at a specified time.

Main scripts:

| Script | Purpose |
| --- | --- |
| `scripts/simulate.py` | Deterministic CSTR simulation |
| `scripts/train_surrogate.py` | Train the neural-network RHS surrogate |
| `scripts/simulate_surrogate.py` | Simulate dynamics using the trained neural network |
| `scripts/generate_doc_figures.py` | Generate textbook-style response figures |

## 4. Training Process

Use the existing environment and install dependencies:

```bash
conda activate CSTR
pip install -r requirements.txt
```

Train the neural-network surrogate for 2000 epochs on GPU:

```bash
python scripts/train_surrogate.py --epochs 2000 --samples 20000 --batch-size 1024 --device cuda --out outputs/cstr_surrogate.pt
```

Training details:

- Input features: `[C_A, T, C_Af, T_f, T_c]`
- Target outputs: `[dC_A/dt, dT/dt]`
- The training set samples both broad operating conditions and additional points
  near the nominal steady state.
- Features are normalized before entering the neural network.
- Targets are standardized using target mean and scale saved in the checkpoint.
- The default network uses PhysicsNeMo `FullyConnected` when available and falls
  back to a PyTorch multilayer perceptron otherwise.

After training, simulate a coolant-temperature step with the neural network:

```bash
python scripts/simulate_surrogate.py --model outputs/cstr_surrogate.pt --minutes 10 --dt 0.01 --step-time 2 --step-target coolant --step-delta -10 --device cuda
```

Generate deterministic concentration and temperature response figures:

```bash
python scripts/generate_doc_figures.py
```

Run tests:

```bash
pytest
```

## 5. Final Results

### Neural-Network Training Result

A 2000-epoch GPU training run was completed on an NVIDIA GeForce RTX 2080 Ti.
The trained checkpoint is:

```text
outputs/cstr_surrogate.pt
```

Final reported training loss:

```text
epoch=02000 loss=6.579208e-05
```

Held-out validation error over the broader sampled operating region:

```text
validation_normalized_mse = 1.058716e-04
dCA_dt_rmse               = 3.153806e-01 mol/L/min
dT_dt_rmse                = 7.270872e+01 K/min
```

Local validation error near the nominal operating region:

```text
local_validation_normalized_mse = 1.599712e-05
local_dCA_dt_rmse               = 1.029290e-01 mol/L/min
local_dT_dt_rmse                = 3.143141e+01 K/min
```

### Neural Simulation Example

A neural-network rollout with a coolant-temperature step produced:

```text
final C_A = 0.967446 mol/L
final T   = 309.464813 K
```

Generated files:

```text
outputs/cstr_surrogate_step.csv
outputs/cstr_surrogate_step.png
```

For a constant cooling-water temperature of `T_c = 305 K`, the neural simulator
produced the reactor-temperature curve:

```text
outputs/reactor_temperature_tc305.png
```

Summary values:

```text
initial reactor temperature = 324.475433 K
final reactor temperature   = 318.718658 K
minimum reactor temperature = 318.446808 K
maximum reactor temperature = 324.475433 K
```

### Deterministic Figures Similar to Fig. 2.7 and Fig. 2.8

The deterministic simulator generated two textbook-style figures for coolant
steps:

```text
outputs/fig_2_7_concentration_response.png
outputs/fig_2_8_temperature_response.png
```

Fig. 2.7-style concentration response:

![Fig. 2.7 concentration response](outputs/fig_2_7_concentration_response.png)

Fig. 2.8-style reactor-temperature response:

![Fig. 2.8 temperature response](outputs/fig_2_8_temperature_response.png)

The coolant-temperature cases were:

```text
T_c = 290 K
T_c = 295 K
T_c = 300 K
T_c = 305 K
```

Final values from the deterministic simulations:

```text
T_c=290 K: final C_A=0.951939 mol/L, final T=312.656185 K
T_c=295 K: final C_A=0.926771 mol/L, final T=317.742091 K
T_c=300 K: final C_A=0.877253 mol/L, final T=324.475443 K
T_c=305 K: final C_A=0.096356 mol/L, final T=380.481487 K
```

A larger coolant temperature such as `T_c = 310 K` caused thermal runaway in the
current deterministic model, so it was excluded from the final comparison
figures.
