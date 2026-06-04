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

The project supports three simulation paths:

- A deterministic simulator that directly integrates the nonlinear CSTR mass and
  energy balance equations.
- A neural-network surrogate that learns the differential-equation right-hand
  side and then rolls the dynamics forward in time.
- Physics-informed neural networks (PINNs) that predict `C_A(t)` and `T(t)`
  directly while enforcing the CSTR differential equations through automatic
  differentiation.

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

The PINN models are implemented in:

```text
scripts/train_pinn_step.py
scripts/train_hybrid_pinn_step.py
```

The pure PINN predicts the state trajectory directly:

```text
t -> [C_A(t), T(t)]
```

Its loss uses the CSTR physics residuals:

```text
dC_A/dt - RHS_C_A(C_A, T, T_c) = 0
dT/dt   - RHS_T(C_A, T, T_c)   = 0
```

The derivatives are computed by PyTorch automatic differentiation. The pure PINN
does not use RK4 during prediction. For this CSTR step response, the pure PINN
struggled because the `T_c = 290 K -> 305 K` step creates a stiff thermal
excursion. A second data-assisted, or hybrid, PINN was therefore added. The
hybrid PINN keeps the physics-residual loss but also uses RK4 trajectory samples
as supervised anchors:

```text
loss = physics_residual_loss + RK4_data_loss
```

This hybrid formulation greatly improved agreement with the RK4 reference.

Main scripts:

| Script | Purpose |
| --- | --- |
| `scripts/simulate.py` | Deterministic CSTR simulation |
| `scripts/train_surrogate.py` | Train the neural-network RHS surrogate |
| `scripts/simulate_surrogate.py` | Simulate dynamics using the trained neural network |
| `scripts/generate_doc_figures.py` | Generate textbook-style response figures |
| `scripts/train_pinn_step.py` | Train a pure PINN for the coolant-step case |
| `scripts/train_hybrid_pinn_step.py` | Train a data-assisted PINN using physics residuals plus RK4 data |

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

Train the pure PINN for the `T_c = 290 K -> 305 K at 2 min` case:

```bash
python scripts/train_pinn_step.py --epochs 6000 --collocation 1536 --device cuda --out-dir outputs --print-every 1000 --lbfgs-steps 500
```

Train the data-assisted hybrid PINN for the same case:

```bash
python scripts/train_hybrid_pinn_step.py --epochs 6000 --collocation 1536 --data-batch 768 --data-weight 800 --device cuda --out-dir outputs --print-every 500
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

### Coolant Step: `T_c = 290 K -> 305 K at 2 min`

A separate coolant-step case was simulated with deterministic RK4. The reactor
starts at the stable steady state for `T_c = 290 K`, then the cooling-water
temperature changes to `305 K` at `t = 2 min`.

Generated deterministic step-response files:

```text
outputs/tc290_to_305_step.csv
outputs/tc290_to_305_concentration.png
outputs/tc290_to_305_temperature.png
```

Initial and final RK4 values:

```text
initial C_A = 0.951941 mol/L
initial T   = 312.656209 K
final C_A   = 0.076032 mol/L
final T     = 385.206356 K
```

Concentration response:

![T_c 290 K to 305 K concentration response](outputs/tc290_to_305_concentration.png)

Reactor-temperature response:

![T_c 290 K to 305 K temperature response](outputs/tc290_to_305_temperature.png)

### PINN Result

A pure PINN was trained for the same `T_c = 290 K -> 305 K at 2 min` case. The
network predicts `C_A(t)` and `T(t)` directly, and the CSTR equations are enforced
through automatic differentiation.

Generated pure PINN files:

```text
outputs/cstr_pinn_tc290_to_305.pt
outputs/pinn_tc290_to_305_comparison.csv
outputs/pinn_vs_reference_concentration.png
outputs/pinn_vs_reference_temperature.png
```

Pure PINN error compared with RK4:

```text
rmse_C_A = 4.237170e-01 mol/L
rmse_T   = 3.660717e+01 K
mae_C_A  = 3.069607e-01 mol/L
mae_T    = 2.472009e+01 K
```

Final state comparison:

```text
RK4 final C_A  = 0.076032 mol/L
RK4 final T    = 385.206356 K
PINN final C_A = 0.664562 mol/L
PINN final T   = 345.559387 K
```

The pure PINN result is not accurate enough for this case. Although the physics
residual becomes small, the model misses the sharp nonlinear thermal response.

Pure PINN concentration comparison:

![Pure PINN concentration comparison](outputs/pinn_vs_reference_concentration.png)

Pure PINN reactor-temperature comparison:

![Pure PINN temperature comparison](outputs/pinn_vs_reference_temperature.png)

### Hybrid PINN Result

The hybrid PINN uses the same physics-residual loss as the pure PINN, but also
adds supervised RK4 trajectory samples. This data-assisted PINN is much more
accurate for the stiff coolant-step response.

Generated hybrid PINN files:

```text
outputs/cstr_hybrid_pinn_tc290_to_305.pt
outputs/hybrid_pinn_tc290_to_305_comparison.csv
outputs/hybrid_pinn_vs_rk4_concentration.png
outputs/hybrid_pinn_vs_rk4_temperature.png
```

Hybrid PINN error compared with RK4:

```text
rmse_C_A = 2.283563e-02 mol/L
rmse_T   = 4.565760e+00 K
mae_C_A  = 1.173540e-02 mol/L
mae_T    = 2.157848e+00 K
```

Final state comparison:

```text
RK4 final C_A          = 0.076032 mol/L
RK4 final T            = 385.206356 K
Hybrid PINN final C_A  = 0.078666 mol/L
Hybrid PINN final T    = 387.900330 K
```

The hybrid PINN reduced the temperature RMSE from about `36.6 K` for the pure
PINN to about `4.57 K`, and it closely matched the final concentration.

Hybrid PINN concentration comparison:

![Hybrid PINN concentration comparison](outputs/hybrid_pinn_vs_rk4_concentration.png)

Hybrid PINN reactor-temperature comparison:

![Hybrid PINN temperature comparison](outputs/hybrid_pinn_vs_rk4_temperature.png)
