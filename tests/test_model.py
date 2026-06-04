import numpy as np

from cstr_sim import CSTRInputs, CSTRState, rhs, simulate


def test_nominal_operating_point_is_near_equilibrium():
    derivative = rhs(np.array([0.87725295, 324.47544343]), CSTRInputs(1.0, 350.0, 300.0))
    assert np.allclose(derivative, np.zeros(2), atol=[2e-4, 5e-3])


def test_simulation_keeps_equilibrium_state():
    _, states = simulate(
        initial_state=CSTRState(0.87725295, 324.47544343),
        inputs=CSTRInputs(1.0, 350.0, 300.0),
        minutes=1.0,
        dt=0.01,
    )
    assert np.allclose(states[-1], states[0], atol=[2e-4, 5e-3])
