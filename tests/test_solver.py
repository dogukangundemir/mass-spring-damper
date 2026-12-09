"""Pytest test suite for the mass-spring-damper solver, config validation, and CLI."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest

from msd.__main__ import main
from msd.config import ConfigError, ForceConfig, SimulationConfig, load_config
from msd.solver import simulate


def test_undamped_free_vibration_exact_solution() -> None:
    """Compare undamped free vibration against exact x(t) = x0 * cos(sqrt(k/m) * t)."""
    config = SimulationConfig(
        m=2.0,
        c=0.0,
        k=8.0,
        x0=1.5,
        v0=0.0,
        t_end=10.0,
        dt=0.01,
    )
    result = simulate(config)

    omega = math.sqrt(config.k / config.m)
    x_exact = config.x0 * np.cos(omega * result.t)
    v_exact = -config.x0 * omega * np.sin(omega * result.t)
    e_exact = 0.5 * config.k * (config.x0**2)

    assert np.allclose(result.x, x_exact, atol=1e-5, rtol=1e-5)
    assert np.allclose(result.v, v_exact, atol=1e-5, rtol=1e-5)
    assert np.allclose(result.energy, e_exact, atol=1e-5, rtol=1e-5)


def test_underdamped_free_vibration_and_energy_decay() -> None:
    """Compare damped free vibration against the analytical underdamped solution."""
    config = SimulationConfig(
        m=1.0,
        c=0.4,
        k=4.0,
        x0=1.0,
        v0=0.0,
        t_end=10.0,
        dt=0.01,
    )
    result = simulate(config)

    omega0 = math.sqrt(config.k / config.m)
    zeta = config.c / (2.0 * math.sqrt(config.k * config.m))
    omega_d = omega0 * math.sqrt(1.0 - zeta**2)
    x_exact = (
        config.x0
        * np.exp(-zeta * omega0 * result.t)
        * (np.cos(omega_d * result.t) + (zeta * omega0 / omega_d) * np.sin(omega_d * result.t))
    )

    assert np.allclose(result.x, x_exact, atol=1e-5, rtol=1e-5)
    assert np.all(np.diff(result.energy) <= 1e-12)
    assert result.energy[-1] < result.energy[0]


def test_constant_force_static_equilibrium() -> None:
    """A damped oscillator under constant force F0 settles to x = F0 / k."""
    f0 = 10.0
    config = SimulationConfig(
        m=1.0,
        c=2.0,
        k=5.0,
        x0=0.0,
        v0=0.0,
        t_end=20.0,
        dt=0.01,
        force=ForceConfig(type="constant", value=f0),
    )
    result = simulate(config)

    assert math.isclose(float(result.x[-1]), f0 / config.k, abs_tol=1e-5)
    assert math.isclose(float(result.v[-1]), 0.0, abs_tol=1e-5)


def test_sine_force_steady_state_amplitude() -> None:
    """A damped oscillator driven by F0*sin(2*pi*f*t) reaches the analytical steady-state amplitude."""
    f0 = 2.0
    freq = 0.5
    config = SimulationConfig(
        m=1.0,
        c=1.0,
        k=4.0,
        x0=0.0,
        v0=0.0,
        t_end=30.0,
        dt=0.005,
        force=ForceConfig(type="sine", amplitude=f0, frequency=freq),
    )
    result = simulate(config)

    omega = 2.0 * math.pi * freq
    expected_amp = f0 / math.sqrt((config.k - config.m * omega**2) ** 2 + (config.c * omega) ** 2)
    steady_mask = result.t >= 20.0
    observed_amp = float(np.max(np.abs(result.x[steady_mask])))

    assert math.isclose(observed_amp, expected_amp, rel_tol=1e-3)


@pytest.mark.parametrize(
    ("overrides", "expected_message"),
    [
        ({"m": 0.0}, "Mass 'm' must be strictly positive"),
        ({"m": -1.0}, "Mass 'm' must be strictly positive"),
        ({"dt": 0.0}, "Time step 'dt' must be strictly positive"),
        ({"dt": -0.01}, "Time step 'dt' must be strictly positive"),
        ({"c": -0.1}, "Damping 'c' must be non-negative"),
        ({"k": -5.0}, "Stiffness 'k' must be non-negative"),
        ({"t_end": 0.0}, "End time 't_end' must be strictly positive"),
    ],
)
def test_invalid_parameters_raise_clear_errors(
    overrides: dict[str, float],
    expected_message: str,
) -> None:
    """Invalid physical or time-stepping parameters raise ConfigError with a clear message."""
    params: dict[str, float] = {
        "m": 1.0,
        "c": 0.1,
        "k": 10.0,
        "x0": 1.0,
        "v0": 0.0,
        "t_end": 5.0,
        "dt": 0.01,
    }
    params.update(overrides)

    with pytest.raises(ConfigError, match=expected_message):
        SimulationConfig(**params)


def test_load_config_and_cli_outputs(tmp_path: Path) -> None:
    """End-to-end test: parse TOML without optional [force] and write CSV and PNG outputs."""
    input_toml = tmp_path / "input.toml"
    input_toml.write_text(
        """
[system]
m = 1.0
c = 0.0
k = 4.0

[initial]
x0 = 1.0
v0 = 0.0

[simulation]
t_end = 1.0
dt = 0.1
""".strip(),
        encoding="utf-8",
    )

    config = load_config(input_toml)
    assert config.force.type == "none"

    output_dir = tmp_path / "out"
    exit_code = main([str(input_toml), "--output-dir", str(output_dir)])
    assert exit_code == 0

    csv_path = output_dir / "results.csv"
    png_path = output_dir / "results.png"
    assert csv_path.is_file()
    assert png_path.is_file()

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["t", "x", "v", "energy"]
    assert len(rows) == 12  # header + 11 time points (0.0, 0.1, ..., 1.0)

    png_header = png_path.read_bytes()[:8]
    assert png_header == b"\x89PNG\r\n\x1a\n"


def test_sine_forced_damped_rk4_fourth_order_convergence() -> None:
    """Step-halving on a sine-forced damped system exhibits 4th-order RK4 convergence."""
    force = ForceConfig(type="sine", amplitude=1.5, frequency=0.4)
    common = dict(m=1.0, c=0.5, k=4.0, x0=0.5, v0=-0.2, t_end=4.0, force=force)

    res_coarse = simulate(SimulationConfig(**common, dt=0.03125))
    res_mid = simulate(SimulationConfig(**common, dt=0.015625))
    res_fine = simulate(SimulationConfig(**common, dt=0.0078125))

    assert np.array_equal(res_mid.t[::2], res_coarse.t)
    assert np.array_equal(res_fine.t[::4], res_coarse.t)

    err_coarse = float(np.max(np.abs(res_coarse.x - res_mid.x[::2])))
    err_fine = float(np.max(np.abs(res_mid.x[::2] - res_fine.x[::4])))

    assert err_coarse / err_fine > 15.0


def test_undamped_free_vibration_nonzero_initial_velocity() -> None:
    """Compare undamped free vibration with v0 != 0 against its exact analytical solution."""
    config = SimulationConfig(
        m=1.0,
        c=0.0,
        k=9.0,
        x0=0.5,
        v0=3.0,
        t_end=5.0,
        dt=0.005,
    )
    result = simulate(config)

    omega = math.sqrt(config.k / config.m)
    x_exact = config.x0 * np.cos(omega * result.t) + (config.v0 / omega) * np.sin(omega * result.t)
    v_exact = -config.x0 * omega * np.sin(omega * result.t) + config.v0 * np.cos(omega * result.t)

    assert np.allclose(result.x, x_exact, atol=1e-5, rtol=1e-5)
    assert np.allclose(result.v, v_exact, atol=1e-5, rtol=1e-5)


def test_critically_damped_free_vibration_exact_solution() -> None:
    """Compare critically damped free vibration (zeta = 1) against its analytical solution."""
    config = SimulationConfig(
        m=1.0,
        c=4.0,
        k=4.0,
        x0=1.0,
        v0=2.0,
        t_end=5.0,
        dt=0.005,
    )
    result = simulate(config)

    omega0 = math.sqrt(config.k / config.m)
    a = config.x0
    b = config.v0 + omega0 * config.x0
    exp_term = np.exp(-omega0 * result.t)
    x_exact = (a + b * result.t) * exp_term
    v_exact = (b - omega0 * (a + b * result.t)) * exp_term

    assert np.allclose(result.x, x_exact, atol=1e-5, rtol=1e-5)
    assert np.allclose(result.v, v_exact, atol=1e-5, rtol=1e-5)


def test_overdamped_free_vibration_exact_solution() -> None:
    """Compare overdamped free vibration (zeta > 1) against its analytical solution."""
    config = SimulationConfig(
        m=1.0,
        c=5.0,
        k=4.0,
        x0=1.0,
        v0=-0.5,
        t_end=5.0,
        dt=0.005,
    )
    result = simulate(config)

    disc = math.sqrt(config.c**2 - 4.0 * config.m * config.k)
    r1 = (-config.c + disc) / (2.0 * config.m)
    r2 = (-config.c - disc) / (2.0 * config.m)
    c1 = (config.v0 - r2 * config.x0) / (r1 - r2)
    c2 = config.x0 - c1

    x_exact = c1 * np.exp(r1 * result.t) + c2 * np.exp(r2 * result.t)
    v_exact = c1 * r1 * np.exp(r1 * result.t) + c2 * r2 * np.exp(r2 * result.t)

    assert np.allclose(result.x, x_exact, atol=1e-5, rtol=1e-5)
    assert np.allclose(result.v, v_exact, atol=1e-5, rtol=1e-5)


def test_time_grid_non_divisible_and_float_endpoint() -> None:
    """Time grid ends cleanly at t_end for float-rounding (0.3/0.1) and non-divisible (0.25/0.1) cases."""
    cfg_three_tenths = SimulationConfig(
        m=1.0, c=0.0, k=1.0, x0=1.0, v0=0.0, t_end=0.3, dt=0.1
    )
    res_three_tenths = simulate(cfg_three_tenths)
    assert len(res_three_tenths.t) == 4
    assert res_three_tenths.t[0] == 0.0
    assert res_three_tenths.t[-1] == 0.3
    assert np.all(np.diff(res_three_tenths.t) > 0.0)

    cfg_nondiv = SimulationConfig(
        m=1.0, c=0.0, k=1.0, x0=1.0, v0=0.0, t_end=0.25, dt=0.1
    )
    res_nondiv = simulate(cfg_nondiv)
    assert len(res_nondiv.t) == 4
    assert res_nondiv.t[0] == 0.0
    assert res_nondiv.t[-1] == 0.25
    assert np.allclose(res_nondiv.t, [0.0, 0.1, 0.2, 0.25])
    assert np.all(np.diff(res_nondiv.t) > 0.0)


@pytest.mark.parametrize(
    ("toml_text", "expected_match"),
    [
        (
            """
[system]
m = 1.0
c = 0.0
k = 4.0
extra_key = 123.0

[initial]
x0 = 1.0
v0 = 0.0

[simulation]
t_end = 1.0
dt = 0.1
""",
            "extra_key",
        ),
        (
            """
[system]
m = 1.0
c = 0.0
k = 4.0

[initial]
x0 = 1.0
v0 = 0.0

[simulation]
t_end = 1.0
dt = 0.1

[bogus]
foo = 1
""",
            "bogus",
        ),
        (
            """
[system]
m = 1.0
c = 0.0
k = 4.0

[initial]
x0 = 1.0
v0 = 0.0

[simulation]
t_end = 1.0
dt = 0.1

[force]
value = 2.0
""",
            "type",
        ),
        (
            """
[system]
m = 1.0
c = 0.0
k = 4.0

[initial]
x0 = 1.0
v0 = 0.0

[simulation]
t_end = 1.0
dt = 0.1

[force]
type = "constant"
amplitude = 5.0
""",
            "amplitude",
        ),
        (
            """
[system]
m = 1.0
c = 0.0
k = 4.0

[initial]
x0 = 1.0
v0 = 0.0

[simulation]
t_end = 1.0
dt = 0.1

[force]
type = "sine"
amplitude = 1.0
frequency = -0.5
""",
            "frequency",
        ),
    ],
)
def test_load_config_rejects_invalid_schema_and_force_values(
    tmp_path: Path,
    toml_text: str,
    expected_match: str,
) -> None:
    """Unknown keys/sections, missing force.type, constant amplitude alias, and negative frequency fail."""
    config_file = tmp_path / "invalid.toml"
    config_file.write_text(toml_text.strip(), encoding="utf-8")

    with pytest.raises(ConfigError, match=expected_match):
        load_config(config_file)


def test_cli_bad_config_returns_exit_code_1_and_stderr(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A bad TOML config causes the CLI to return exit code 1 with an error message on stderr."""
    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text(
        """
[system]
m = -1.0
c = 0.0
k = 4.0

[initial]
x0 = 1.0
v0 = 0.0

[simulation]
t_end = 1.0
dt = 0.1
""".strip(),
        encoding="utf-8",
    )

    exit_code = main([str(bad_toml), "--output-dir", str(tmp_path / "out")])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "Error:" in captured.err
    assert captured.out == ""


def test_numerical_divergence_raises_floating_point_error() -> None:
    """A stiff system with a grossly unstable time step raises FloatingPointError."""
    config = SimulationConfig(
        m=1.0,
        c=0.0,
        k=1e12,
        x0=1.0,
        v0=0.0,
        t_end=100.0,
        dt=1.0,
    )

    with pytest.raises(FloatingPointError, match="Numerical divergence"):
        simulate(config)


def test_energy_overflow_raises_floating_point_error() -> None:
    """Large finite position or velocity overflowing the energy computation raises FloatingPointError."""
    config = SimulationConfig(
        m=1.0,
        c=0.0,
        k=1.0,
        x0=1e200,
        v0=0.0,
        t_end=0.03,
        dt=0.01,
    )

    with pytest.raises(FloatingPointError, match="Energy overflow"):
        simulate(config)
