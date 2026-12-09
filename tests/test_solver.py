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
