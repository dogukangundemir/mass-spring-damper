"""Classical 4th-order Runge-Kutta (RK4) solver for the mass-spring-damper ODE."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from msd.config import ForceConfig, SimulationConfig


@dataclass(frozen=True)
class SimulationResult:
    """Time series produced by the mass-spring-damper simulation."""

    t: np.ndarray
    x: np.ndarray
    v: np.ndarray
    energy: np.ndarray


def evaluate_force(t: float, force: ForceConfig) -> float:
    """Evaluate the external force F(t) at time t."""
    if force.type == "none":
        return 0.0
    if force.type == "constant":
        return force.value
    if force.type == "sine":
        return force.amplitude * math.sin(2.0 * math.pi * force.frequency * t)
    raise ValueError(f"Unsupported force type: {force.type!r}")


def _derivatives(t: float, x: float, v: float, config: SimulationConfig) -> tuple[float, float]:
    """Return (dx/dt, dv/dt) for m*x'' + c*x' + k*x = F(t)."""
    f_ext = evaluate_force(t, config.force)
    dv_dt = (f_ext - config.c * v - config.k * x) / config.m
    return v, dv_dt


def rk4_step(
    t: float,
    x: float,
    v: float,
    h: float,
    config: SimulationConfig,
) -> tuple[float, float]:
    """Advance state (x, v) from t to t + h using classical 4th-order Runge-Kutta."""
    half_h = 0.5 * h
    t_mid = t + half_h
    t_next = t + h

    k1_x, k1_v = _derivatives(t, x, v, config)
    k2_x, k2_v = _derivatives(t_mid, x + half_h * k1_x, v + half_h * k1_v, config)
    k3_x, k3_v = _derivatives(t_mid, x + half_h * k2_x, v + half_h * k2_v, config)
    k4_x, k4_v = _derivatives(t_next, x + h * k3_x, v + h * k3_v, config)

    x_next = x + (h / 6.0) * (k1_x + 2.0 * k2_x + 2.0 * k3_x + k4_x)
    v_next = v + (h / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
    return x_next, v_next


def _build_time_grid(t_end: float, dt: float) -> np.ndarray:
    """Construct a monotonically increasing time grid from 0 to t_end."""
    n_full_steps = int(math.floor(t_end / dt))
    if math.isclose((n_full_steps + 1) * dt, t_end, rel_tol=1e-12, abs_tol=1e-12):
        n_full_steps += 1

    times = [i * dt for i in range(n_full_steps + 1)]
    if times[-1] < t_end and not math.isclose(times[-1], t_end, rel_tol=1e-12, abs_tol=1e-12):
        times.append(t_end)
    else:
        times[-1] = t_end

    return np.asarray(times, dtype=np.float64)


def simulate(config: SimulationConfig) -> SimulationResult:
    """Integrate the mass-spring-damper system over [0, t_end] with RK4."""
    t = _build_time_grid(config.t_end, config.dt)
    x = np.empty_like(t)
    v = np.empty_like(t)

    x[0] = config.x0
    v[0] = config.v0

    for i in range(len(t) - 1):
        h = float(t[i + 1] - t[i])
        x[i + 1], v[i + 1] = rk4_step(float(t[i]), float(x[i]), float(v[i]), h, config)

    energy = 0.5 * config.m * (v**2) + 0.5 * config.k * (x**2)
    return SimulationResult(t=t, x=x, v=v, energy=energy)
