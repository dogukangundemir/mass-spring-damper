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
    """Construct a strictly increasing time grid from 0 to t_end.

    If ``dt > t_end``, the grid is clamped to a single step of length ``t_end``.
    """
    ratio = t_end / dt
    if not math.isfinite(ratio):
        raise OverflowError(
            f"Time grid ratio t_end / dt is not finite (t_end={t_end}, dt={dt})."
        )

    tol = min(1e-12 * t_end, 0.5 * dt)
    if dt >= t_end - tol:
        return np.array([0.0, t_end], dtype=np.float64)

    n_full = int(math.floor(ratio))
    while n_full > 0 and n_full * dt >= t_end - tol:
        n_full -= 1
    while (n_full + 1) * dt < t_end - tol:
        n_full += 1

    t = np.empty(n_full + 2, dtype=np.float64)
    t[:-1] = np.arange(n_full + 1, dtype=np.float64) * dt
    t[-1] = t_end
    return t


def simulate(config: SimulationConfig) -> SimulationResult:
    """Integrate the mass-spring-damper system over [0, t_end] with RK4.

    If ``config.dt > config.t_end``, the time grid is clamped to a single step
    of length ``config.t_end``.
    """
    t = _build_time_grid(config.t_end, config.dt)
    x = np.empty_like(t)
    v = np.empty_like(t)

    x[0] = config.x0
    v[0] = config.v0

    for i in range(len(t) - 1):
        h = float(t[i + 1] - t[i])
        x_next, v_next = rk4_step(float(t[i]), float(x[i]), float(v[i]), h, config)
        if not (math.isfinite(x_next) and math.isfinite(v_next)):
            raise FloatingPointError(
                f"Numerical divergence at t={float(t[i + 1]):.6g}; reduce dt."
            )
        x[i + 1] = x_next
        v[i + 1] = v_next

    try:
        with np.errstate(over="raise", invalid="raise"):
            energy = 0.5 * config.m * (v**2) + 0.5 * config.k * (x**2)
    except FloatingPointError as exc:
        raise FloatingPointError(
            "Energy overflow: position or velocity too large; check the input values."
        ) from exc
    return SimulationResult(t=t, x=x, v=v, energy=energy)
