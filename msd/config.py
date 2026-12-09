"""Configuration loading and validation using Python's standard tomllib."""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

ForceType = Literal["none", "constant", "sine"]


class ConfigError(ValueError):
    """Raised when the simulation configuration is missing or invalid."""


@dataclass(frozen=True)
class ForceConfig:
    """External forcing configuration F(t)."""

    type: ForceType = "none"
    value: float = 0.0
    amplitude: float = 0.0
    frequency: float = 0.0


@dataclass(frozen=True)
class SimulationConfig:
    """Validated parameters for a mass-spring-damper simulation."""

    m: float
    c: float
    k: float
    x0: float
    v0: float
    t_end: float
    dt: float
    force: ForceConfig = field(default_factory=ForceConfig)

    def __post_init__(self) -> None:
        validate_config(self)


def _check_finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"Parameter '{name}' must be a real number, got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result):
        raise ConfigError(f"Parameter '{name}' must be finite, got {value}.")
    return result


def _get_table(data: dict[str, Any], name: str, required: bool = True) -> dict[str, Any]:
    if name not in data:
        if required:
            raise ConfigError(f"Missing required TOML section '[{name}]'.")
        return {}
    table = data[name]
    if not isinstance(table, dict):
        raise ConfigError(f"Section '[{name}]' must be a TOML table.")
    return table


def _get_number(table: dict[str, Any], key: str, section: str) -> float:
    if key not in table:
        raise ConfigError(f"Missing required parameter '{section}.{key}'.")
    return _check_finite_number(table[key], f"{section}.{key}")


def validate_config(config: SimulationConfig) -> None:
    """Validate physical, numerical, and forcing parameters."""
    m = _check_finite_number(config.m, "system.m")
    c = _check_finite_number(config.c, "system.c")
    k = _check_finite_number(config.k, "system.k")
    _check_finite_number(config.x0, "initial.x0")
    _check_finite_number(config.v0, "initial.v0")
    t_end = _check_finite_number(config.t_end, "simulation.t_end")
    dt = _check_finite_number(config.dt, "simulation.dt")

    if m <= 0.0:
        raise ConfigError(f"Mass 'm' must be strictly positive (> 0), got {m}.")
    if c < 0.0:
        raise ConfigError(f"Damping 'c' must be non-negative (>= 0), got {c}.")
    if k < 0.0:
        raise ConfigError(f"Stiffness 'k' must be non-negative (>= 0), got {k}.")
    if t_end <= 0.0:
        raise ConfigError(f"End time 't_end' must be strictly positive (> 0), got {t_end}.")
    if dt <= 0.0:
        raise ConfigError(f"Time step 'dt' must be strictly positive (> 0), got {dt}.")

    force = config.force
    if force.type not in ("none", "constant", "sine"):
        raise ConfigError(
            f"External force 'force.type' must be one of 'none', 'constant', or 'sine', "
            f"got {force.type!r}."
        )
    if force.type == "constant":
        _check_finite_number(force.value, "force.value")
    elif force.type == "sine":
        _check_finite_number(force.amplitude, "force.amplitude")
        frequency = _check_finite_number(force.frequency, "force.frequency")
        if frequency < 0.0:
            raise ConfigError(
                f"Sine force 'force.frequency' must be non-negative (>= 0), got {frequency}."
            )


def _parse_force(table: dict[str, Any]) -> ForceConfig:
    if not table:
        return ForceConfig(type="none")

    raw_type = table.get("type", "none")
    if not isinstance(raw_type, str):
        raise ConfigError(f"Parameter 'force.type' must be a string, got {type(raw_type).__name__}.")

    force_type = raw_type.strip().lower()
    if force_type == "none":
        return ForceConfig(type="none")
    if force_type == "constant":
        if "value" in table:
            value = _check_finite_number(table["value"], "force.value")
        elif "amplitude" in table:
            value = _check_finite_number(table["amplitude"], "force.amplitude")
        else:
            raise ConfigError("Constant force requires 'force.value' (or 'force.amplitude').")
        return ForceConfig(type="constant", value=value)
    if force_type == "sine":
        amplitude = _get_number(table, "amplitude", "force")
        frequency = _get_number(table, "frequency", "force")
        return ForceConfig(type="sine", amplitude=amplitude, frequency=frequency)

    raise ConfigError(
        f"External force 'force.type' must be one of 'none', 'constant', or 'sine', "
        f"got {raw_type!r}."
    )


def load_config(path: str | Path) -> SimulationConfig:
    """Load and validate a SimulationConfig from a TOML file."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Input configuration file not found: {config_path}")

    try:
        with config_path.open("rb") as fh:
            raw = tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Failed to parse TOML file '{config_path}': {exc}") from exc

    system = _get_table(raw, "system", required=True)
    initial = _get_table(raw, "initial", required=True)
    simulation = _get_table(raw, "simulation", required=True)
    force_table = _get_table(raw, "force", required=False)

    return SimulationConfig(
        m=_get_number(system, "m", "system"),
        c=_get_number(system, "c", "system"),
        k=_get_number(system, "k", "system"),
        x0=_get_number(initial, "x0", "initial"),
        v0=_get_number(initial, "v0", "initial"),
        t_end=_get_number(simulation, "t_end", "simulation"),
        dt=_get_number(simulation, "dt", "simulation"),
        force=_parse_force(force_table),
    )
