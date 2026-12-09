"""Configuration loading and validation using Python's standard tomllib."""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

ForceType = Literal["none", "constant", "sine"]

_ALLOWED_SECTIONS = frozenset({"system", "initial", "simulation", "force"})
_ALLOWED_SYSTEM_KEYS = frozenset({"m", "c", "k"})
_ALLOWED_INITIAL_KEYS = frozenset({"x0", "v0"})
_ALLOWED_SIMULATION_KEYS = frozenset({"t_end", "dt"})
_ALLOWED_FORCE_KEYS: dict[str, frozenset[str]] = {
    "none": frozenset({"type"}),
    "constant": frozenset({"type", "value"}),
    "sine": frozenset({"type", "amplitude", "frequency"}),
}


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


def _reject_unknown_keys(table: dict[str, Any], allowed: frozenset[str], section: str) -> None:
    unknown = sorted(set(table) - allowed)
    if unknown:
        names = ", ".join(repr(key) for key in unknown)
        raise ConfigError(f"Unknown key(s) in section '[{section}]': {names}.")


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

    if "type" not in table:
        raise ConfigError("Non-empty '[force]' section must specify 'force.type'.")

    raw_type = table["type"]
    if not isinstance(raw_type, str):
        raise ConfigError(f"Parameter 'force.type' must be a string, got {type(raw_type).__name__}.")

    force_type = raw_type.strip().lower()
    if force_type not in _ALLOWED_FORCE_KEYS:
        raise ConfigError(
            f"External force 'force.type' must be one of 'none', 'constant', or 'sine', "
            f"got {raw_type!r}."
        )

    _reject_unknown_keys(table, _ALLOWED_FORCE_KEYS[force_type], "force")

    if force_type == "none":
        return ForceConfig(type="none")
    if force_type == "constant":
        value = _get_number(table, "value", "force")
        return ForceConfig(type="constant", value=value)

    amplitude = _get_number(table, "amplitude", "force")
    frequency = _get_number(table, "frequency", "force")
    return ForceConfig(type="sine", amplitude=amplitude, frequency=frequency)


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

    unknown_sections = sorted(set(raw) - _ALLOWED_SECTIONS)
    if unknown_sections:
        names = ", ".join(repr(section) for section in unknown_sections)
        raise ConfigError(f"Unknown top-level TOML section(s): {names}.")

    system = _get_table(raw, "system", required=True)
    initial = _get_table(raw, "initial", required=True)
    simulation = _get_table(raw, "simulation", required=True)
    force_table = _get_table(raw, "force", required=False)

    _reject_unknown_keys(system, _ALLOWED_SYSTEM_KEYS, "system")
    _reject_unknown_keys(initial, _ALLOWED_INITIAL_KEYS, "initial")
    _reject_unknown_keys(simulation, _ALLOWED_SIMULATION_KEYS, "simulation")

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
