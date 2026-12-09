"""CSV and Matplotlib plot generation for simulation results."""

from __future__ import annotations

import csv
from pathlib import Path

from msd.solver import SimulationResult


def save_csv(result: SimulationResult, csv_path: str | Path) -> Path:
    """Write simulation time series (t, x, v, energy) to a CSV file."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["t", "x", "v", "energy"])
        writer.writerows(zip(result.t, result.x, result.v, result.energy, strict=True))

    return path


def save_plot(result: SimulationResult, plot_path: str | Path) -> Path:
    """Plot position x(t) and velocity v(t) over time and save as PNG."""
    from matplotlib.figure import Figure

    path = Path(plot_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(8, 6), layout="constrained")
    ax_pos, ax_vel = fig.subplots(2, 1, sharex=True)

    ax_pos.plot(result.t, result.x, color="tab:blue", linewidth=1.5)
    ax_pos.set_title("Mass-Spring-Damper System Response")
    ax_pos.set_ylabel("Position x [m]")
    ax_pos.grid(True, linestyle="--", alpha=0.5)

    ax_vel.plot(result.t, result.v, color="tab:orange", linewidth=1.5)
    ax_vel.set_xlabel("Time t [s]")
    ax_vel.set_ylabel("Velocity v [m/s]")
    ax_vel.grid(True, linestyle="--", alpha=0.5)

    fig.savefig(path, dpi=150, format="png")
    return path


def write_outputs(result: SimulationResult, output_dir: str | Path) -> tuple[Path, Path]:
    """Write results.csv and results.png into output_dir."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = save_csv(result, out_dir / "results.csv")
    plot_path = save_plot(result, out_dir / "results.png")
    return csv_path, plot_path
