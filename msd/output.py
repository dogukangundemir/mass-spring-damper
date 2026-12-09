"""CSV and Matplotlib plot generation for simulation results."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from msd.solver import SimulationResult  # noqa: E402


def save_csv(result: SimulationResult, csv_path: str | Path) -> Path:
    """Write simulation time series (t, x, v, energy) to a CSV file."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["t", "x", "v", "energy"])
        for t_i, x_i, v_i, e_i in zip(result.t, result.x, result.v, result.energy, strict=True):
            writer.writerow([float(t_i), float(x_i), float(v_i), float(e_i)])

    return path


def save_plot(result: SimulationResult, plot_path: str | Path) -> Path:
    """Plot position x(t) and velocity v(t) over time and save as PNG."""
    path = Path(plot_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_pos, ax_vel) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(8, 6),
        constrained_layout=True,
    )

    ax_pos.plot(result.t, result.x, color="tab:blue", linewidth=1.5)
    ax_pos.set_title("Mass-Spring-Damper System Response")
    ax_pos.set_ylabel("Position x [m]")
    ax_pos.grid(True, linestyle="--", alpha=0.5)

    ax_vel.plot(result.t, result.v, color="tab:orange", linewidth=1.5)
    ax_vel.set_xlabel("Time t [s]")
    ax_vel.set_ylabel("Velocity v [m/s]")
    ax_vel.grid(True, linestyle="--", alpha=0.5)

    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def write_outputs(result: SimulationResult, output_dir: str | Path) -> tuple[Path, Path]:
    """Write results.csv and results.png into output_dir."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = save_csv(result, out_dir / "results.csv")
    plot_path = save_plot(result, out_dir / "results.png")
    return csv_path, plot_path
