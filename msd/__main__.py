"""Command-line entry point for `python -m msd`."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from msd.config import ConfigError, load_config
from msd.output import write_outputs
from msd.solver import simulate


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m msd",
        description="Simulate a mass-spring-damper system (m*x'' + c*x' + k*x = F(t)) using RK4.",
    )
    parser.add_argument(
        "input_file",
        type=Path,
        help="Path to the TOML input file (e.g., input.toml).",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        default=Path("output"),
        help="Directory where results.csv and results.png will be written (default: output).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the mass-spring-damper CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = load_config(args.input_file)
        result = simulate(config)
        csv_path, plot_path = write_outputs(result, args.output_dir)
    except (FileNotFoundError, ConfigError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote CSV results to {csv_path}")
    print(f"Wrote plot to {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
