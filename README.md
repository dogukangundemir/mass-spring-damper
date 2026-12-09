# Mass-Spring-Damper Simulator (`msd`)

A Python package and CLI tool for simulating a one-dimensional mass-spring-damper system using the classical 4th-order Runge-Kutta (RK4) method. It reads system, initial, time-stepping, and optional forcing parameters from a TOML file and produces a CSV time series and a PNG response plot.

## Governing Equation

```text
m * x''(t) + c * x'(t) + k * x(t) = F(t)
```

Rewritten as a first-order system for state `(x, v)` with `v = dx/dt`:

```text
dx/dt = v
dv/dt = (F(t) - c * v - k * x) / m
```

## Input File Format (TOML)

Unknown top-level sections and unknown keys inside any section are rejected with an error.

| Section | Key | Units | Constraints | Description |
| --- | --- | --- | --- | --- |
| `[system]` | `m` | `kg` | finite, `> 0` | Mass |
| `[system]` | `c` | `N*s/m` | finite, `>= 0` | Viscous damping coefficient |
| `[system]` | `k` | `N/m` | finite, `>= 0` | Spring stiffness |
| `[initial]` | `x0` | `m` | finite | Initial position at `t = 0` |
| `[initial]` | `v0` | `m/s` | finite | Initial velocity at `t = 0` |
| `[simulation]` | `t_end` | `s` | finite, `> 0` | Simulation end time |
| `[simulation]` | `dt` | `s` | finite, `> 0` | Time step (`dt > t_end` is clamped to a single step of length `t_end`) |
| `[force]` (optional) | `type` | — | `"none"`, `"constant"`, or `"sine"` | External force type (required if `[force]` is non-empty; omit `[force]` for free vibration) |
| `[force]` (`constant`) | `value` | `N` | finite | Constant force `F(t) = value` |
| `[force]` (`sine`) | `amplitude` | `N` | finite | Sinusoidal force amplitude |
| `[force]` (`sine`) | `frequency` | `Hz` | finite, `>= 0` | Sinusoidal frequency in `F(t) = amplitude * sin(2 * pi * frequency * t)` |

Example `input.toml`:

```toml
[system]
m = 1.0
c = 0.2
k = 10.0

[initial]
x0 = 1.0
v0 = 0.0

[simulation]
t_end = 10.0
dt = 0.01

[force]
type = "sine"
amplitude = 0.5
frequency = 0.5
```

## Outputs

Outputs are written to the directory specified by `--output-dir` / `-o` (default: `output`):

- `results.csv`: header `t,x,v,energy` with columns:
  - `t` — time `[s]`
  - `x` — position `[m]`
  - `v` — velocity `[m/s]`
  - `energy` — mechanical energy `E = 1/2 * m * v^2 + 1/2 * k * x^2` `[J]`. Energy is conserved only for undamped free vibration (`c = 0`, `F(t) = 0`); it is not conserved when damping or external forcing is present.
- `results.png`: two-panel PNG plot of position `x(t)` and velocity `v(t)` over time.

## Numerical Stability Note

Explicit RK4 requires `dt` to be small compared with `1 / omega0`, where `omega0 = sqrt(k / m)`: roughly `dt * sqrt(k / m) < 2.8` for numerical stability, and much smaller (for example `dt * sqrt(k / m) <= 0.1`) for good accuracy. If the numerical solution diverges (`NaN` or `Inf`), the solver raises `FloatingPointError` and the CLI exits with status `1`.

## Local Usage

Requires Python 3.12 or newer.

```bash
pip install -r requirements.txt
python -m msd input.toml --output-dir output
```

You can also install the package directly with `pip install .`.

## Docker Usage

Build the image:

```bash
docker build -t msd .
```

Place `input.toml` inside a local `data/` directory (for example `mkdir -p data && cp input.toml data/`), then run:

```bash
docker run --rm -v "$(pwd)/data:/data" msd input.toml --output-dir output
```

On Windows (PowerShell):

```powershell
New-Item -ItemType Directory -Force data | Out-Null
Copy-Item input.toml data/
docker run --rm -v "${PWD}/data:/data" msd input.toml --output-dir output
```

The container runs with `WORKDIR /data` as a non-root user, reads `/data/input.toml`, and writes results to `data/output/results.csv` and `data/output/results.png`.

## Running Tests

```bash
pip install -r requirements-dev.txt
pytest
```
