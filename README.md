# Mass-Spring-Damper Simulator (`msd`)

Python 3.12 application that integrates the mass-spring-damper equation

$$m x'' + c x' + k x = F(t)$$

using a hand-written classical 4th-order Runge-Kutta (RK4) scheme. Configuration is parsed with Python's built-in [`tomllib`](https://docs.python.org/3.12/library/tomllib.html) module.

## Project Layout

