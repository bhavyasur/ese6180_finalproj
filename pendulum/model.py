"""
Controlled inverted pendulum built on the repo's original pendulum model.

The original model (pendulum/diff_angles.py, from thecodebeatz/pendulum-simulation)
is the unforced, frictionless pendulum measured from the HANGING position:

    theta_down'' = -(g/L) sin(theta_down)          -> dy2dt(t, y, L)

For the Koopman / SafEDMD experiments we need the UPRIGHT equilibrium as the origin,
plus damping and a torque input u at the pivot (control-affine, as in Eq. (1) of the report).
Measuring the angle from upright, theta_down = theta + pi, so

    theta'' = dy2dt(t, [theta + pi, omega], L)[1]  - b*omega + u / (m L^2)
            = (g/L) sin(theta) - b*omega + u / (m L^2)

We call dy2dt directly so the gravity term comes from the original file.
"""
import numpy as np

from pendulum.diff_angles import dy2dt, g, L

M = 1.0     # pendulum mass [kg]
B = 0.1     # viscous damping coefficient [1/s]


def f_upright(x, u, L=L, m=M, b=B):
    """Continuous-time dynamics x_dot = f(x) + g(x) u for x = [theta, omega], theta from upright.

    Works on a single state (shape (2,)) or a batch of states (shape (n, 2)).
    """
    theta, omega = x[..., 0], x[..., 1]
    _, gravity = dy2dt(0.0, (theta + np.pi, omega), L)   # original model, shifted to upright
    return np.stack([omega, gravity - b * omega + u / (m * L**2)], axis=-1)


__all__ = ["f_upright", "g", "L", "M", "B"]
