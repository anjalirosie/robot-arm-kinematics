"""Smooth trajectories."""
from __future__ import annotations

import numpy as np


def quintic(q0, q1, T, t):
    """Quintic (5th-order) polynomial from q0 to q1 in time T, evaluated at t.

    Starts and ends with zero velocity AND zero acceleration, so motors see no jerk
    spikes. s(tau) = 10 tau^3 - 15 tau^4 + 6 tau^5 with tau = t / T.
    Returns (position, velocity).
    """
    tau = np.clip(np.asarray(t) / T, 0.0, 1.0)
    s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
    ds = (30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4) / T
    q0, q1 = np.asarray(q0), np.asarray(q1)
    return q0 + np.multiply.outer(s, q1 - q0), np.multiply.outer(ds, q1 - q0)


def cartesian_line(p0, p1, n):
    """n evenly spaced points on the straight line from p0 to p1."""
    return np.linspace(p0, p1, n)
