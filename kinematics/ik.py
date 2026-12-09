"""Numerical inverse kinematics with Damped Least Squares (Levenberg–Marquardt).

Repeat:
    e  = 6D error between target and current pose (position + rotation)
    dq = J^T (J J^T + lambda^2 I)^-1 e        <- damped pseudo-inverse
    q  = q + dq
until the error is tiny. The damping lambda keeps steps bounded near
singularities, where the plain pseudo-inverse J^+ would blow up.
"""
from __future__ import annotations

import numpy as np


def rotation_error(R_target, R_current):
    """Axis-angle vector that rotates R_current onto R_target (in base frame)."""
    R_err = R_target @ R_current.T
    cos_angle = np.clip((np.trace(R_err) - 1) / 2, -1.0, 1.0)
    angle = np.arccos(cos_angle)
    if angle < 1e-9:
        return np.zeros(3)
    if np.pi - angle < 1e-6:
        # Near 180° the formula below divides by sin(angle) ~ 0. Instead use
        # R = 2 a a^T - I  =>  a a^T = (R + I) / 2, and read the axis off a column.
        M = (R_err + np.eye(3)) / 2
        k = int(np.argmax(np.diag(M)))
        axis = M[:, k] / np.sqrt(M[k, k])
        return angle * axis / np.linalg.norm(axis)
    axis = np.array([R_err[2, 1] - R_err[1, 2], R_err[0, 2] - R_err[2, 0],
                     R_err[1, 0] - R_err[0, 1]]) / (2 * np.sin(angle))
    return angle * axis


def pose_error(T_target, T_current):
    return np.concatenate([T_target[:3, 3] - T_current[:3, 3],
                           rotation_error(T_target[:3, :3], T_current[:3, :3])])


def ik_dls(arm, T_target, q0, damping=0.05, max_iter=300, tol=1e-6, max_step=0.3):
    """Returns (q, success, iterations).

    Adaptive damping (the Levenberg–Marquardt idea): if a step reduced the error,
    accept it and trust the linear model more (smaller damping, closer to Gauss–Newton,
    fast convergence). If it made things worse, reject it and damp more (smaller,
    safer, gradient-descent-like steps).
    """
    q = np.array(q0, dtype=float)
    e = pose_error(T_target, arm.fk(q))
    lam = damping
    for it in range(max_iter):
        err = np.linalg.norm(e)
        if err < tol:
            return q, True, it
        J = arm.jacobian(q)
        dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(J.shape[0]), e)
        # Limit the step size: the linearisation is only valid for small moves.
        norm = np.linalg.norm(dq)
        if norm > max_step:
            dq *= max_step / norm
        q_new = np.clip(q + dq, arm.q_min, arm.q_max)
        e_new = pose_error(T_target, arm.fk(q_new))
        if np.linalg.norm(e_new) < err:
            q, e, lam = q_new, e_new, max(lam * 0.5, 1e-4)
        else:
            lam = min(lam * 4.0, 10.0)
    return q, False, max_iter


def ik_with_restarts(arm, T_target, q0, restarts=10, seed=0, **kw):
    """Numerical IK can get stuck in a local minimum. Retry from random seeds."""
    rng = np.random.default_rng(seed)
    q, ok, it = ik_dls(arm, T_target, q0, **kw)
    total = it
    for _ in range(restarts):
        if ok:
            break
        q, ok, it = ik_dls(arm, T_target, rng.uniform(-np.pi, np.pi, arm.n), **kw)
        total += it
    return q, ok, total
