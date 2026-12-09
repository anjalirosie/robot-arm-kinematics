"""Spatial serial arms described with standard Denavit–Hartenberg (DH) parameters.

Each joint i contributes one 4x4 homogeneous transform
    T_i = Rot_z(theta_i) · Trans_z(d_i) · Trans_x(a_i) · Rot_x(alpha_i)
and the end-effector pose is the product T_1 · T_2 · ... · T_n.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def dh_transform(theta, d, a, alpha):
    ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
    return np.array([[ct, -st * ca,  st * sa, a * ct],
                     [st,  ct * ca, -ct * sa, a * st],
                     [0.0,      sa,       ca,      d],
                     [0.0,     0.0,      0.0,    1.0]])


@dataclass
class DHArm:
    d: np.ndarray
    a: np.ndarray
    alpha: np.ndarray
    q_min: np.ndarray
    q_max: np.ndarray
    name: str = "arm"

    @property
    def n(self):
        return len(self.d)

    def frames(self, q):
        """List of n+1 4x4 transforms: base frame, then frame after each joint."""
        T = np.eye(4)
        out = [T]
        for i in range(self.n):
            T = T @ dh_transform(q[i], self.d[i], self.a[i], self.alpha[i])
            out.append(T)
        return out

    def fk(self, q):
        return self.frames(q)[-1]

    def jacobian(self, q):
        """6xn geometric Jacobian [linear velocity; angular velocity] for revolute joints.

        Column i = [ z_i x (p_e - p_i) ; z_i ], where z_i is joint i's rotation axis
        (z axis of frame i-1) and p_i its origin, both in base coordinates.
        """
        F = self.frames(q)
        pe = F[-1][:3, 3]
        J = np.zeros((6, self.n))
        for i in range(self.n):
            z, p = F[i][:3, 2], F[i][:3, 3]
            J[:3, i] = np.cross(z, pe - p)
            J[3:, i] = z
        return J


def ur5():
    """Universal Robots UR5 standard DH parameters (from UR's published values)."""
    return DHArm(
        d=np.array([0.089159, 0.0, 0.0, 0.10915, 0.09465, 0.0823]),
        a=np.array([0.0, -0.425, -0.39225, 0.0, 0.0, 0.0]),
        alpha=np.array([np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0]),
        q_min=np.full(6, -2 * np.pi), q_max=np.full(6, 2 * np.pi), name="UR5")
