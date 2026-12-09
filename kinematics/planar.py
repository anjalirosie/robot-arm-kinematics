"""A planar arm with N revolute joints. Small enough to do everything by hand.

Joint angles q = [q1, ..., qN] are relative: each link's angle is the sum of the
joint angles before it.
"""
from __future__ import annotations

import numpy as np


class PlanarArm:
    def __init__(self, lengths=(1.0, 0.8, 0.5)):
        self.L = np.asarray(lengths, dtype=float)
        self.n = len(self.L)

    def joint_positions(self, q):
        """(N+1, 2) positions of base, each joint, and the end effector."""
        phi = np.cumsum(q)                       # absolute angle of each link
        steps = np.column_stack([self.L * np.cos(phi), self.L * np.sin(phi)])
        return np.vstack([[0.0, 0.0], np.cumsum(steps, axis=0)])

    def fk(self, q):
        """End-effector pose [x, y, phi] where phi is the tool's angle."""
        p = self.joint_positions(q)[-1]
        return np.array([p[0], p[1], np.sum(q)])

    def jacobian(self, q):
        """3xN Jacobian: how [x, y, phi] changes per unit change of each joint.

        Column i: joint i rotates everything after it about joint i's position, so
        d(position)/dq_i = z x (p_end - p_i) = [-(y_end - y_i), x_end - x_i], dphi/dq_i = 1.
        """
        p = self.joint_positions(q)
        end = p[-1]
        J = np.zeros((3, self.n))
        for i in range(self.n):
            r = end - p[i]
            J[:, i] = [-r[1], r[0], 1.0]
        return J

    def ik_analytic(self, x, y, phi, elbow_up=True):
        """Closed-form IK for a 3-link arm given tool position AND orientation.

        Trick: back off from the tool point along phi by L3 to get the wrist point.
        Then it's the classic 2-link problem solved with the law of cosines.
        Returns None if the target is out of reach.
        """
        assert self.n == 3, "analytic solution written for 3 links"
        L1, L2, L3 = self.L
        wx, wy = x - L3 * np.cos(phi), y - L3 * np.sin(phi)
        c2 = (wx ** 2 + wy ** 2 - L1 ** 2 - L2 ** 2) / (2 * L1 * L2)
        if abs(c2) > 1:
            return None                           # wrist point unreachable
        s2 = np.sqrt(1 - c2 ** 2) * (1 if elbow_up else -1)
        q2 = np.arctan2(s2, c2)
        q1 = np.arctan2(wy, wx) - np.arctan2(L2 * s2, L1 + L2 * c2)
        q3 = phi - q1 - q2
        return np.array([q1, q2, q3])

    def manipulability(self, q):
        """Yoshikawa manipulability sqrt(det(J J^T)) for the position part.
        0 at a singularity (e.g. arm fully stretched), larger = more dexterous."""
        Jp = self.jacobian(q)[:2]
        return float(np.sqrt(max(np.linalg.det(Jp @ Jp.T), 0.0)))
