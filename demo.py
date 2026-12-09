"""Generate media/: a planar arm tracing a star with Jacobian (resolved-rate) control,
and a UR5 moving between IK solutions along smooth quintic trajectories.

Run:  python demo.py
"""
from __future__ import annotations

import io

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kinematics import PlanarArm, ik_with_restarts, quintic, ur5


def fig_to_array(fig, dpi=70):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    buf.seek(0)
    return imageio.imread(buf)


def star_path(center=(1.2, 0.6), r_out=0.55, r_in=0.22, pts_per_edge=25):
    ang = np.pi / 2 + np.arange(10) * np.pi / 5
    r = np.where(np.arange(10) % 2 == 0, r_out, r_in)
    verts = np.column_stack([center[0] + r * np.cos(ang), center[1] + r * np.sin(ang)])
    verts = np.vstack([verts, verts[:1]])
    return np.vstack([np.linspace(verts[i], verts[i + 1], pts_per_edge, endpoint=False)
                      for i in range(10)] + [verts[-1:]])


def planar_demo(path="media/planar_star.gif"):
    arm = PlanarArm()
    target = star_path()
    # Start exactly on the first point using the analytic IK.
    q = arm.ik_analytic(*target[0], phi=0.3)
    traced, frames, manip = [], [], []
    for k, p in enumerate(target):
        # Resolved-rate control: a few damped least-squares steps per waypoint,
        # position only (x, y), so the 3rd joint is redundant.
        for _ in range(3):
            J = arm.jacobian(q)[:2]
            e = p - arm.fk(q)[:2]
            q = q + J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(2), e)
        traced.append(arm.fk(q)[:2]); manip.append(arm.manipulability(q))
        if k % 3:
            continue
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})
        P = arm.joint_positions(q)
        ax.plot(target[:, 0], target[:, 1], "k:", lw=1, label="target path")
        t = np.array(traced)
        ax.plot(t[:, 0], t[:, 1], c="tab:red", lw=2, label="end effector")
        ax.plot(P[:, 0], P[:, 1], "-o", c="tab:blue", lw=4, ms=8, mfc="white")
        ax.set_xlim(-0.5, 2.3); ax.set_ylim(-0.5, 1.6); ax.set_aspect("equal")
        ax.set_title("3-link arm, Jacobian control"); ax.legend(loc="lower right", fontsize=8)
        ax2.plot(manip, c="tab:green")
        ax2.set_xlim(0, len(target)); ax2.set_ylim(0, max(0.9, max(manip) * 1.1))
        ax2.set_title("manipulability  √det(J Jᵀ)"); ax2.set_xlabel("path point")
        fig.tight_layout(); frames.append(fig_to_array(fig)); plt.close(fig)
    frames += [frames[-1]] * 10
    imageio.mimsave(path, frames, duration=0.08, loop=0)
    err = np.linalg.norm(np.array(traced) - target, axis=1)
    print("wrote", path, f"(max tracking error {1000 * err.max():.2f} mm)")


def draw_ur5(ax, arm, q, title):
    F = arm.frames(q)
    P = np.array([T[:3, 3] for T in F])
    ax.plot(P[:, 0], P[:, 1], P[:, 2], "-o", c="tab:blue", lw=5, ms=6, mfc="white")
    T = F[-1]
    for i, c in enumerate(["r", "g", "b"]):           # tool frame axes
        a = T[:3, 3] + 0.1 * T[:3, i]
        ax.plot(*np.column_stack([T[:3, 3], a]), c=c, lw=2)
    ax.set_xlim(-0.6, 0.6); ax.set_ylim(-0.6, 0.6); ax.set_zlim(-0.2, 0.9)
    ax.set_title(title, fontsize=10)


def ur5_demo(path="media/ur5_ik.gif"):
    arm = ur5()
    # Three target poses for the tool (position + "pointing down" orientation).
    down = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=float)
    targets = [(0.4, 0.2, 0.3), (0.0, 0.45, 0.15), (-0.35, 0.25, 0.4)]
    q_current = np.array([0.0, -1.2, 1.4, -1.8, -1.57, 0.0])
    frames = []
    for i, p in enumerate(targets):
        T = np.eye(4); T[:3, :3] = down; T[:3, 3] = p
        q_goal, ok, iters = ik_with_restarts(arm, T, q_current)
        assert ok, "IK failed"
        # Take the shortest way around for each joint (angles are periodic).
        q_goal = q_current + (q_goal - q_current + np.pi) % (2 * np.pi) - np.pi
        qs, _ = quintic(q_current, q_goal, 1.0, np.linspace(0, 1, 18))
        for q in qs:
            fig = plt.figure(figsize=(5, 5)); ax = fig.add_subplot(projection="3d")
            draw_ur5(ax, arm, q, f"UR5 → target {i + 1}  (IK in {iters} iterations)")
            ax.scatter(*np.array(targets).T, c="gold", s=80, edgecolors="k", depthshade=False)
            ax.view_init(elev=25, azim=-60)
            frames.append(fig_to_array(fig)); plt.close(fig)
        frames += [frames[-1]] * 6
        q_current = q_goal
        err = np.linalg.norm(arm.fk(q_goal)[:3, 3] - p)
        print(f"target {i + 1}: IK converged in {iters} iterations, position error {err:.1e} m")
    imageio.mimsave(path, frames, duration=0.08, loop=0)
    print("wrote", path)


if __name__ == "__main__":
    planar_demo()
    ur5_demo()
