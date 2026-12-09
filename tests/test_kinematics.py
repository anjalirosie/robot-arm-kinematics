import numpy as np
import pytest

from kinematics import PlanarArm, ik_dls, ik_with_restarts, pose_error, quintic, ur5
from kinematics.ik import rotation_error


def test_planar_fk_straight_arm():
    arm = PlanarArm((1.0, 0.8, 0.5))
    assert arm.fk([0, 0, 0]) == pytest.approx([2.3, 0.0, 0.0])
    assert arm.fk([np.pi / 2, 0, 0]) == pytest.approx([0.0, 2.3, np.pi / 2])


@pytest.mark.parametrize("elbow_up", [True, False])
def test_planar_analytic_ik_round_trip(elbow_up):
    arm = PlanarArm()
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = rng.uniform(-np.pi, np.pi, 3)
        x, y, phi = arm.fk(q)
        sol = arm.ik_analytic(x, y, phi, elbow_up=elbow_up)
        assert sol is not None
        got = arm.fk(sol)
        assert got[:2] == pytest.approx([x, y], abs=1e-9)
        assert np.cos(got[2] - phi) == pytest.approx(1.0)


def test_planar_unreachable_returns_none():
    assert PlanarArm().ik_analytic(5.0, 0.0, 0.0) is None


def test_planar_jacobian_matches_finite_difference():
    arm = PlanarArm()
    q = np.array([0.3, -0.7, 1.1])
    J = arm.jacobian(q)
    for i in range(3):
        dq = np.zeros(3); dq[i] = 1e-7
        assert (arm.fk(q + dq) - arm.fk(q)) / 1e-7 == pytest.approx(J[:, i], abs=1e-5)


def test_manipulability_zero_at_singularity():
    arm = PlanarArm()
    assert arm.manipulability([0.2, 0.0, 0.0]) == pytest.approx(0.0, abs=1e-9)  # fully stretched
    assert arm.manipulability([0.2, 1.0, 0.5]) > 0.1


def test_ur5_home_pose():
    p = ur5().fk(np.zeros(6))[:3, 3]
    assert p == pytest.approx([-0.81725, -0.19145, -0.005491], abs=1e-6)


def test_ur5_jacobian_matches_finite_difference():
    arm = ur5()
    q = np.random.default_rng(1).uniform(-np.pi, np.pi, 6)
    J = arm.jacobian(q)
    T = arm.fk(q)
    for i in range(6):
        dq = np.zeros(6); dq[i] = 1e-7
        twist = pose_error(arm.fk(q + dq), T) / 1e-7   # [dp; dtheta]
        assert twist == pytest.approx(J[:, i], abs=1e-4)


def test_rotation_error_handles_180_degrees():
    R = np.diag([1.0, -1.0, -1.0])                    # 180° about x
    v = rotation_error(R, np.eye(3))
    assert np.linalg.norm(v) == pytest.approx(np.pi)
    assert abs(v[0]) == pytest.approx(np.pi)


def test_ur5_ik_round_trip_with_restarts():
    arm = ur5()
    rng = np.random.default_rng(2)
    for _ in range(30):
        T = arm.fk(rng.uniform(-np.pi, np.pi, 6))
        q, ok, _ = ik_with_restarts(arm, T, np.full(6, 0.1))
        assert ok
        assert np.linalg.norm(pose_error(T, arm.fk(q))) < 1e-5


def test_ik_converges_fast_from_nearby_guess():
    arm = ur5()
    q_true = np.array([0.5, -1.0, 1.2, -0.8, 0.6, 0.3])
    q, ok, iters = ik_dls(arm, arm.fk(q_true), q_true + 0.1)
    assert ok and iters < 15


def test_quintic_boundary_conditions():
    pos, vel = quintic([0.0], [1.0], 2.0, np.array([0.0, 1.0, 2.0]))
    assert pos[:, 0] == pytest.approx([0.0, 0.5, 1.0])
    assert vel[0, 0] == pytest.approx(0.0) and vel[2, 0] == pytest.approx(0.0)
