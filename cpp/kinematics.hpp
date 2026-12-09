// C++/Eigen port of kinematics/dh.py and kinematics/ik.py (same maths, same names).
// Header-only so it drops into any project, e.g. a ROS 2 rclcpp control node.
#pragma once

#include <Eigen/Dense>
#include <cmath>
#include <vector>

namespace kin {

using Mat4 = Eigen::Matrix4d;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using VecX = Eigen::VectorXd;
using Jac = Eigen::Matrix<double, 6, Eigen::Dynamic>;

inline Mat4 dhTransform(double theta, double d, double a, double alpha) {
  const double ct = std::cos(theta), st = std::sin(theta);
  const double ca = std::cos(alpha), sa = std::sin(alpha);
  Mat4 T;
  T << ct, -st * ca, st * sa, a * ct,
       st, ct * ca, -ct * sa, a * st,
       0, sa, ca, d,
       0, 0, 0, 1;
  return T;
}

struct DHArm {
  VecX d, a, alpha, qMin, qMax;
  int n() const { return static_cast<int>(d.size()); }

  std::vector<Mat4> frames(const VecX& q) const {
    std::vector<Mat4> out{Mat4::Identity()};
    out.reserve(n() + 1);
    for (int i = 0; i < n(); ++i) out.push_back(out.back() * dhTransform(q[i], d[i], a[i], alpha[i]));
    return out;
  }

  Mat4 fk(const VecX& q) const { return frames(q).back(); }

  Jac jacobian(const VecX& q) const {
    const auto F = frames(q);
    const Eigen::Vector3d pe = F.back().block<3, 1>(0, 3);
    Jac J(6, n());
    for (int i = 0; i < n(); ++i) {
      const Eigen::Vector3d z = F[i].block<3, 1>(0, 2), p = F[i].block<3, 1>(0, 3);
      J.block<3, 1>(0, i) = z.cross(pe - p);
      J.block<3, 1>(3, i) = z;
    }
    return J;
  }
};

inline DHArm ur5() {
  DHArm arm;
  arm.d.resize(6); arm.a.resize(6); arm.alpha.resize(6);
  arm.d << 0.089159, 0, 0, 0.10915, 0.09465, 0.0823;
  arm.a << 0, -0.425, -0.39225, 0, 0, 0;
  arm.alpha << M_PI / 2, 0, 0, M_PI / 2, -M_PI / 2, 0;
  arm.qMin = VecX::Constant(6, -2 * M_PI);
  arm.qMax = VecX::Constant(6, 2 * M_PI);
  return arm;
}

// Position error + axis-angle rotation error (Eigen's AngleAxis handles the 180° case).
inline Vec6 poseError(const Mat4& target, const Mat4& current) {
  Vec6 e;
  e.head<3>() = target.block<3, 1>(0, 3) - current.block<3, 1>(0, 3);
  const Eigen::Matrix3d Rerr = target.block<3, 3>(0, 0) * current.block<3, 3>(0, 0).transpose();
  const Eigen::AngleAxisd aa(Rerr);
  e.tail<3>() = aa.angle() * aa.axis();
  return e;
}

struct IKResult {
  VecX q;
  bool success = false;
  int iterations = 0;
};

// Damped least squares with adaptive (Levenberg–Marquardt style) damping.
inline IKResult ikDLS(const DHArm& arm, const Mat4& target, VecX q, double damping = 0.05,
                      int maxIter = 300, double tol = 1e-6, double maxStep = 0.3) {
  Vec6 e = poseError(target, arm.fk(q));
  double lam = damping;
  for (int it = 0; it < maxIter; ++it) {
    const double err = e.norm();
    if (err < tol) return {q, true, it};
    const Jac J = arm.jacobian(q);
    const Eigen::Matrix<double, 6, 6> A = J * J.transpose() + lam * lam * Eigen::Matrix<double, 6, 6>::Identity();
    VecX dq = J.transpose() * A.ldlt().solve(e);  // A is symmetric positive-definite
    if (dq.norm() > maxStep) dq *= maxStep / dq.norm();
    const VecX qNew = (q + dq).cwiseMax(arm.qMin).cwiseMin(arm.qMax);
    const Vec6 eNew = poseError(target, arm.fk(qNew));
    if (eNew.norm() < err) {
      q = qNew; e = eNew; lam = std::max(lam * 0.5, 1e-4);
    } else {
      lam = std::min(lam * 4.0, 10.0);
    }
  }
  return {q, false, maxIter};
}

}  // namespace kin
