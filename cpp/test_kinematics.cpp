// Tests + benchmark for the C++ kinematics. Run with `ctest` or directly.
#include <chrono>
#include <cstdio>
#include <random>

#include "kinematics.hpp"

#define CHECK(cond)                                                    \
  do {                                                                 \
    if (!(cond)) {                                                     \
      std::fprintf(stderr, "FAILED: %s (line %d)\n", #cond, __LINE__); \
      return 1;                                                        \
    }                                                                  \
  } while (0)

int main() {
  const kin::DHArm arm = kin::ur5();

  // 1. Home pose (all zeros): UR5 arm stretched out along -x.
  const kin::Mat4 T0 = arm.fk(kin::VecX::Zero(6));
  CHECK(std::abs(T0(0, 3) - (-0.81725)) < 1e-6);
  CHECK(std::abs(T0(1, 3) - (-0.19145)) < 1e-6);

  // 2. Jacobian matches finite differences of FK (position rows).
  std::mt19937 gen(42);
  std::uniform_real_distribution<double> U(-M_PI, M_PI);
  kin::VecX q(6);
  for (int i = 0; i < 6; ++i) q[i] = U(gen);
  const kin::Jac J = arm.jacobian(q);
  for (int i = 0; i < 6; ++i) {
    kin::VecX qp = q; qp[i] += 1e-6;
    const Eigen::Vector3d dp = (arm.fk(qp).block<3, 1>(0, 3) - arm.fk(q).block<3, 1>(0, 3)) / 1e-6;
    CHECK((dp - J.block<3, 1>(0, i)).norm() < 1e-4);
  }

  // 3. IK round trip on random reachable poses + timing.
  int ok = 0;
  const int N = 1000;
  const auto t0 = std::chrono::steady_clock::now();
  for (int k = 0; k < N; ++k) {
    kin::VecX qt(6);
    for (int i = 0; i < 6; ++i) qt[i] = U(gen);
    const kin::Mat4 target = arm.fk(qt);
    auto res = kin::ikDLS(arm, target, kin::VecX::Constant(6, 0.1));
    for (int r = 0; r < 10 && !res.success; ++r) {  // random restarts, like ik_with_restarts
      kin::VecX seed(6);
      for (int i = 0; i < 6; ++i) seed[i] = U(gen);
      res = kin::ikDLS(arm, target, seed);
    }
    if (res.success) {
      ++ok;
      CHECK(kin::poseError(target, arm.fk(res.q)).norm() < 1e-5);
    }
  }
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / N;
  std::printf("IK success %d/%d, %.3f ms per solve (with restarts)\n", ok, N, ms);
  CHECK(ok >= N * 0.99);
  std::printf("All C++ tests passed\n");
  return 0;
}
