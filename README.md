# Robot Arm Kinematics: FK, IK and Jacobians (Python + C++/Eigen)

The maths every manipulator runs on, implemented from scratch: forward kinematics with
Denavit–Hartenberg parameters, the geometric Jacobian, closed-form and numerical inverse
kinematics, singularity analysis and smooth trajectories. It's demonstrated on a 3-link
planar arm and a 6-DOF **Universal Robots UR5** model, with a header-only C++/Eigen
port that solves UR5 IK in **under 0.1 ms**.

| Planar arm tracing a star with Jacobian control | UR5 reaching targets with numerical IK |
|---|---|
| ![planar arm](media/planar_star.gif) | ![UR5](media/ur5_ik.gif) |

*Left: the manipulability plot drops where the arm bends toward a less dexterous
configuration. Right: each move is a quintic joint trajectory with zero velocity and
acceleration at both ends.*

## Results

| | Python (numpy) | C++ (Eigen, -O3) |
|---|---|---|
| UR5 IK success, random reachable poses, with up to 10 random restarts | 200 / 200 | 999 / 1000 |
| UR5 IK success, single attempt from a fixed start | 163 / 200 (82%) | |
| Time per IK solve, including restarts | ~36 ms | **0.084 ms** |
| Iterations from a nearby guess (tracking use case) | < 15 | |

Restarts matter: one attempt from a fixed guess fails 18% of the time because it gets
stuck in a local minimum. Ten random restarts bring it to effectively 100%. Timings are
from one cloud Linux machine.

## What's inside

| File | What it does |
|---|---|
| `kinematics/planar.py` | N-link planar arm: FK, Jacobian, closed-form 3-link IK (elbow up/down), manipulability |
| `kinematics/dh.py` | Generic DH-parameter arm, 4x4 homogeneous transforms, 6xN geometric Jacobian, UR5 parameters |
| `kinematics/ik.py` | Damped least-squares IK with adaptive (Levenberg–Marquardt) damping, step limiting, joint limits, random restarts. Axis-angle orientation error, including the 180° edge case |
| `kinematics/trajectory.py` | Quintic polynomial joint trajectories |
| `cpp/kinematics.hpp` | Header-only C++17/Eigen port of FK, Jacobian and IK |
| `cpp/test_kinematics.cpp` | C++ tests (FK, Jacobian vs finite differences, 1,000 IK round trips) and benchmark |
| `tests/` | 12 pytest tests: FK, IK round trips, Jacobians vs finite differences, singularities, 180° rotations, trajectories |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest
python demo.py

# C++ (needs CMake and Eigen: `sudo apt install libeigen3-dev` or `brew install eigen`)
cmake -S cpp -B cpp/build && cmake --build cpp/build
ctest --test-dir cpp/build --output-on-failure      # or ./cpp/build/test_kinematics
```

## Design choices

- **Standard DH convention.** It's the convention in most textbooks and in UR's own
  documentation, so the UR5 parameters can be checked against the published table. The
  home-pose test pins FK to known numbers.
- **Geometric Jacobian, verified numerically.** Each column is `[z × (p_e − p_i); z]`. Both
  the Python and C++ tests compare it against finite differences of FK. That check catches
  almost every Jacobian bug.
- **Damped least squares, not a plain pseudo-inverse.** Near a singularity `J Jᵀ` is
  nearly non-invertible and `J⁺` gives huge joint velocities. Adding `λ²I` trades a little
  accuracy for bounded, stable steps.
- **Adaptive damping (Levenberg–Marquardt).** Lower λ after a good step for fast,
  Newton-like convergence near the solution. Raise it and reject the step after a bad one.
  With this, IK converges in fewer than 15 iterations from a nearby guess (there's a test).
- **Step clamping and joint limits.** The linear model is only valid for small steps, and
  real joints have limits.
- **Axis-angle orientation error.** Subtracting Euler angles is wrong (they aren't vectors
  and have singularities). The rotation error `R_target · R_currentᵀ` converted to
  axis-angle is a proper 3D vector that matches the Jacobian's angular rows. The 180° case
  needs special handling, and there's a test for it.
- **Closed-form IK for the planar arm.** When it exists, analytic IK is exact, instant, and
  gives *all* solutions (elbow up and elbow down). Numerical IK gives one solution, near
  the starting guess.
- **Quintic trajectories.** Cubic polynomials can match position and velocity. Quintics
  also make acceleration zero at both ends, so there are no torque spikes.
- **C++ port as a header-only library.** Small 6x6 linear algebra is where Python's
  per-call overhead dominates. With Eigen's fixed-size types and LDLT solve, it's about
  400x faster, fast enough for a 1 kHz control loop.

## Limitations and next steps

- No self-collision or environment collision checking during IK or trajectories.
- No dynamics: torques, gravity compensation and computed-torque control are next.
- UR5 has an analytic IK with up to 8 solutions. Implementing it would let me pick the
  solution nearest the current pose, or all of them.
- Load a URDF (for example with Pinocchio) instead of hand-entered DH parameters.

## License

MIT
