# robot-arm-kinematics

If you want a robot arm to grab a cup, you know where the cup is, but you have to work out how to bend every joint to get the hand there. This project does that math.

**Technical side:** Forward kinematics, Jacobians and inverse kinematics for robot arms. I did a 3-link planar arm first to understand it, then a UR5 using DH parameters. There's also a C++/Eigen version of the UR5 IK.

![planar arm](media/planar_star.gif) ![UR5](media/ur5_ik.gif)

Left: the planar arm traces a star using the Jacobian (resolved-rate control). Right: the UR5 moves between targets using numerical IK and quintic joint trajectories.

## What's in here

- `kinematics/planar.py`: FK, Jacobian, closed-form IK (elbow up/down), manipulability
- `kinematics/dh.py`: general DH arm, FK, 6xN Jacobian, UR5 parameters
- `kinematics/ik.py`: damped least-squares IK with adaptive damping (Levenberg-Marquardt style) and random restarts
- `kinematics/trajectory.py`: quintic trajectories
- `cpp/`: header-only C++ version plus tests

## Results

- UR5 IK from a fixed starting guess worked 163/200 times (82%). With up to 10 random restarts it worked 200/200.
- Python takes about 36 ms per solve (with restarts). C++ takes 0.084 ms.
- The tests check both Jacobians against finite differences, which is a good way to catch bugs.

## Running it

```
pip install -r requirements.txt
python -m pytest
python demo.py

# C++ (needs Eigen: sudo apt install libeigen3-dev / brew install eigen)
cmake -S cpp -B cpp/build && cmake --build cpp/build
ctest --test-dir cpp/build --output-on-failure
```

## Notes

- Orientation error uses axis-angle instead of subtracting Euler angles. The 180° case needed special handling.
- Damping stops the IK steps from blowing up near singularities.
- Not done yet: collision checking, dynamics, and the analytic UR5 IK (it has up to 8 solutions).
