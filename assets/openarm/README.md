# OpenArm assets

Both subdirectories here are git submodules pointing at Enactic's own OpenArm repos --
nothing here is hand-authored or hand-converted.

- `openarm_mujoco/` -- https://github.com/enactic/openarm_mujoco
  Ready-to-load MuJoCo models. **`v1/openarm_bimanual.xml` is the one actually used** by
  `teleop/robot_control/robot_arm_ik.py` and `teleop/robot_control/robot_arm.py`. It loads
  cleanly in pinocchio with both arms present (18 DOF: 7 arm joints + 2 finger joints, per
  side) and already defines `openarm_left_hand_tcp` / `openarm_right_hand_tcp` frames to use
  as IK targets.
  `v2/openarm_bimanual.xml` (the newer hardware revision) was tried first, but pinocchio's
  MJCF parser (`pin.RobotWrapper.BuildFromMJCF`) only follows one kinematic tree rooted at
  `<worldbody>` and silently drops the second arm for that file (verified: `nq=9`, left arm
  only). If you upgrade to v2 hardware, you'll need to either fix/replace the MJCF parsing
  (e.g. load each arm as a separate single-arm model) or switch to the URDF route below.

- `openarm_description/` -- https://github.com/enactic/openarm_description
  The canonical URDF/xacro source (supports both v1.0 and v2.0 hardware). This is vendored
  for reference and for whenever you need the real URDF (e.g. for ROS2, or once the MJCF
  parsing limitation above matters to you), but nothing in this project currently reads from
  it -- it ships pre-generated xacro, not a flat URDF, and turning that into a URDF needs an
  xacro build step this project doesn't run yet (see `openarm_description`'s own README/docs
  for `01_URDF_Extract_Scripts`).

## Not vendored yet (real-hardware phase)

- [`openarm_can`](https://github.com/enactic/openarm_can) -- the SocketCAN driver + Python
  bindings for the real Damiao motors. Add this as a submodule under
  `teleop/robot_control/` when you're ready to replace the MuJoCo backend in
  `robot_arm.py` with real hardware control.
