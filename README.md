# openarm_teleop

Meta Quest 3 (or any other Vuer-supported XR device) teleoperation for the
[OpenArm](https://github.com/enactic/openarm) bimanual open-source arm, built the same way
as this monorepo's Unitree G1 teleop stack (`../teleop/`) but **fully independent of it**:
no Unitree SDK, no DDS, no shared runtime state. It lives inside `xr_teleoperate` only
because the XR capture/recording machinery is genuinely shared code (see "What's reused"
below) -- there is otherwise no coupling between the two projects, and nothing in here is
ever imported by `../teleop/` or vice versa.

Current status: **simulation only** (MuJoCo). No CAN hardware wiring yet -- see "Roadmap".

## 0. What's reused vs. what's new

| Reused as-is (git submodule / verbatim copy) | New for OpenArm |
| --- | --- |
| `teleop/televuer` -- XR capture (Quest 3/PICO/Vision Pro via Vuer) | `teleop/robot_control/robot_arm_ik.py` -- pinocchio+casadi IK against OpenArm's own MJCF |
| `teleop/utils/episode_writer.py`, `weighted_moving_filter.py`, `rerun_visualizer.py`, `ipc.py` | `teleop/robot_control/robot_arm.py` -- MuJoCo-backed arm+gripper controller (stand-in for real CAN hardware) |
| | `teleop/robot_control/robot_gripper.py` -- pinch/trigger -> gripper-open retargeting |
| | `teleop/teleop_arm.py` -- main entry point |

televuer and the original utils have zero Unitree-specific code (they only talk to the XR
headset / write recording files), so they're vendored unmodified. Everything that touched
Unitree's DDS/`unitree_sdk2py`, G1's URDF, or leg/locomotion-mode handling was dropped and
rewritten against OpenArm's own model and a MuJoCo sim backend instead.

## 1. Install

```bash
# Use a SEPARATE conda env from xr_teleoperate's "tv" env. Both projects vendor a
# `televuer` submodule under the same importable package name ("televuer") -- pip-installing
# both editable into one environment will have the second install silently shadow the first.
#
# Note the pinocchio version: this is newer than the main project's pin (3.1.0). That's
# deliberate -- robot_arm_ik.py loads OpenArm's model via RobotWrapper.BuildFromMJCF(),
# which only exists from pinocchio 3.2.0 onward (the G1 IK code only needs URDF loading,
# so it doesn't hit this). 3.9.0 is what was actually tested; anything >=3.2,<4 should work.
conda create -n openarm-tv python=3.10 pinocchio=3.9.0 numpy=1.26.4 -c conda-forge
conda activate openarm-tv

cd openarm_teleop
pip install -r requirements.txt

# Submodules (televuer for XR capture, openarm_mujoco/openarm_description for the robot model)
cd .. && git submodule update --init --depth 1 -- \
  openarm_teleop/teleop/televuer \
  openarm_teleop/assets/openarm/openarm_mujoco \
  openarm_teleop/assets/openarm/openarm_description
cd openarm_teleop

cd teleop/televuer && pip install -e . && cd ../..
```

Then set up the XR HTTPS certs exactly like the main project's README section 1.1 describes
(`openssl req -x509 ...` inside `teleop/televuer`, or reuse the same `cert.pem`/`key.pem`
you already generated for the G1 project -- they're not robot-specific).

## 2. Get started, in order

Each step below is independently runnable and tells you whether the *next* layer is worth
debugging, without needing a headset, hardware, or even all the dependencies installed yet.

### Step 1 -- confirm the model loads and IK solves (no headset, no hardware)

```bash
cd teleop/robot_control
python robot_arm_ik.py
```

This opens a meshcat browser tab and drives a synthetic circular wrist trajectory through
the IK solver. If you see both OpenArm grippers tracking the moving red/green target frames,
the model + IK plumbing is solid.

### Step 2 -- confirm the MuJoCo sim backend works (no headset, no IK)

```bash
python robot_arm.py
```

Opens the MuJoCo viewer and sweeps both arms between a home pose and a bent pose, opening
and closing the grippers, using only `OpenArm_ArmController` directly (no IK, no XR).

### Step 3 -- calibrate the XR wrist-pose frame (needs the headset)

televuer's wrist-pose output assumes a Unitree-humanoid wrist-axis convention and a
humanoid-waist origin offset (see the long comment in `robot_arm_ik.py` above
`self.frame_calibration_left`/`_right`) -- neither matches a stationary OpenArm stand.
Don't hand-tune this by eye; run the calibration script, which captures your actual wrist
pose while you hold a defined reference posture and solves for the exact correction:

```bash
cd robot_control
python calibrate_wrist_frame.py
```

Connect the headset to the printed Vuer URL, hold the reference pose it describes, press
Enter to capture, then paste the two printed matrices into `OpenArm_ArmIK.__init__` in
`robot_arm_ik.py`, replacing the `frame_calibration_left` / `frame_calibration_right` lines.

### Step 4 -- full teleop loop

```bash
cd ../  # back to openarm_teleop/teleop/
python teleop_arm.py --input-mode hand --display-mode pass-through
```

Wear the headset, connect to the same Wi-Fi as this machine, open the Vuer URL it prints
(same flow as the main project's README section 2.2, steps 4-7), align your arms to the
robot's home pose, then press **r** in the terminal to start, **q** to stop. Add `--record`
to capture episodes (written to `utils/data/`, no camera frames yet -- see Roadmap).

## 3. Roadmap (what's intentionally not done yet)

- **Real hardware**: `robot_arm.py`'s `_MujocoSim` is the only thing that should need
  replacing with a SocketCAN-backed equivalent using
  [openarm_can](https://github.com/enactic/openarm_can). `OpenArm_ArmController`'s public
  API was deliberately kept hardware-agnostic so `teleop_arm.py` shouldn't need to change.
- **Cameras**: add the `teleimager` submodule back (same URL as `../teleop/teleimager`) and
  wire up an `ImageClient` in `teleop_arm.py` the same way the original
  `teleop_hand_and_arm.py` does, once you have head/wrist cameras mounted.
- **v2 hardware / URDF route**: see `assets/openarm/README.md` for why this currently
  targets the v1 MJCF specifically.

## 4. Acknowledgements

Built on top of:
- https://github.com/unitreerobotics/xr_teleoperate (architecture this project mirrors)
- https://github.com/OpenTeleVision/TeleVision and https://github.com/vuer-ai/vuer (via the `televuer` submodule)
- https://github.com/enactic/openarm, https://github.com/enactic/openarm_mujoco, https://github.com/enactic/openarm_description
- https://github.com/stack-of-tasks/pinocchio, https://github.com/casadi/casadi, https://github.com/google-deepmind/mujoco
