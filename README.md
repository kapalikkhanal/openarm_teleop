# openarm_teleop

Meta Quest 3 (or any other Vuer-supported XR device) teleoperation for the
[OpenArm](https://github.com/enactic/openarm) bimanual open-source arm.

This started life as a sibling project inside
[unitreerobotics/xr_teleoperate](https://github.com/unitreerobotics/xr_teleoperate) (Unitree's
G1 teleop stack), built the same way but **fully independent of it**: no Unitree SDK, no DDS,
no shared runtime state, nothing imported either direction. It's since been extracted into
this standalone repo. See "What's reused" below for exactly which pieces came from there
unmodified (XR capture, recording utils) vs. what's new for OpenArm.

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
# If you also have unitreerobotics/xr_teleoperate (or anything else vendoring `televuer`)
# checked out on this machine, use a SEPARATE conda env from its "tv" env -- both vendor a
# `televuer` submodule under the same importable package name ("televuer"), and
# pip-installing both editable into one environment will have the second install silently
# shadow the first.
#
# Note the pinocchio version: 3.2.0+ is required (anything >=3.2,<4 should work; 3.9.0 is
# what was actually tested). robot_arm_ik.py loads OpenArm's model via
# RobotWrapper.BuildFromMJCF(), which only exists from pinocchio 3.2.0 onward.
conda create -n openarm-tv python=3.10 pinocchio=3.9.0 numpy=1.26.4 -c conda-forge
conda activate openarm-tv

git clone https://github.com/kapalikkhanal/openarm_teleop.git
cd openarm_teleop
pip install -r requirements.txt

# Submodules: televuer (XR capture) + openarm_mujoco/openarm_description (robot model).
git submodule update --init --depth 1

cd teleop/televuer && pip install -e . && cd ../..
```

Then generate the HTTPS cert/key televuer needs for the XR device to connect over WebRTC
(or reuse `cert.pem`/`key.pem` from another teleop project on this machine -- they're not
robot-specific):

```bash
cd teleop/televuer
openssl req -x509 -nodes -days 365 -newkey rsa:2048 -keyout key.pem -out cert.pem
sudo ufw allow 8012   # or your firewall's equivalent
cd ../..
```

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

Then:
1. Wear the headset and connect it to the same Wi-Fi as this machine.
2. In the headset's browser, go to `https://<this-machine's-IP>:8012/?ws=wss://<this-machine's-IP>:8012`
   (check the IP with `ifconfig`/`ip addr`; you'll likely hit a cert warning since it's
   self-signed -- click through "Advanced" / "Proceed").
3. Click **Virtual Reality** on the page that loads, and accept the prompts to start the VR session.
4. The terminal should print something like `websocket is connected. id:...` once it's linked up.
5. Align your hands to the arms' current resting pose (visible in the MuJoCo viewer window),
   then press **r** in the terminal to start, **q** to stop. Add `--record` to capture
   episodes (written to `utils/data/`, no camera frames yet -- see Roadmap).

## 3. Roadmap (what's intentionally not done yet)

- **Real hardware**: `robot_arm.py`'s `_MujocoSim` is the only thing that should need
  replacing with a SocketCAN-backed equivalent using
  [openarm_can](https://github.com/enactic/openarm_can). `OpenArm_ArmController`'s public
  API was deliberately kept hardware-agnostic so `teleop_arm.py` shouldn't need to change.
- **Cameras**: add a `teleimager` submodule (`https://github.com/unitreerobotics/teleimager.git`,
  same one xr_teleoperate uses) and wire up an `ImageClient` in `teleop_arm.py` the same way
  xr_teleoperate's `teleop_hand_and_arm.py` does, once you have head/wrist cameras mounted.
- **v2 hardware / URDF route**: see `assets/openarm/README.md` for why this currently
  targets the v1 MJCF specifically.

## 4. Acknowledgements

Built on top of:
- https://github.com/unitreerobotics/xr_teleoperate (architecture this project mirrors)
- https://github.com/OpenTeleVision/TeleVision and https://github.com/vuer-ai/vuer (via the `televuer` submodule)
- https://github.com/enactic/openarm, https://github.com/enactic/openarm_mujoco, https://github.com/enactic/openarm_description
- https://github.com/stack-of-tasks/pinocchio, https://github.com/casadi/casadi, https://github.com/google-deepmind/mujoco
