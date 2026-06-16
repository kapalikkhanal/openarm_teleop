import os
import time
import threading
import numpy as np
import mujoco
import mujoco.viewer
import logging_mp
logger_mp = logging_mp.getLogger(__name__)

# ---------------------------------------------------------------------------
# What this file is (and isn't), and why
# ---------------------------------------------------------------------------
# This is a *simulation-first* stand-in for the real arm controller. In the original
# Unitree G1 code, robot_arm.py talks to the physical robot over DDS (unitree_sdk2py).
# OpenArm has nothing to do with DDS: real hardware is Damiao motors on SocketCAN, driven
# either through https://github.com/enactic/openarm_can (raw CAN, Python bindings) or
# https://github.com/reazon-research/openarm_ros2 (ros2_control). Per the project's current
# phase (simulation first, no hardware wired up yet), this drives a MuJoCo physics model
# instead -- vendored via the openarm_mujoco submodule at assets/openarm/openarm_mujoco.
#
# The public API of OpenArm_ArmController (get_current_dual_arm_q/dq, ctrl_dual_arm,
# ctrl_dual_arm_go_home, speed_gradual_max/instant, ctrl_dual_gripper) is intentionally
# shaped like G1_29_ArmController in the original repo's robot_arm.py, so teleop_arm.py reads
# almost the same way the original teleop_hand_and_arm.py does. When you're ready for real
# hardware, _MujocoSim is the only thing that should need replacing with a SocketCAN-backed
# equivalent -- everything above it (this class, teleop_arm.py) should not need to change.
# ---------------------------------------------------------------------------

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
# Same v1-vs-v2 caveat as robot_arm_ik.py: v1 is the model that's actually usable end to end.
MUJOCO_MODEL_PATH = os.path.join(_THIS_DIR, "..", "..", "assets", "openarm", "openarm_mujoco", "v1", "openarm_bimanual.xml")

# Order matches OpenArm_ArmIK's reduced model: left arm joint1..7, then right arm joint1..7.
ARM_JOINT_NAMES = [
    "openarm_left_joint1", "openarm_left_joint2", "openarm_left_joint3", "openarm_left_joint4",
    "openarm_left_joint5", "openarm_left_joint6", "openarm_left_joint7",
    "openarm_right_joint1", "openarm_right_joint2", "openarm_right_joint3", "openarm_right_joint4",
    "openarm_right_joint5", "openarm_right_joint6", "openarm_right_joint7",
]
OpenArm_Num_Arm_Joints = len(ARM_JOINT_NAMES)  # 14

GRIPPER_JOINT_NAMES = {
    "left":  ["openarm_left_finger_joint1", "openarm_left_finger_joint2"],
    "right": ["openarm_right_finger_joint1", "openarm_right_finger_joint2"],
}
GRIPPER_OPEN_WIDTH = 0.044  # meters of finger travel at value=1.0 (closed); 0.0 = open

# Sim-only PD gains, grouped by the Damiao motor class each joint uses in the MJCF
# (motor_DM8009 / motor_DM4340 / motor_DM4310 / motor_DM3507 / motor_finger). These are
# placeholders to get something moving in MuJoCo -- they are NOT tuned for the real motors'
# torque/current limits and must not be reused as-is once you move to openarm_can.
_JOINT_KP_KD = {
    "openarm_left_joint1": (120.0, 4.0), "openarm_left_joint2": (120.0, 4.0),
    "openarm_left_joint3": (80.0, 3.0),  "openarm_left_joint4": (80.0, 3.0),
    "openarm_left_joint5": (30.0, 1.0),  "openarm_left_joint6": (30.0, 1.0), "openarm_left_joint7": (20.0, 0.8),
    "openarm_right_joint1": (120.0, 4.0), "openarm_right_joint2": (120.0, 4.0),
    "openarm_right_joint3": (80.0, 3.0),  "openarm_right_joint4": (80.0, 3.0),
    "openarm_right_joint5": (30.0, 1.0),  "openarm_right_joint6": (30.0, 1.0), "openarm_right_joint7": (20.0, 0.8),
}
_GRIPPER_KP_KD = (50.0, 2.0)

# A "go home" pose that's safely inside every joint's range (joint4, the elbow, has a [0, 2.44]
# range -- 0.0 sits right on its limit, so we bend it slightly instead of going fully straight).
HOME_POSE_Q = np.array([0.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0] * 2)


class _MujocoSim:
    """
    Owns one MjModel/MjData pair (the whole bimanual arm + grippers -- it's one physical
    robot) and steps it on a background thread. Exposes joints purely by name so callers
    never need to know about MuJoCo qpos/qvel/actuator indexing.
    """
    def __init__(self, model_path=MUJOCO_MODEL_PATH, headless=False):
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        self.headless = headless
        self.viewer = None

        # Precompute joint -> qpos/qvel address and joint -> driving actuator id.
        self._qpos_adr = {}
        self._qvel_adr = {}
        for name in ARM_JOINT_NAMES + GRIPPER_JOINT_NAMES["left"] + GRIPPER_JOINT_NAMES["right"]:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise ValueError(f"[_MujocoSim] joint '{name}' not found in {model_path}")
            self._qpos_adr[name] = self.model.jnt_qposadr[jid]
            self._qvel_adr[name] = self.model.jnt_dofadr[jid]

        self._actuator_for_joint = {}
        for aid in range(self.model.nu):
            jid = self.model.actuator_trnid[aid, 0]
            jname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            self._actuator_for_joint[jname] = aid

        self._cmd_lock = threading.Lock()
        self._targets = {}  # name -> (target_qpos, kp, kd)
        self._running = True

        if not self.headless:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def set_joint_target(self, name, target_qpos, kp, kd):
        with self._cmd_lock:
            self._targets[name] = (target_qpos, kp, kd)

    def get_joint_qpos(self, name):
        return self.data.qpos[self._qpos_adr[name]]

    def get_joint_qvel(self, name):
        return self.data.qvel[self._qvel_adr[name]]

    def _run(self):
        dt = self.model.opt.timestep
        while self._running:
            start = time.time()
            with self._cmd_lock:
                targets = dict(self._targets)
            for name, (target, kp, kd) in targets.items():
                self._apply_joint_command(name, target, kp, kd)
            mujoco.mj_step(self.model, self.data)
            if self.viewer is not None:
                if not self.viewer.is_running():
                    self._running = False
                    break
                self.viewer.sync()
            elapsed = time.time() - start
            time.sleep(max(0.0, dt - elapsed))

    def _apply_joint_command(self, name, target_qpos, kp, kd):
        aid = self._actuator_for_joint[name]
        if self.model.actuator_biastype[aid] != mujoco.mjtBias.mjBIAS_NONE:
            # This actuator has MuJoCo's own built-in position servo (the OpenArm v1 MJCF
            # wires the two gripper sides inconsistently: left fingers are plain torque
            # 'motor' actuators, right fingers are 'position' actuators -- this branch
            # handles whichever joints turn out to be position-type, on either side).
            self.data.ctrl[aid] = target_qpos
        else:
            # Plain torque/motor actuator: PD + gravity/Coriolis feedforward.
            # qfrc_bias is MuJoCo's own per-DOF bias force (gravity + Coriolis/centrifugal)
            # at the *current* state -- adding it as feedforward is what was missing before:
            # without it, the proportional term alone has to fight gravity on every loaded
            # joint, which is both slow to converge and settles with steady-state sag. This
            # is recomputed every tick from the live state, which is more accurate for the
            # sim than threading OpenArm_ArmIK's sol_tauff through (that's computed from
            # pinocchio's model at the 30Hz teleop rate, not MuJoCo's own inertial params).
            dof_adr = self._qvel_adr[name]
            pos = self.data.qpos[self._qpos_adr[name]]
            vel = self.data.qvel[dof_adr]
            gravity_feedforward = self.data.qfrc_bias[dof_adr]
            self.data.ctrl[aid] = kp * (target_qpos - pos) - kd * vel + gravity_feedforward

    def stop(self):
        self._running = False
        self._thread.join(timeout=1.0)
        if self.viewer is not None:
            self.viewer.close()


class OpenArm_ArmController:
    def __init__(self, headless=False, model_path=MUJOCO_MODEL_PATH):
        logger_mp.info("Initialize OpenArm_ArmController (MuJoCo simulation backend)...")
        self.q_target = HOME_POSE_Q.copy()
        self.tauff_target = np.zeros(OpenArm_Num_Arm_Joints)  # unused in sim PD mode; kept for API parity

        self.arm_velocity_limit = 20.0   # rad/s, mirrors the gradual-ramp behavior of G1's controller
        self.control_dt = 1.0 / 250.0

        self._speed_gradual_max = False
        self._gradual_start_time = None
        self._gradual_time = None
        self._running = True

        self.sim = _MujocoSim(model_path=model_path, headless=headless)
        # Drive the gripper joints to "open" immediately so the hardware/sim starts predictable.
        self._gripper_target = {"left": 0.0, "right": 0.0}

        self.ctrl_lock = threading.Lock()
        self.publish_thread = threading.Thread(target=self._ctrl_loop, daemon=True)
        self.publish_thread.daemon = True
        self.publish_thread.start()

        logger_mp.info("Initialize OpenArm_ArmController OK!")

    def clip_arm_q_target(self, target_q, velocity_limit):
        current_q = self.get_current_dual_arm_q()
        delta = target_q - current_q
        motion_scale = np.max(np.abs(delta)) / (velocity_limit * self.control_dt)
        clipped_arm_q_target = current_q + delta / max(motion_scale, 1.0)
        return clipped_arm_q_target

    def _ctrl_loop(self):
        while self._running:
            start_time = time.time()

            with self.ctrl_lock:
                arm_q_target = self.q_target
                gripper_target = dict(self._gripper_target)

            clipped_arm_q_target = self.clip_arm_q_target(arm_q_target, velocity_limit=self.arm_velocity_limit)

            for name, target in zip(ARM_JOINT_NAMES, clipped_arm_q_target):
                kp, kd = _JOINT_KP_KD[name]
                self.sim.set_joint_target(name, target, kp, kd)

            for side, value in gripper_target.items():
                width = float(np.clip(value, 0.0, 1.0)) * GRIPPER_OPEN_WIDTH
                for name in GRIPPER_JOINT_NAMES[side]:
                    self.sim.set_joint_target(name, width, *_GRIPPER_KP_KD)

            if self._speed_gradual_max:
                t_elapsed = start_time - self._gradual_start_time
                self.arm_velocity_limit = 20.0 + (10.0 * min(1.0, t_elapsed / 5.0))

            elapsed = time.time() - start_time
            time.sleep(max(0.0, self.control_dt - elapsed))

    def ctrl_dual_arm(self, q_target, tauff_target):
        '''Set control target values q & tau of the left and right arm motors.'''
        with self.ctrl_lock:
            self.q_target = q_target
            self.tauff_target = tauff_target

    def ctrl_dual_gripper(self, left_value, right_value):
        '''left_value/right_value in [0.0, 1.0], 0.0 = fully open, 1.0 = fully closed.'''
        with self.ctrl_lock:
            self._gripper_target["left"] = left_value
            self._gripper_target["right"] = right_value

    def get_current_dual_arm_q(self):
        '''Return current state q of the left and right arm motors (14,).'''
        return np.array([self.sim.get_joint_qpos(name) for name in ARM_JOINT_NAMES])

    def get_current_dual_arm_dq(self):
        '''Return current state dq of the left and right arm motors (14,).'''
        return np.array([self.sim.get_joint_qvel(name) for name in ARM_JOINT_NAMES])

    def get_current_dual_gripper_q(self):
        '''Return current (left, right) gripper opening in meters.'''
        left = np.mean([self.sim.get_joint_qpos(n) for n in GRIPPER_JOINT_NAMES["left"]])
        right = np.mean([self.sim.get_joint_qpos(n) for n in GRIPPER_JOINT_NAMES["right"]])
        return np.array([left, right])

    def ctrl_dual_arm_go_home(self):
        '''Move both arms to HOME_POSE_Q and wait until they arrive (or time out).'''
        logger_mp.info("[OpenArm_ArmController] ctrl_dual_arm_go_home start...")
        max_attempts = 100
        current_attempts = 0
        with self.ctrl_lock:
            self.q_target = HOME_POSE_Q.copy()
        tolerance = 0.05
        while current_attempts < max_attempts:
            current_q = self.get_current_dual_arm_q()
            if np.all(np.abs(current_q - HOME_POSE_Q) < tolerance):
                logger_mp.info("[OpenArm_ArmController] both arms have reached the home position.")
                break
            current_attempts += 1
            time.sleep(0.05)

    def speed_gradual_max(self, t=5.0):
        '''Parameter t is the total time required for arm velocity to gradually increase to its maximum value, in seconds. Default 5.0.'''
        self._gradual_start_time = time.time()
        self._gradual_time = t
        self._speed_gradual_max = True

    def speed_instant_max(self):
        '''Set arm velocity to the maximum value immediately, instead of gradually increasing.'''
        self.arm_velocity_limit = 30.0

    def close(self):
        self._running = False
        self.publish_thread.join(timeout=1.0)
        self.sim.stop()


if __name__ == "__main__":
    # Quick standalone check: opens the MuJoCo viewer and slowly sweeps both arms between
    # the home pose and a bent pose, with the gripper opening/closing in between. No XR
    # headset, no IK solver, no hardware needed -- confirms the sim backend itself works.
    arm = OpenArm_ArmController(headless=False)
    arm.speed_gradual_max()

    bent_pose = HOME_POSE_Q.copy()
    bent_pose[3] += 0.6   # left elbow
    bent_pose[10] += 0.6  # right elbow

    user_input = input("Please enter the start signal (enter 's' to start the subsequent program):\n")
    if user_input.lower() == 's':
        step = 0
        try:
            while True:
                target = bent_pose if (step // 150) % 2 == 0 else HOME_POSE_Q
                arm.ctrl_dual_arm(target, np.zeros(OpenArm_Num_Arm_Joints))
                grip = 1.0 if (step // 75) % 2 == 0 else 0.0
                arm.ctrl_dual_gripper(grip, grip)
                step += 1
                time.sleep(0.01)
        except KeyboardInterrupt:
            pass
    arm.ctrl_dual_arm_go_home()
    arm.close()
