import casadi
import meshcat.geometry as mg
import numpy as np
import pinocchio as pin
import time
from pinocchio import casadi as cpin
from pinocchio.visualize import MeshcatVisualizer
import os
import sys
import pickle
import logging_mp
logger_mp = logging_mp.getLogger(__name__)
parent2_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(parent2_dir)

from teleop.utils.weighted_moving_filter import WeightedMovingFilter

# ---------------------------------------------------------------------------
# Notes on the model source (read this before touching joint/frame names)
# ---------------------------------------------------------------------------
# OpenArm publishes its kinematics in two places:
#   - https://github.com/enactic/openarm_description  (URDF/xacro, needs an xacro build step)
#   - https://github.com/enactic/openarm_mujoco        (ready-to-load flattened MJCF)
#
# We load the MJCF directly with pinocchio's MJCF parser (pin.RobotWrapper.BuildFromMJCF),
# which avoids running xacro at all. Two versions of the bimanual MJCF exist in that repo:
#   - v2/openarm_bimanual.xml: pinocchio's MJCF parser only follows ONE kinematic tree
#     rooted under <worldbody> and silently drops the second arm (verified: nq=9, left arm
#     only). This looks like a parser limitation, not a model bug.
#   - v1/openarm_bimanual.xml: parses correctly, nq=18 (9 per arm: 7 arm joints + 2 finger
#     joints), and already ships named TCP frames ('openarm_left_hand_tcp' /
#     'openarm_right_hand_tcp') we can use directly as IK targets -- no addFrame() needed.
# That's why this file points at v1. Re-check this if you upgrade hardware revisions.
# ---------------------------------------------------------------------------


class OpenArm_ArmIK:
    def __init__(self, Unit_Test = False, Visualization = False):
        np.set_printoptions(precision=5, suppress=True, linewidth=200)

        self.Unit_Test = Unit_Test
        self.Visualization = Visualization

        # fixed cache file path
        #
        # Known issue (observed on pinocchio 3.9.0/conda-forge): a pin.Model built via
        # BuildFromMJCF, once pickled, reproducibly fails to unpickle in a *different*
        # process ("RuntimeError: input stream error") even though the write succeeded and
        # the file is non-empty -- 100% reproducible across repeated runs, not a one-off
        # truncated write. The G1 URDF-based cache in the original xr_teleoperate repo
        # doesn't appear to hit this, so it may be MJCF-parser-specific (possibly a frame
        # type pinocchio's serializer doesn't round-trip cleanly, e.g. the v1 model's
        # 'openarm_left_hand_tcp' style intermediate fixed-joint frames). Caching is
        # therefore likely a no-op in practice in some environments -- the load below falls
        # back to a full MJCF rebuild whenever the cache can't be read, so this never blocks
        # you, it just means you may always pay the "slow" load instead of getting the
        # intended speed-up. Worth re-checking if you upgrade pinocchio.
        self.cache_path = "openarm_bimanual_model_cache.pkl"

        if not self.Unit_Test:
            self.mjcf_path = '../assets/openarm/openarm_mujoco/v1/openarm_bimanual.xml'
        else:
            self.mjcf_path = '../../assets/openarm/openarm_mujoco/v1/openarm_bimanual.xml'

        # Try loading cache first. Fall back to a fresh rebuild on ANY failure (corrupt /
        # truncated file from an interrupted save, or a cache written by an incompatible
        # pinocchio build) instead of crashing -- this file is a pure speed optimization,
        # never the only copy of anything, so it's always safe to discard and rebuild.
        loaded_from_cache = False
        if os.path.exists(self.cache_path) and (not self.Visualization):
            logger_mp.info(f"[OpenArm_ArmIK] >>> Loading cached robot model: {self.cache_path}")
            try:
                self.robot, self.reduced_robot = self.load_cache()
                loaded_from_cache = True
            except Exception as e:
                logger_mp.warning(f"[OpenArm_ArmIK] Cache at {self.cache_path} is unreadable ({e}); deleting it and rebuilding from MJCF.")
                try:
                    os.remove(self.cache_path)
                except OSError:
                    pass

        if not loaded_from_cache:
            logger_mp.info("[OpenArm_ArmIK] >>> Loading MJCF (slow)...")
            self.robot = pin.RobotWrapper.BuildFromMJCF(self.mjcf_path)

            # Lock the gripper finger joints; only the 2x7 arm joints stay free for IK.
            self.mixed_jointsToLockIDs = [
                                            "openarm_left_finger_joint1",
                                            "openarm_left_finger_joint2",
                                            "openarm_right_finger_joint1",
                                            "openarm_right_finger_joint2",
                                        ]

            self.reduced_robot = self.robot.buildReducedRobot(
                list_of_joints_to_lock=self.mixed_jointsToLockIDs,
                reference_configuration=np.array([0.0] * self.robot.model.nq),
            )

            # No addFrame() needed: the v1 MJCF already defines 'openarm_left_hand_tcp' /
            # 'openarm_right_hand_tcp' at each gripper's tool-center-point.

            # Save cache (only after everything is built)
            if not os.path.exists(self.cache_path):
                self.save_cache()
                logger_mp.info(f">>> Cache saved to {self.cache_path}")

        # Creating Casadi models and data for symbolic computing
        self.cmodel = cpin.Model(self.reduced_robot.model)
        self.cdata = self.cmodel.createData()

        # Creating symbolic variables
        self.cq = casadi.SX.sym("q", self.reduced_robot.model.nq, 1)
        self.cTf_l = casadi.SX.sym("tf_l", 4, 4)
        self.cTf_r = casadi.SX.sym("tf_r", 4, 4)
        cpin.framesForwardKinematics(self.cmodel, self.cdata, self.cq)

        # Get the end-effector frame ID and define the error function
        self.L_hand_id = self.reduced_robot.model.getFrameId("openarm_left_hand_tcp")
        self.R_hand_id = self.reduced_robot.model.getFrameId("openarm_right_hand_tcp")

        self.translational_error = casadi.Function(
            "translational_error",
            [self.cq, self.cTf_l, self.cTf_r],
            [
                casadi.vertcat(
                    self.cdata.oMf[self.L_hand_id].translation - self.cTf_l[:3,3],
                    self.cdata.oMf[self.R_hand_id].translation - self.cTf_r[:3,3]
                )
            ],
        )
        self.rotational_error = casadi.Function(
            "rotational_error",
            [self.cq, self.cTf_l, self.cTf_r],
            [
                casadi.vertcat(
                    cpin.log3(self.cdata.oMf[self.L_hand_id].rotation @ self.cTf_l[:3,:3].T),
                    cpin.log3(self.cdata.oMf[self.R_hand_id].rotation @ self.cTf_r[:3,:3].T)
                )
            ],
        )

        # Defining the optimization problem
        self.opti = casadi.Opti()
        self.var_q = self.opti.variable(self.reduced_robot.model.nq)
        self.var_q_last = self.opti.parameter(self.reduced_robot.model.nq)   # for smooth
        self.param_tf_l = self.opti.parameter(4, 4)
        self.param_tf_r = self.opti.parameter(4, 4)
        self.translational_cost = casadi.sumsqr(self.translational_error(self.var_q, self.param_tf_l, self.param_tf_r))
        self.rotation_cost = casadi.sumsqr(self.rotational_error(self.var_q, self.param_tf_l, self.param_tf_r))
        # ------------------------------------------------------------------
        # Elbow/posture bias (redundancy resolution)
        # ------------------------------------------------------------------
        # A 7-DOF arm reaching a 6-DOF wrist target has one spare DOF: the elbow can swing
        # out to the side (or stay tucked in) while the wrist pose stays fixed -- exactly
        # the motion you get physically swinging your own elbow with your hand held still.
        # There is no sensor for this (Quest 3 hand tracking only sees wrist+fingers, never
        # the elbow), so it can't be tracked directly; the best we can do is bias the IK's
        # redundant solution toward a fixed, natural-looking reference posture instead of
        # pulling toward all-zeros. q=0 on joint4 (the elbow) is full extension -- a joint
        # *limit*, not a relaxed "elbow down" pose -- so regularizing toward zero actively
        # pushes the IK toward an extreme, unnatural-looking configuration. This reference
        # mirrors robot_arm.py's HOME_POSE_Q (elbow bent ~0.3 rad) for the same reason.
        self.q_natural_reference = np.array([0.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0] * 2)
        self.regularization_cost = casadi.sumsqr(self.var_q - self.q_natural_reference)
        self.smooth_cost = casadi.sumsqr(self.var_q - self.var_q_last)

        # Setting optimization constraints and goals
        self.opti.subject_to(self.opti.bounded(
            self.reduced_robot.model.lowerPositionLimit,
            self.var_q,
            self.reduced_robot.model.upperPositionLimit)
        )
        self.opti.minimize(50 * self.translational_cost + self.rotation_cost + 0.02 * self.regularization_cost + 0.1 * self.smooth_cost)

        opts = {
            # CasADi-level options
            'expand': True,
            'detect_simple_bounds': True,
            'calc_lam_p': False,  # https://github.com/casadi/casadi/wiki/FAQ:-Why-am-I-getting-%22NaN-detected%22in-my-optimization%3F
            'print_time': False,  # print or not
            # IPOPT solver options
            'ipopt.sb': 'yes',    # disable Ipopt's license message
            'ipopt.print_level': 0,
            'ipopt.max_iter': 30,
            'ipopt.tol': 1e-4,
            'ipopt.acceptable_tol': 5e-4,
            'ipopt.acceptable_iter': 5,
            'ipopt.warm_start_init_point': 'yes',
            'ipopt.derivative_test': 'none',
            'ipopt.jacobian_approximation': 'exact',
        }
        self.opti.solver("ipopt", opts)

        self.init_data = self.q_natural_reference.copy()
        # 3 taps instead of G1's 4 (still a "blessed" preset -- see weighted_moving_filter.py's
        # own demo/test, which compares exactly this set of window sizes) trades a bit of
        # smoothing for noticeably less added latency: at the default 30Hz teleop rate, each
        # extra tap is ~33ms of extra lag between your hand moving and the filtered IK output
        # reflecting it. Tighten further (or drop the filter) if you want even less lag and
        # don't mind more jitter; widen it back if the arm looks jittery/noisy instead.
        self.smooth_filter = WeightedMovingFilter(np.array([0.7, 0.2, 0.1]), 14)
        self.vis = None

        # ---------------------------------------------------------------
        # XR-wrist-pose -> OpenArm-base-frame calibration (RUN calibrate_wrist_frame.py).
        # ---------------------------------------------------------------
        # televuer's TeleVuerWrapper.get_tele_data() expresses left/right_wrist_pose in a
        # convention baked in for Unitree humanoids: it assumes a specific wrist axis
        # orientation per arm (see televuer/tv_wrapper.py T_TO_UNITREE_HUMANOID_*_ARM) and
        # that the IK origin sits near a humanoid waist (translated +0.15m x / +0.45m z from
        # the headset). None of that matches a stationary OpenArm bimanual stand, whose base
        # frame and 'hand_tcp' axis convention are whatever the CAD/MJCF says.
        #
        # Rather than fork the shared televuer submodule, fix the mismatch here with a fixed
        # SE3 calibration applied to each wrist target before solving IK. Left and right get
        # independent matrices since there's no guarantee the mismatch is symmetric.
        #
        # Don't hand-tune these by eye -- run `python calibrate_wrist_frame.py` (same
        # directory) with the headset on: it captures your wrist pose while you hold a
        # defined reference posture, compares it to the robot's own home-pose hand_tcp
        # orientation (computed via this class, so it's always in sync with q_natural_reference
        # above), and prints the two matrices to paste in here.
        self.frame_calibration_left = np.eye(4)
        self.frame_calibration_right = np.eye(4)

        if self.Visualization:
            # Initialize the Meshcat visualizer for visualization
            self.vis = MeshcatVisualizer(self.reduced_robot.model, self.reduced_robot.collision_model, self.reduced_robot.visual_model)
            self.vis.initViewer(open=True)
            self.vis.loadViewerModel("pinocchio")
            self.vis.displayFrames(True, frame_ids=[self.L_hand_id, self.R_hand_id], axis_length=0.15, axis_width=5)
            self.vis.display(pin.neutral(self.reduced_robot.model))

            # Enable the display of end effector target frames with short axis lengths and greater width.
            frame_viz_names = ['L_ee_target', 'R_ee_target']
            FRAME_AXIS_POSITIONS = (
                np.array([[0, 0, 0], [1, 0, 0],
                          [0, 0, 0], [0, 1, 0],
                          [0, 0, 0], [0, 0, 1]]).astype(np.float32).T
            )
            FRAME_AXIS_COLORS = (
                np.array([[1, 0, 0], [1, 0.6, 0],
                          [0, 1, 0], [0.6, 1, 0],
                          [0, 0, 1], [0, 0.6, 1]]).astype(np.float32).T
            )
            axis_length = 0.1
            axis_width = 20
            for frame_viz_name in frame_viz_names:
                self.vis.viewer[frame_viz_name].set_object(
                    mg.LineSegments(
                        mg.PointsGeometry(
                            position=axis_length * FRAME_AXIS_POSITIONS,
                            color=FRAME_AXIS_COLORS,
                        ),
                        mg.LineBasicMaterial(
                            linewidth=axis_width,
                            vertexColors=True,
                        ),
                    )
                )

    # Save both robot.model and reduced_robot.model
    def save_cache(self):
        data = {
            "robot_model": self.robot.model,
            "reduced_model": self.reduced_robot.model,
        }

        # Write to a temp file and rename into place (atomic on the same filesystem), so a
        # Ctrl+C or crash mid-dump can never leave a truncated/corrupt file at cache_path --
        # the load path that just had to recover from exactly that.
        tmp_path = self.cache_path + ".tmp"
        with open(tmp_path, "wb") as f:
            pickle.dump(data, f)
        os.replace(tmp_path, self.cache_path)

    # Load both robot.model and reduced_robot.model
    def load_cache(self):
        with open(self.cache_path, "rb") as f:
            data = pickle.load(f)

        robot = pin.RobotWrapper()
        robot.model = data["robot_model"]
        robot.data = robot.model.createData()

        reduced_robot = pin.RobotWrapper()
        reduced_robot.model = data["reduced_model"]
        reduced_robot.data = reduced_robot.model.createData()

        return robot, reduced_robot

    def scale_arms(self, human_left_pose, human_right_pose, human_arm_length=0.60, robot_arm_length=0.62):
        """robot_arm_length=0.62 is an approximate sum of OpenArm v1's link lengths
        (base->link1..link6->ee). Measure your actual reach and correct this."""
        scale_factor = robot_arm_length / human_arm_length
        robot_left_pose = human_left_pose.copy()
        robot_right_pose = human_right_pose.copy()
        robot_left_pose[:3, 3] *= scale_factor
        robot_right_pose[:3, 3] *= scale_factor
        return robot_left_pose, robot_right_pose

    def solve_ik(self, left_wrist, right_wrist, current_lr_arm_motor_q = None, current_lr_arm_motor_dq = None):
        if current_lr_arm_motor_q is not None:
            self.init_data = current_lr_arm_motor_q
        self.opti.set_initial(self.var_q, self.init_data)

        left_wrist = self.frame_calibration_left @ left_wrist
        right_wrist = self.frame_calibration_right @ right_wrist
        # left_wrist, right_wrist = self.scale_arms(left_wrist, right_wrist)
        if self.Visualization:
            self.vis.viewer['L_ee_target'].set_transform(left_wrist)   # for visualization
            self.vis.viewer['R_ee_target'].set_transform(right_wrist)  # for visualization

        self.opti.set_value(self.param_tf_l, left_wrist)
        self.opti.set_value(self.param_tf_r, right_wrist)
        self.opti.set_value(self.var_q_last, self.init_data) # for smooth

        try:
            sol = self.opti.solve()
            # sol = self.opti.solve_limited()

            sol_q = self.opti.value(self.var_q)
            self.smooth_filter.add_data(sol_q)
            sol_q = self.smooth_filter.filtered_data

            if current_lr_arm_motor_dq is not None:
                v = current_lr_arm_motor_dq * 0.0
            else:
                v = (sol_q - self.init_data) * 0.0

            self.init_data = sol_q

            sol_tauff = pin.rnea(self.reduced_robot.model, self.reduced_robot.data, sol_q, v, np.zeros(self.reduced_robot.model.nv))

            if self.Visualization:
                self.vis.display(sol_q)  # for visualization

            return sol_q, sol_tauff

        except Exception as e:
            logger_mp.error(f"ERROR in convergence, plotting debug info.{e}")

            sol_q = self.opti.debug.value(self.var_q)
            self.smooth_filter.add_data(sol_q)
            sol_q = self.smooth_filter.filtered_data

            if current_lr_arm_motor_dq is not None:
                v = current_lr_arm_motor_dq * 0.0
            else:
                v = (sol_q - self.init_data) * 0.0

            self.init_data = sol_q

            sol_tauff = pin.rnea(self.reduced_robot.model, self.reduced_robot.data, sol_q, v, np.zeros(self.reduced_robot.model.nv))

            logger_mp.error(f"sol_q:{sol_q} \nmotorstate: \n{current_lr_arm_motor_q} \nleft_pose: \n{left_wrist} \nright_pose: \n{right_wrist}")
            if self.Visualization:
                self.vis.display(sol_q)  # for visualization

            return current_lr_arm_motor_q, np.zeros(self.reduced_robot.model.nv)


if __name__ == "__main__":
    # Quick standalone check: feeds the IK solver a slow circular wrist trajectory and shows
    # the result in meshcat. No XR headset, no hardware, no CAN bus needed for this -- it's
    # the fastest way to confirm the model/IK plumbing works after you clone this project.
    arm_ik = OpenArm_ArmIK(Unit_Test=True, Visualization=True)

    # initial position, roughly in front of each gripper's resting pose
    L_tf_target = pin.SE3(
        pin.Quaternion(1, 0, 0, 0),
        np.array([0.3, 0.2, -0.2]),
    )
    R_tf_target = pin.SE3(
        pin.Quaternion(1, 0, 0, 0),
        np.array([0.3, -0.2, -0.2]),
    )

    rotation_speed = 0.005

    user_input = input("Please enter the start signal (enter 's' to start the subsequent program):\n")
    if user_input.lower() == 's':
        step = 0
        while True:
            if step <= 120:
                angle = rotation_speed * step
                L_quat = pin.Quaternion(np.cos(angle / 2), 0, np.sin(angle / 2), 0)  # y axis
                R_quat = pin.Quaternion(np.cos(angle / 2), 0, 0, np.sin(angle / 2))  # z axis
                L_tf_target.translation += np.array([0.001, 0.001, 0.001])
                R_tf_target.translation += np.array([0.001, -0.001, 0.001])
            else:
                angle = rotation_speed * (240 - step)
                L_quat = pin.Quaternion(np.cos(angle / 2), 0, np.sin(angle / 2), 0)
                R_quat = pin.Quaternion(np.cos(angle / 2), 0, 0, np.sin(angle / 2))
                L_tf_target.translation -= np.array([0.001, 0.001, 0.001])
                R_tf_target.translation -= np.array([0.001, -0.001, 0.001])

            L_tf_target.rotation = L_quat.toRotationMatrix()
            R_tf_target.rotation = R_quat.toRotationMatrix()

            arm_ik.solve_ik(L_tf_target.homogeneous, R_tf_target.homogeneous)

            step += 1
            if step > 240:
                step = 0
            time.sleep(0.01)
