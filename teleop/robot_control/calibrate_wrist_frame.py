"""
Computes frame_calibration_left / frame_calibration_right for OpenArm_ArmIK.

Why this exists: televuer reports your wrist pose in a convention baked in for Unitree
humanoids (see the long comment above OpenArm_ArmIK.frame_calibration_left in
robot_arm_ik.py). This script measures the actual mismatch instead of asking you to
eyeball it: it captures your real wrist pose while you hold a defined reference posture,
compares it to where OpenArm's own hand_tcp frame sits at its natural reference pose
(OpenArm_ArmIK.q_natural_reference -- computed via forward kinematics, so this is always
consistent with whatever that reference is, even if you change it later), and solves for
the fixed transform that maps one to the other.

Usage:
    python calibrate_wrist_frame.py
Put the headset on first, connect to the printed Vuer URL, and click "Virtual Reality"
before pressing Enter at the prompt below.
"""
import time
import numpy as np
import pinocchio as pin
import logging_mp
logger_mp = logging_mp.getLogger(__name__)

from robot_arm_ik import OpenArm_ArmIK
from televuer import TeleVuerWrapper

REFERENCE_POSE_INSTRUCTIONS = """
Hold BOTH arms out in front of you at chest height:
  - forearms roughly parallel to the floor, elbows comfortably bent (not locked straight)
  - palms facing DOWN toward the floor
  - fingers pointing straight ahead, away from your body
Hold steady (a couple seconds of small natural tremor is fine, this is averaged out).
"""

NUM_SAMPLES = 60       # ~2s at 30Hz
SAMPLE_PERIOD = 1.0 / 30.0


def average_se3(poses):
    """Average a list of 4x4 SE3 matrices: arithmetic mean for translation, chordal L2 mean
    (average then re-project onto SO(3) via SVD) for rotation."""
    translations = np.mean([p[:3, 3] for p in poses], axis=0)
    rot_mean = np.mean([p[:3, :3] for p in poses], axis=0)
    U, _, Vt = np.linalg.svd(rot_mean)
    R = U @ Vt
    if np.linalg.det(R) < 0:  # guard against a reflection coming out of the SVD
        U[:, -1] *= -1
        R = U @ Vt
    out = np.eye(4)
    out[:3, :3] = R
    out[:3, 3] = translations
    return out


def home_tcp_pose(ik: OpenArm_ArmIK, hand_id: int) -> np.ndarray:
    pin.forwardKinematics(ik.reduced_robot.model, ik.reduced_robot.data, ik.q_natural_reference)
    pin.updateFramePlacements(ik.reduced_robot.model, ik.reduced_robot.data)
    return ik.reduced_robot.data.oMf[hand_id].homogeneous


def format_matrix(name: str, m: np.ndarray) -> str:
    rows = ",\n        ".join("[" + ", ".join(f"{v:+.6f}" for v in row) + "]" for row in m)
    return f"self.{name} = np.array([\n        {rows},\n    ])"


if __name__ == "__main__":
    ik = OpenArm_ArmIK(Unit_Test=True, Visualization=False)
    P_home_left = home_tcp_pose(ik, ik.L_hand_id)
    P_home_right = home_tcp_pose(ik, ik.R_hand_id)

    tv_wrapper = TeleVuerWrapper(use_hand_tracking=True, display_mode="pass-through", zmq=False, webrtc=False)

    try:
        print(REFERENCE_POSE_INSTRUCTIONS)
        input("Connect the headset to the Vuer URL above, hold the pose, then press Enter to capture...\n")

        left_samples, right_samples = [], []
        for _ in range(NUM_SAMPLES):
            tele_data = tv_wrapper.get_tele_data()
            left_samples.append(tele_data.left_wrist_pose)
            right_samples.append(tele_data.right_wrist_pose)
            time.sleep(SAMPLE_PERIOD)

        P_captured_left = average_se3(left_samples)
        P_captured_right = average_se3(right_samples)

        # Solve T_calib @ P_captured = P_home  =>  T_calib = P_home @ inv(P_captured)
        T_calib_left = P_home_left @ np.linalg.inv(P_captured_left)
        T_calib_right = P_home_right @ np.linalg.inv(P_captured_right)

        print("\nCaptured. Paste these into OpenArm_ArmIK.__init__ in robot_arm_ik.py,")
        print("replacing the frame_calibration_left / frame_calibration_right lines:\n")
        print(format_matrix("frame_calibration_left", T_calib_left))
        print()
        print(format_matrix("frame_calibration_right", T_calib_right))
        print("\nThen re-run teleop_arm.py and check that resting in the same reference")
        print("pose now drives the (simulated) gripper to roughly its home orientation.")
    finally:
        tv_wrapper.close()
