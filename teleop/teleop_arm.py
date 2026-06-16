import time
import argparse
import threading
import numpy as np
import logging_mp
logging_mp.basicConfig(level=logging_mp.INFO)
logger_mp = logging_mp.getLogger(__name__)

import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from televuer import TeleVuerWrapper
from teleop.robot_control.robot_arm_ik import OpenArm_ArmIK
from teleop.robot_control.robot_arm import OpenArm_ArmController, OpenArm_Num_Arm_Joints
from teleop.robot_control.robot_gripper import PinchGripperRetargeting
from teleop.utils.episode_writer import EpisodeWriter
from sshkeyboard import listen_keyboard, stop_listening

# ---------------------------------------------------------------------------
# This is the OpenArm equivalent of teleop_hand_and_arm.py. Compared to that script, this
# one currently does NOT have:
#   - a --sim/--real switch: OpenArm_ArmController only has a MuJoCo backend right now (see
#     robot_control/robot_arm.py's module docstring for the plan to add a SocketCAN backend).
#   - a head/wrist camera pipeline (teleimager): nothing is mounted yet. --display-mode
#     defaults to "pass-through" so the headset just shows real-world passthrough while you
#     teleoperate the simulated arms; add the teleimager submodule back in once you have
#     cameras to stream.
#   - motion-mode / legged-locomotion handling, IPC server, multi-label recording: dropped
#     because OpenArm is a stationary bimanual arm, not a legged humanoid. Add back the bits
#     you need by diffing against the original teleop_hand_and_arm.py.
# ---------------------------------------------------------------------------

# state transition (same shape as the original script's state machine, motion-mode bits removed)
START          = False  # Enable to start robot following VR user motion
STOP           = False  # Enable to begin system exit procedure
READY          = False  # Ready to (1) enter START state, (2) enter RECORD_RUNNING state
RECORD_RUNNING = False  # True if [Recording]
RECORD_TOGGLE  = False  # Toggle recording state


def on_press(key):
    global STOP, START, RECORD_TOGGLE
    if key == 'r':
        START = True
    elif key == 'q':
        START = False
        STOP = True
    elif key == 's' and START:
        RECORD_TOGGLE = True
    else:
        logger_mp.warning(f"[on_press] {key} was pressed, but no action is defined for this key.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--frequency', type=float, default=30.0, help="control and record's frequency")
    parser.add_argument('--input-mode', type=str, choices=['hand', 'controller'], default='hand', help='Select XR device input tracking source')
    parser.add_argument('--display-mode', type=str, choices=['immersive', 'ego', 'pass-through'], default='pass-through', help='Select XR device display mode (no head camera is wired up yet, so pass-through is the sane default)')
    parser.add_argument('--headless', action='store_true', help='Disable the MuJoCo viewer window (e.g. for running on a machine without a display)')
    parser.add_argument('--record', action='store_true', help='Enable data recording mode')
    parser.add_argument('--task-dir', type=str, default='./utils/data/', help='path to save data')
    parser.add_argument('--task-name', type=str, default='pick cube', help='task file name for recording')
    parser.add_argument('--task-goal', type=str, default='pick up cube.', help='task goal for recording at json file')
    parser.add_argument('--task-desc', type=str, default='task description', help='task description for recording at json file')
    parser.add_argument('--task-steps', type=str, default='step1: do this; step2: do that;', help='task steps for recording at json file')
    args = parser.parse_args()
    logger_mp.info(f"args: {args}")

    try:
        # televuer_wrapper: obtain hand/controller pose data from the XR device.
        # binocular/img_shape only matter for immersive/ego display modes (unused images here).
        tv_wrapper = TeleVuerWrapper(use_hand_tracking=args.input_mode == "hand",
                                     binocular=True,
                                     img_shape=(480, 640),
                                     display_mode=args.display_mode,
                                     zmq=False,
                                     webrtc=False,
                                     )

        listen_keyboard_thread = threading.Thread(target=listen_keyboard,
                                                  kwargs={"on_press": on_press, "until": None, "sequential": False},
                                                  daemon=True)
        listen_keyboard_thread.start()

        arm_ik = OpenArm_ArmIK()
        arm_ctrl = OpenArm_ArmController(headless=args.headless)
        gripper_retargeting = PinchGripperRetargeting()

        if args.record:
            recorder = EpisodeWriter(task_dir=os.path.join(args.task_dir, args.task_name),
                                     task_goal=args.task_goal,
                                     task_desc=args.task_desc,
                                     task_steps=args.task_steps,
                                     frequency=args.frequency,
                                     rerun_log=not args.headless)

        logger_mp.info("----------------------------------------------------------------")
        logger_mp.info("🟢  Press [r] to start syncing the robot with your movements.")
        if args.record:
            logger_mp.info("🟡  Press [s] to START or SAVE recording (toggle cycle).")
        else:
            logger_mp.info("🔵  Recording is DISABLED (run with --record to enable).")
        logger_mp.info("🔴  Press [q] to stop and exit the program.")
        READY = True
        while not START and not STOP:
            time.sleep(0.033)

        logger_mp.info("---------------------🚀start Tracking🚀-------------------------")
        arm_ctrl.speed_gradual_max()
        while not STOP:
            start_time = time.time()

            if args.record and RECORD_TOGGLE:
                RECORD_TOGGLE = False
                if not RECORD_RUNNING:
                    if recorder.create_episode():
                        RECORD_RUNNING = True
                    else:
                        logger_mp.error("Failed to create episode. Recording not started.")
                else:
                    RECORD_RUNNING = False
                    recorder.save_episode()

            tele_data = tv_wrapper.get_tele_data()

            if args.input_mode == "hand":
                # Fist = closed, open palm = open (squeeze), not pinch -- see robot_gripper.py.
                left_gripper_value = gripper_retargeting.from_squeeze_value(tele_data.left_hand_squeezeValue)
                right_gripper_value = gripper_retargeting.from_squeeze_value(tele_data.right_hand_squeezeValue)
            else:
                left_gripper_value = gripper_retargeting.from_trigger_value(tele_data.left_ctrl_triggerValue)
                right_gripper_value = gripper_retargeting.from_trigger_value(tele_data.right_ctrl_triggerValue)
            arm_ctrl.ctrl_dual_gripper(left_gripper_value, right_gripper_value)

            current_lr_arm_q = arm_ctrl.get_current_dual_arm_q()
            current_lr_arm_dq = arm_ctrl.get_current_dual_arm_dq()

            sol_q, sol_tauff = arm_ik.solve_ik(tele_data.left_wrist_pose, tele_data.right_wrist_pose, current_lr_arm_q, current_lr_arm_dq)
            arm_ctrl.ctrl_dual_arm(sol_q, sol_tauff)

            if args.record:
                READY = recorder.is_ready()
                if RECORD_RUNNING:
                    current_lr_gripper_q = arm_ctrl.get_current_dual_gripper_q()
                    states = {
                        "left_arm":  {"qpos": current_lr_arm_q[:7].tolist(),  "qvel": [], "torque": []},
                        "right_arm": {"qpos": current_lr_arm_q[-7:].tolist(), "qvel": [], "torque": []},
                        "left_ee":   {"qpos": [float(current_lr_gripper_q[0])], "qvel": [], "torque": []},
                        "right_ee":  {"qpos": [float(current_lr_gripper_q[1])], "qvel": [], "torque": []},
                        "body": {"qpos": []},
                    }
                    actions = {
                        "left_arm":  {"qpos": sol_q[:7].tolist(),  "qvel": [], "torque": []},
                        "right_arm": {"qpos": sol_q[-7:].tolist(), "qvel": [], "torque": []},
                        "left_ee":   {"qpos": [left_gripper_value],  "qvel": [], "torque": []},
                        "right_ee":  {"qpos": [right_gripper_value], "qvel": [], "torque": []},
                        "body": {"qpos": []},
                    }
                    # colors/depths intentionally empty: no camera service wired up yet (see
                    # module docstring above). Plug in teleimager + an ImageClient the same
                    # way the original teleop_hand_and_arm.py does once you have cameras.
                    recorder.add_item(colors={}, depths={}, states=states, actions=actions)

            current_time = time.time()
            sleep_time = max(0, (1 / args.frequency) - (current_time - start_time))
            time.sleep(sleep_time)

    except KeyboardInterrupt:
        logger_mp.info("⛔ KeyboardInterrupt, exiting program...")
    except Exception:
        import traceback
        logger_mp.error(traceback.format_exc())
    finally:
        try:
            arm_ctrl.ctrl_dual_arm_go_home()
        except Exception as e:
            logger_mp.error(f"Failed to ctrl_dual_arm_go_home: {e}")

        try:
            stop_listening()
            listen_keyboard_thread.join()
        except Exception as e:
            logger_mp.error(f"Failed to stop keyboard listener: {e}")

        try:
            tv_wrapper.close()
        except Exception as e:
            logger_mp.error(f"Failed to close televuer wrapper: {e}")

        try:
            arm_ctrl.close()
        except Exception as e:
            logger_mp.error(f"Failed to close arm controller: {e}")

        try:
            if args.record:
                recorder.close()
        except Exception as e:
            logger_mp.error(f"Failed to close recorder: {e}")
        logger_mp.info("✅ Finally, exiting program.")
        exit(0)
