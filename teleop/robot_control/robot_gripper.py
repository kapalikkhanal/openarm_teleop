import numpy as np

# ---------------------------------------------------------------------------
# Maps XR hand/controller signals to a gripper open/closed command in [0.0, 1.0].
#
# This mirrors the role of robot_hand_unitree.py's Dex1_1 gripper path in the original
# repo, kept as its own tiny module (rather than inlined in teleop_arm.py) so it's an
# obvious place to extend later -- e.g. per-hand deadbands, or eventually a real
# dexterous-hand retargeting (see robot_control/hand_retargeting.py and the
# dex-retargeting submodule in the original xr_teleoperate repo, neither of which are
# vendored here since OpenArm currently uses parallel grippers, not a multi-fingered hand).
#
# Why squeeze (fist), not pinch: televuer's TeleData carries both *_hand_pinchValue
# (index-to-thumb distance) and *_hand_squeezeValue (0.0-1.0 "degree of hand squeeze" --
# i.e. how closed a fist you're making). A parallel gripper's open/closed motion maps onto
# "make a fist to close it / open your palm to open it" (squeeze), not "pinch your fingers
# together" -- so from_squeeze_value is the one to use for a gripper end-effector. Pinch is
# kept around since it's still the right signal if you ever add a true multi-fingered hand
# where pinching is a distinct, meaningful gesture from squeezing.
# ---------------------------------------------------------------------------


class PinchGripperRetargeting:
    def __init__(self, pinch_open_value=10.0, pinch_closed_value=0.0):
        """
        :param pinch_open_value: televuer's *_hand_pinchValue when the hand is fully open
            (TeleVuerWrapper reports ~10.0 when not pinching).
        :param pinch_closed_value: televuer's *_hand_pinchValue when index and thumb touch
            (~0.0, fully pinched).
        """
        self.pinch_open_value = pinch_open_value
        self.pinch_closed_value = pinch_closed_value

    def from_squeeze_value(self, squeeze_value: float) -> float:
        """Convert a TeleData.left/right_hand_squeezeValue (already 0.0=open hand ->
        1.0=full fist) into a gripper command in [0, 1]. This is the one to use for a
        parallel gripper driven by hand tracking."""
        return float(np.clip(squeeze_value, 0.0, 1.0))

    def from_pinch_value(self, pinch_value: float) -> float:
        """Convert a TeleData.left/right_hand_pinchValue into a gripper command in [0, 1]."""
        span = self.pinch_open_value - self.pinch_closed_value
        if span == 0:
            return 0.0
        normalized = (self.pinch_open_value - pinch_value) / span
        return float(np.clip(normalized, 0.0, 1.0))

    def from_trigger_value(self, trigger_value: float, trigger_open_value=10.0, trigger_closed_value=0.0) -> float:
        """Convert a TeleData.left/right_ctrl_triggerValue into a gripper command in [0, 1]."""
        span = trigger_open_value - trigger_closed_value
        if span == 0:
            return 0.0
        normalized = (trigger_open_value - trigger_value) / span
        return float(np.clip(normalized, 0.0, 1.0))
