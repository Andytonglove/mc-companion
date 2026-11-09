import numpy as np

from mc_rl.action_bins import (
    NEUTRAL_PITCH_HEAD,
    NEUTRAL_YAW_HEAD,
    PITCH_OPTIONS_DEG,
    YAW_OPTIONS_DEG,
    pitch_head,
    yaw_head,
)
from mc_rl.autoaim92 import auto_aim_92
from mc_rl.env import COMBAT_FEATURE_NAMES


def test_combat_bins_are_centred():
    assert list(YAW_OPTIONS_DEG) == [-15.0, -5.0, -1.0, 0.0, 1.0, 5.0, 15.0]
    assert list(PITCH_OPTIONS_DEG) == [-10.0, 0.0, 10.0]
    assert NEUTRAL_YAW_HEAD == 3
    assert NEUTRAL_PITCH_HEAD == 1


def test_yaw_head_quantizes_negatives_and_positives():
    assert yaw_head(-0.30) == 0
    assert yaw_head(-0.10) == 1
    assert yaw_head(-0.03) == 2
    assert yaw_head(0.0) == 3
    assert yaw_head(0.03) == 4
    assert yaw_head(0.10) == 5
    assert yaw_head(0.30) == 6


def test_pitch_head_quantizes():
    assert pitch_head(-0.10) == 0
    assert pitch_head(0.0) == 1
    assert pitch_head(0.10) == 2


def test_autoaim_uses_the_centred_layout():
    index = {name: i for i, name in enumerate(COMBAT_FEATURE_NAMES)}
    obs = np.zeros(len(COMBAT_FEATURE_NAMES), dtype=np.float32)
    action = np.zeros(9, dtype=np.int64)
    obs[index["yawError"]] = -0.30 / np.pi
    obs[index["pitchError"]] = 0.10 / (np.pi / 2)
    aimed = auto_aim_92(obs, action)
    assert aimed[2] == 0  # -15 degrees, not a no-op
    assert aimed[3] == 2  # +10 degrees
