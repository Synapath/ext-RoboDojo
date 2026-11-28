import numpy as np
from scipy.spatial.transform import Rotation

from env.reward_manager.charger_retention import RetentionWindow


def test_requires_full_contiguous_second_and_keeps_earlier_window():
    window = RetentionWindow(0.004)
    position, rotation = np.zeros(3), Rotation.identity()
    for tick in range(0, 250, 10):
        window.update(tick, True, position, rotation)
    assert not window.ever_passed
    assert window.update(250, True, position, rotation) == 1.0
    assert window.update(260, False, position, rotation) == 0
    assert window.ever_passed


def test_discontinuity_drift_rotation_or_contact_restarts_window():
    window = RetentionWindow(0.004)
    pos, rot = np.zeros(3), Rotation.identity()
    for tick in range(0, 100, 10):
        window.update(tick, True, pos, rot)
    assert window.update(110, True, pos, rot) == 0
    assert window.update(120, True, pos + 0.003, rot) == 0
    assert window.update(130, True, pos + 0.003, Rotation.from_euler("x", 4, degrees=True)) == 0
    assert window.update(140, False, pos, rot) == 0
    assert window.update(150, True, pos, rot) == 0
    assert not window.ever_passed
