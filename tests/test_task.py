import numpy as np

from albert.task import path_reference


def test_reference_moves_past_a_sharp_corner():
    out, back = np.linspace(0.0, 1.0, 21), np.linspace(1.0, 0.0, 21)
    path = np.vstack([np.column_stack([out, out * 0]), np.column_stack([back, 0.3 - back * 0.3])])
    reference = path_reference(path, np.array([0.9, 0.04]), 10)
    assert reference[-1, 0] < 0.5  # already on the way back
