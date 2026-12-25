"""Layout of the bar: furniture, bottle spots and the obstacle model.

Pure data and geometry, no simulator. Every obstacle is a circle ``(x, y, radius)``,
which the planners and the MPC share.
"""

from pathlib import Path

import numpy as np

MODELS = Path(__file__).resolve().parents[1] / "models"

ROOM_HALF_X = 5.0  # [m]
ROOM_HALF_Y = 10.0  # [m]
WALL_HEIGHT = 1.0  # [m]

COUNTER_CENTER = (2.0, 0.0)  # [m]
COUNTER_SIZE = (0.6, 5.0, 0.8)  # length x, length y, height [m]

# Where a bottle can stand or be delivered: position of its base [m] and the heading [rad]
# from which the robot serves it, square to the counter or away from the chairs.
SPOTS = [
    ((-1.55, 1.0, 0.75), np.pi),  # 0: table in the middle of the room
    ((-1.9, -2.55, 0.75), -np.pi / 2),  # 1: table with one chair
    ((-1.65, 5.65, 0.75), np.pi / 2),  # 2: table with three chairs, far left
    ((2.55, 6.75, 0.75), 0.0),  # 3: table with three chairs, far right
    ((2.55, -4.75, 0.75), 0.0),  # 4: table with three chairs, near right
    ((1.8, -2.25, 0.8), 0.0),  # 5: right end of the counter
    ((2.2, 2.25, 0.8), np.pi),  # 6: left end of the counter, served from behind
]
APPROACH_DISTANCE = 0.8  # bottle to where the drive to it ends [m]

# Table centre and the sides that have a chair. The side where the robot serves stays
# free: the base is too wide to reach the bottle between two chairs.
TABLES = [
    ((-2.0, 1.0), ()),
    ((-2.0, -3.0), ("south",)),
    ((-2.0, 6.0), ("north", "west", "east")),
    ((3.0, 7.0), ("north", "south", "east")),
    ((3.0, -5.0), ("north", "south", "east")),
]
# Side of a table: offset of the chair [m] and its yaw [rad].
CHAIR_SIDES = {
    "north": ((0.0, 0.5), 0.0),
    "south": ((0.0, -0.5), np.pi),
    "west": ((-0.5, 0.0), np.pi / 2),
    "east": ((0.5, 0.0), -np.pi / 2),
}
STOOLS = [(1.3, -1.0), (1.3, 0.0), (1.3, 1.0)]  # [m]
CABINET = (4.65, 0.0)  # [m]


def counter_circles(radius: float = 0.38, spacing: float = 0.45) -> list[tuple]:
    """Cover the long, thin counter with a row of circles."""
    x, y = COUNTER_CENTER
    half = COUNTER_SIZE[1] / 2 - radius / 2
    return [(x, y + dy, radius) for dy in np.arange(-half, half + 1e-9, spacing)]


def approach_pose(spot: int) -> np.ndarray:
    """Pose ``[x, y, heading]`` in front of a spot, where the drive to it ends."""
    (x, y, _), heading = SPOTS[spot]
    back = APPROACH_DISTANCE
    return np.array([x - back * np.cos(heading), y - back * np.sin(heading), heading])


def clearance(point, obstacles) -> float:
    """Distance from a point [m] to the closest obstacle surface or wall."""
    x, y = point[0], point[1]
    wall = min(ROOM_HALF_X - abs(x), ROOM_HALF_Y - abs(y))
    circles = np.asarray(obstacles, float).reshape(-1, 3)
    if len(circles) == 0:
        return float(wall)
    return float(min(wall, np.min(np.hypot(circles[:, 0] - x, circles[:, 1] - y) - circles[:, 2])))
