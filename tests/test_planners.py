import random

import numpy as np
import pytest

from albert import bar, planners

OBSTACLES = [(0.0, 0.0, 1.0), (-2.0, 3.0, 0.8), (2.0, -3.0, 1.2)]
START, GOAL = (-3.0, -6.0), (3.0, 6.0)


@pytest.mark.parametrize("name", list(planners.PLANNERS))
def test_path_joins_start_and_goal_without_touching_obstacles(name):
    random.seed(0)
    planner = planners.PLANNERS[name](OBSTACLES)
    path = planners.shortcut(planner.find_path(START, GOAL), planner)
    assert path[0] == START and path[-1] == GOAL
    assert all(planner.segment_free(a, b) for a, b in zip(path, path[1:]))


def test_rrt_star_is_shorter_than_rrt():
    lengths = {}
    for cls in (planners.RRT, planners.RRTStar):
        random.seed(0)
        lengths[cls] = planners.arc_lengths(cls(OBSTACLES).find_path(START, GOAL))[-1]
    assert lengths[planners.RRTStar] < lengths[planners.RRT]


def test_resample_clamps_to_the_ends_of_the_path():
    path = [(0, 0), (1, 0), (1, 1)]
    np.testing.assert_allclose(
        planners.resample(path, [-1, 0.5, 1.5, 9]), [[0, 0], [0.5, 0], [1, 0.5], [1, 1]]
    )


def test_every_approach_pose_is_clear_of_the_counter():
    for spot in range(len(bar.SPOTS)):
        assert bar.clearance(bar.approach_pose(spot), bar.counter_circles()) > 0.3
