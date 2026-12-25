"""Draw the two figures in results/.

planners.png: the roadmap or tree of each planner and the path it finds.
driven_paths.png: the path the base drives during one delivery with each method.

Example: python scripts/figures.py
"""

import random
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Rectangle

from albert import bar, planners
from albert.sim import World
from albert.task import Delivery, axle

matplotlib.use("Agg")

RESULTS = Path(__file__).resolve().parents[1] / "results"
NAMES = {"none": "MPC alone", "prm": "PRM + MPC", "rrt": "RRT + MPC", "rrt_star": "RRT* + MPC"}
COLORS = {"none": "#555555", "prm": "#1f77b4", "rrt": "#d62728", "rrt_star": "#2ca02c"}
SOURCE, TARGET = 6, 1  # from behind the counter to a table on the other side of it


def floor_plan(axes, obstacles):
    """Walls, counter and the circles that planners and MPC avoid."""
    x, y = bar.ROOM_HALF_X, bar.ROOM_HALF_Y
    axes.add_patch(Rectangle((-x, -y), 2 * x, 2 * y, fill=False, lw=1.5))
    for circle_x, circle_y, radius in obstacles:
        axes.add_patch(Circle((circle_x, circle_y), radius, color="#d9d4cc"))
    (cx, cy), (sx, sy) = bar.COUNTER_CENTER, bar.COUNTER_SIZE[:2]
    axes.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color="#8a7560"))
    axes.set(xlim=(-x - 0.2, x + 0.2), ylim=(-y - 0.2, y + 0.2), aspect="equal")
    axes.set_xlabel("x [m]")


def markers(axes, start, goal):
    axes.plot(*start, "o", color="black", ms=7, label="start", zorder=5)
    axes.plot(*goal, "*", color="black", ms=11, label="goal", zorder=5)


def planner_figure(obstacles):
    """The same trip planned with PRM, RRT and RRT*."""
    start = tuple(map(float, axle(bar.approach_pose(SOURCE))))
    goal = tuple(map(float, axle(bar.approach_pose(TARGET))))
    figure, row = plt.subplots(1, 3, figsize=(10, 6.8), sharey=True)
    for axes, (name, planner_class) in zip(row, planners.PLANNERS.items(), strict=True):
        random.seed(0)
        planner = planner_class(obstacles)
        path = planners.shortcut(planner.find_path(start, goal), planner)
        length = planners.arc_lengths(path)[-1]
        floor_plan(axes, obstacles)
        axes.add_collection(LineCollection(planner.edges(), colors=COLORS[name], lw=0.4, alpha=0.4))
        axes.plot(*np.array(path).T, color="black", lw=2.2)
        markers(axes, start, goal)
        axes.set_title(f"{NAMES[name].removesuffix(' + MPC')}: {length:.1f} m path")
    row[0].set_ylabel("y [m]")
    figure.tight_layout()
    figure.savefig(RESULTS / "planners.png", dpi=150)


def drive(method):
    """Positions of the base during one delivery."""
    random.seed(0)
    world = World(bottle_spot=SOURCE)
    delivery = Delivery(world, None if method == "none" else method)
    track = []
    world.on_step.append(lambda: track.append(world.base_pose()[:2]))
    result = delivery.run(SOURCE, TARGET)
    world.close()
    print(f"{NAMES[method]}: {'delivered' if result.success else 'failed at ' + result.failed_at}")
    return np.array(track)


def driven_figure(obstacles):
    """What the base drives with each method on the same trip."""
    figure, axes = plt.subplots(figsize=(6, 6.4))
    floor_plan(axes, obstacles)
    for method, name in NAMES.items():
        axes.plot(*drive(method).T, color=COLORS[method], lw=1.6, label=name)
    for point, marker, size, label in (
        ((0.0, 0.0), "s", 7, "robot starts"),
        (bar.approach_pose(SOURCE)[:2], "o", 8, "picks up"),
        (bar.approach_pose(TARGET)[:2], "*", 12, "puts down"),
    ):
        axes.plot(*point, marker, color="black", ms=size, ls="none", label=label, zorder=5)
    axes.set(ylim=(-4.5, 5.0), ylabel="y [m]")
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3, frameon=False)
    figure.tight_layout()
    figure.savefig(RESULTS / "driven_paths.png", dpi=150, bbox_inches="tight")


def main():
    world = World()
    obstacles = world.obstacles
    world.close()
    planner_figure(obstacles)
    driven_figure(obstacles)


if __name__ == "__main__":
    main()
