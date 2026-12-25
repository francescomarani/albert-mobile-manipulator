"""Run one delivery and report where the bottle ended up.

Example: python scripts/run.py --planner rrt_star --target 2 --gui
"""

import argparse
import random
import sys

import numpy as np

from albert import bar, planners
from albert.sim import World
from albert.task import Delivery


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    spots = range(len(bar.SPOTS))
    parser.add_argument(
        "--planner",
        choices=["none", *planners.PLANNERS],
        default="none",
        help="path planner for the base; none uses MPC alone (default)",
    )
    parser.add_argument("--source", type=int, choices=spots, default=0, help="bottle spot, 0-6")
    parser.add_argument("--target", type=int, choices=spots, default=4, help="delivery spot, 0-6")
    parser.add_argument("--people", type=int, default=0, help="number of moving obstacles (max 5)")
    parser.add_argument("--seed", type=int, default=0, help="seed of planners and obstacles")
    parser.add_argument("--gui", action="store_true", help="open the PyBullet window")
    parser.add_argument("--gif", help="record the run to this GIF file")
    args = parser.parse_args(argv)
    if args.source == args.target:
        parser.error("--source and --target must differ")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    world = World(bottle_spot=args.source, gui=args.gui)
    world.add_moving_obstacles(args.people, seed=args.seed)
    planner = None if args.planner == "none" else args.planner
    delivery = Delivery(world, planner, draw_paths=bool(args.gui or args.gif))
    recorder = None
    if args.gif:
        from albert.camera import Recorder

        recorder = Recorder(world)
    result = delivery.run(args.source, args.target)
    if recorder:
        recorder.save(args.gif)
    world.close()

    outcome = "delivered" if result.success else f"failed at {result.failed_at}"
    print(f"Result: {outcome}")
    print(f"  bottle to target   {result.bottle_error_m:.3f} m")
    print(f"  planning time      {result.planning_time_s:.2f} s")
    print(f"  first trip         {result.distance_m:.2f} m in {result.drive_time_s:.1f} s")
    print(f"  steps in contact   {result.contact_steps}")
    return 0 if result.success else 1


if __name__ == "__main__":
    sys.exit(main())
