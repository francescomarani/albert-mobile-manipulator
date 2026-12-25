"""Run many deliveries and write one row per run to a CSV file.

Every ordered pair of bottle spots is one scenario. Each scenario runs with MPC alone
and with each path planner, in its own process.

Example: python scripts/benchmark.py --people 3 --scenarios 20
"""

import argparse
import csv
import os
import random
from dataclasses import asdict, fields
from itertools import permutations
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from albert import bar, planners
from albert.sim import World
from albert.task import Delivery, Result

METHODS = ["none", *planners.PLANNERS]
KEYS = ["method", "people", "source", "target", "seed"]


def run_one(job: dict) -> dict:
    """Simulate one delivery and return its row of the table."""
    random.seed(job["seed"])
    np.random.seed(job["seed"])
    world = World(bottle_spot=job["source"])
    world.add_moving_obstacles(job["people"], seed=job["seed"])
    planner = None if job["method"] == "none" else job["method"]
    try:
        result = Delivery(world, planner).run(job["source"], job["target"])
    finally:
        world.close()
    values = {k: round(v, 3) if isinstance(v, float) else v for k, v in asdict(result).items()}
    return job | values


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--people", type=int, default=0, help="number of moving obstacles")
    parser.add_argument("--scenarios", type=int, help="random subset of the 42 spot pairs")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=Path("results/benchmark.csv"))
    args = parser.parse_args()

    pairs = list(permutations(range(len(bar.SPOTS)), 2))
    if args.scenarios:
        pairs = random.Random(0).sample(pairs, args.scenarios)
    jobs = [
        dict(zip(KEYS, (method, args.people, source, target, seed)))
        for seed, (source, target) in enumerate(pairs)
        for method in METHODS
    ]
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    args.out.parent.mkdir(exist_ok=True)
    new_file = not args.out.exists()
    with args.out.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, KEYS + [f.name for f in fields(Result)])
        if new_file:
            writer.writeheader()
        with Pool(args.workers, maxtasksperchild=1) as pool:
            for i, row in enumerate(pool.imap(run_one, jobs), 1):
                writer.writerow(row)
                handle.flush()
                print(
                    f"{i}/{len(jobs)} {row['method']} {row['source']}->{row['target']}: "
                    f"{'ok' if row['success'] else row['failed_at']}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
