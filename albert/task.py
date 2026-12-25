"""The delivery: drive to the bottle, grasp it, carry it, put it down."""

import time
from dataclasses import dataclass

import numpy as np

from albert import bar, planners
from albert.mpc import ArmMPC, BaseMPC
from albert.sim import AXLE_OFFSET, DT, World

HORIZON_DIRECT = 60  # steps, MPC alone has to see the way by itself
HORIZON_TRACKING = 25  # steps
LOOKAHEAD = 1.5  # length of path given to the MPC [m]
DRIVE_TIMEOUT = 60.0  # [s]
CORNER_CUT = 0.25  # [m]
TURN_TIME = 2.0  # [s] without progress before turning on the spot towards the path
STALL_TIME = 10.0  # [s] without progress counts as stuck
STALL_DISTANCE = 0.2  # [m]
GOAL_TOLERANCE = 0.1  # [m]
PARKED_SPEED = 0.15  # [m/s]
HEADING_TOLERANCE = 0.03  # [rad]

DOCK_DISTANCE = 0.53  # bottle to base while the arm works, within the arm's reach [m]
DOCK_SPEED = 0.3  # [m/s]
GRASP_BACKOFF = 0.1  # hand frame behind the bottle axis [m]
GRASP_HEIGHT = 0.13  # hand above the bottle base, above its centre of mass [m]
ABOVE_HEIGHT = 0.3  # [m]
LIFT_HEIGHT = 0.4  # [m]
RETREAT = 0.12  # the open hand slides in and out along the fingers [m]
HAND_SPEED = 0.2  # along a straight line [m/s]
ARM_TOLERANCE = 0.01  # [m]
JOINT_TOLERANCE = 0.03  # [rad], so that the hand is level, not only in place
ARM_TIMEOUT = 6.0  # [s]
GRIPPER_TIME = 1.0  # [s]

PLACED_TOLERANCE = 0.1  # horizontal distance from the target [m]
UPRIGHT_TOLERANCE = np.radians(10)


@dataclass
class Result:
    """Outcome of one delivery, measured in the simulator."""

    success: bool = False
    failed_at: str = ""
    bottle_error_m: float = float("nan")
    planning_time_s: float = 0.0
    path_length_m: float = 0.0  # planned, first trip
    distance_m: float = 0.0  # driven, first trip
    drive_time_s: float = 0.0  # simulated, first trip
    task_time_s: float = 0.0  # simulated, whole task
    contact_steps: int = 0  # control steps with the robot touching furniture or a person


def axle(pose) -> np.ndarray:
    """Position of the wheel axle for a ``[x, y, heading]`` pose of the robot centre."""
    return pose[:2] - AXLE_OFFSET * np.array([np.cos(pose[2]), np.sin(pose[2])])


def path_reference(path: np.ndarray, position, horizon: int) -> np.ndarray:
    """The next ``LOOKAHEAD`` metres of a densely sampled path, one point per step.

    Where a path turns back sharply, both of its branches are near the robot. The later
    one is taken, so that the reference never waits for the robot to reach the corner.
    """
    gaps = np.linalg.norm(path - position, axis=1)
    closest = int(np.flatnonzero(gaps <= gaps.min() + CORNER_CUT)[-1])
    start = planners.arc_lengths(path)[closest]
    return planners.resample(path, start + np.linspace(0.0, LOOKAHEAD, horizon + 1))


class Delivery:
    """Runs the task in a world, with MPC alone or with a path planner and MPC."""

    def __init__(self, world: World, planner: str | None = None, draw_paths: bool = False):
        self.world = world
        self.planner_name = planner
        self.draw_paths = draw_paths
        self.result = Result()
        self.planner = None
        horizon = HORIZON_TRACKING if planner else HORIZON_DIRECT
        self.new_base_mpc = lambda: BaseMPC(DT, horizon, world.obstacles, axle_offset=AXLE_OFFSET)
        self.arm = ArmMPC(DT, (world.q_min, world.q_max), world.qd_max)
        self.path: list = []

    # Base -------------------------------------------------------------------

    def plan(self, goal) -> np.ndarray | None:
        """Densely sampled path from the robot to ``goal``, or None without one."""
        start_time = time.perf_counter()
        if self.planner is None:
            self.planner = planners.PLANNERS[self.planner_name](self.world.obstacles)
        start = tuple(map(float, axle(self.world.base_pose())))  # the point the MPC tracks
        path = self.planner.find_path(start, tuple(map(float, axle(goal))))
        if path:
            path = planners.shortcut(path, self.planner)
        self.result.planning_time_s += time.perf_counter() - start_time
        if not path:
            return None
        length = planners.arc_lengths(path)[-1]
        return planners.resample(path, np.linspace(0.0, length, int(length / 0.05) + 2))

    def drive_to(self, goal: np.ndarray, first_trip: bool) -> bool:
        """Drive to a parking pose, along a planned path if there is a planner."""
        path = None
        if self.planner_name:
            path = self.plan(goal)
            if path is None:
                return False
            self.path = path
            if self.draw_paths:
                self.world.draw_path(path[::3])
            if first_trip:
                self.result.path_length_m = float(planners.arc_lengths(path)[-1])
        mpc = self.new_base_mpc()  # the last trip's solution is a bad first guess for this one
        self.world.hold_arm()
        start_time = self.world.time
        position = self.world.base_pose()[:2]
        parking = axle(goal)
        anchor, anchor_time = position, start_time  # to notice that the robot is stuck
        turn_time = start_time
        if path is not None:
            self.face(path)
        while (
            np.linalg.norm(axle(self.world.base_pose()) - parking) > GOAL_TOLERANCE
            or self.world.base_speed() > PARKED_SPEED
        ):
            if np.linalg.norm(position - anchor) > STALL_DISTANCE:
                anchor, anchor_time, turn_time = position, self.world.time, self.world.time
            if path is not None and self.world.time - turn_time > TURN_TIME:
                self.face(path)
                turn_time = self.world.time
            stalled = self.world.time - anchor_time > STALL_TIME
            if stalled or self.world.time - start_time > DRIVE_TIMEOUT:
                return False
            state = self.world.base_pose()
            if path is None:
                reference = parking
            else:
                reference = path_reference(path, axle(state), mpc.horizon)
            moving = [o.state() for o in self.world.moving]
            moving.sort(key=lambda m: np.linalg.norm(m[:2] - state[:2]))
            self.world.drive(*mpc.solve(state, reference, moving))
            self.world.step()
            new_position = self.world.base_pose()[:2]
            if first_trip:
                self.result.distance_m += float(np.linalg.norm(new_position - position))
            position = new_position
            self.result.contact_steps += self.world.touching_furniture()
        if first_trip:
            self.result.drive_time_s = self.world.time - start_time
        return True

    def face(self, path: np.ndarray):
        """Turn on the spot towards the path ahead.

        The MPC only looks a short way ahead, so it can drive into furniture or stop when
        the path starts behind the robot or turns back sharply.
        """
        position = axle(self.world.base_pose())
        ahead = path_reference(path, position, 1)[-1] - position
        if np.linalg.norm(ahead) > GOAL_TOLERANCE:
            self.turn_to(float(np.arctan2(ahead[1], ahead[0])))

    def turn_to(self, heading: float):
        """Turn on the spot to face the bottle."""
        for _ in range(int(10.0 / DT)):
            error = heading - self.world.base_pose()[2]
            error = np.arctan2(np.sin(error), np.cos(error))
            if abs(error) < HEADING_TOLERANCE:
                break
            self.world.drive(0.0, float(np.clip(2.0 * error, -BaseMPC.W_MAX, BaseMPC.W_MAX)))
            self.world.step()
        self.wait(0.5)

    def dock(self, spot, distance: float) -> float:
        """Face the bottle and drive straight until it is ``distance`` metres away.

        Returns the heading at the end. The arm cannot reach much further than
        ``DOCK_DISTANCE``, so the drive's tolerance is too coarse on its own.
        """
        to_spot = np.array(spot[:2]) - axle(self.world.base_pose())
        heading = float(np.arctan2(to_spot[1], to_spot[0]))
        self.turn_to(heading)
        direction = np.array([np.cos(heading), np.sin(heading)])
        for _ in range(int(10.0 / DT)):
            pose = self.world.base_pose()
            error = float(np.dot(np.array(spot[:2]) - pose[:2], direction)) - distance
            if abs(error) < 0.01 and self.world.base_speed() < 0.02:
                break
            turn = np.arctan2(np.sin(heading - pose[2]), np.cos(heading - pose[2]))
            self.world.drive(float(np.clip(1.5 * error, -DOCK_SPEED, DOCK_SPEED)), 2.0 * turn)
            self.world.step()
        self.wait(0.5)
        return float(self.world.base_pose()[2])

    # Arm --------------------------------------------------------------------

    def wait(self, seconds: float):
        """Stand still."""
        for _ in range(int(seconds / DT)):
            self.world.drive(0.0, 0.0)
            self.world.step()

    def track(self, q_target) -> None:
        """One control step of the arm MPC towards ``q_target``."""
        _, velocity = self.arm.solve(*self.world.arm_state(), q_target)
        self.world.move_arm(velocity)
        self.world.step()

    def reach(self, position, q_target) -> bool:
        """Move the arm to ``q_target``, which puts the hand at ``position``."""
        reached = False
        for _ in range(int(ARM_TIMEOUT / DT)):
            self.track(q_target)
            near = np.linalg.norm(self.world.hand_position() - position) < ARM_TOLERANCE
            if near and np.max(np.abs(self.world.arm_state()[0] - q_target)) < JOINT_TOLERANCE:
                reached = True
                break
        self.world.hold_arm()
        return reached

    def handle_bottle(self, spot, heading: float, grasp: bool) -> None:
        """Pick the bottle up at a spot, or put it down there."""
        forward = np.array([np.cos(heading), np.sin(heading), 0.0])
        behind = spot - GRASP_BACKOFF * forward
        up = np.array([0.0, 0.0, 1.0])
        self.world.park(True)
        self.world.moving_paused = True  # people wait while the arm works
        if grasp:
            self.world.set_gripper(closed=False)

        rpy = (0.0, np.pi / 2, heading)  # fingers level, pointing at the bottle
        grasp_position = behind + GRASP_HEIGHT * up
        grasp_q = self.world.inverse_kinematics(grasp_position, rpy)

        def ik(position):
            return self.world.inverse_kinematics(position, rpy, near=grasp_q)

        def line(start, end):
            """Keep the hand on a straight line, so the fingers clear the bottle."""
            steps = int(np.linalg.norm(end - start) / (HAND_SPEED * DT))
            for s in np.linspace(0.0, 1.0, steps):
                self.track(ik(start + s * (end - start)))
            self.reach(end, ik(end))

        aside = grasp_position - RETREAT * forward  # open fingers next to the bottle
        lifted = behind + LIFT_HEIGHT * up
        if grasp:
            start = aside + (ABOVE_HEIGHT - GRASP_HEIGHT) * up
            self.reach(start, ik(start))
            line(start, aside)
            line(aside, grasp_position)
            self.world.set_gripper(closed=True)
            self.wait(GRIPPER_TIME)
            self.world.attach_bottle()
            line(grasp_position, lifted)
        else:
            start = behind + ABOVE_HEIGHT * up
            self.reach(start, ik(start))
            line(start, grasp_position)
            self.world.set_gripper(closed=False)
            self.wait(GRIPPER_TIME)
            line(grasp_position, aside)
            line(aside, aside + (LIFT_HEIGHT - GRASP_HEIGHT) * up)
        self.world.moving_paused = False
        self.world.park(False)

    # Task -------------------------------------------------------------------

    def run(self, source: int, target: int) -> Result:
        """Deliver the bottle from spot ``source`` to spot ``target``."""
        result, world = self.result, self.world
        for spot, grasp in ((source, True), (target, False)):
            position = np.array(bar.SPOTS[spot][0])
            if not self.drive_to(bar.approach_pose(spot), first_trip=grasp):
                result.failed_at = f"drive to {'pick-up' if grasp else 'delivery'}"
                break
            heading = self.dock(position, DOCK_DISTANCE)
            self.handle_bottle(position, heading, grasp)
            self.dock(position, bar.APPROACH_DISTANCE)
            if grasp and world.bottle_pose()[0][2] < position[2] + 0.1:
                result.failed_at = "grasp"
                break

        position, tilt = world.bottle_pose()
        offset = position - np.array(bar.SPOTS[target][0])
        result.bottle_error_m = float(np.linalg.norm(offset[:2]))
        placed = (
            result.bottle_error_m < PLACED_TOLERANCE
            and abs(offset[2]) < 0.05
            and tilt < UPRIGHT_TOLERANCE
        )
        result.success = placed and not result.failed_at
        if not placed and not result.failed_at:
            result.failed_at = "placing"
        result.task_time_s = world.time
        return result
