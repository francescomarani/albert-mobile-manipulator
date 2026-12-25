"""PyBullet world: the bar, the Albert robot and the moving obstacles."""

import random
import time

import numpy as np
import pybullet as p
from robotmodels.utils.robotmodel import RobotModel

from albert import bar

DT = 0.05  # control period [s]
SUB_STEPS = 20
GRAVITY = -10.0  # [m/s^2]
MAX_ACCELERATION = 2.0  # of the base [m/s^2]
MAX_TURN_ACCELERATION = 4.0  # [rad/s^2]
WHEEL_RADIUS = 0.08  # [m]
WHEEL_DISTANCE = 0.494  # [m]
AXLE_OFFSET = 0.157  # wheel axle behind the robot centre [m]
GRIPPER_FORCE = 20.0  # [N] per finger
GRIPPER_OPEN = 0.04  # finger position [m]
GRIPPER_CLOSED = 0.025  # finger position, just inside the bottle [m]
ARM_HOLD_FORCE = 200.0  # [Nm]
IDENTITY = (0.0, 0.0, 0.0, 1.0)
BOTTLE_MASS_HEIGHT = 0.09  # centre of mass above the bottle base, as in bottle.urdf [m]


def _quaternion(roll=0.0, pitch=0.0, yaw=0.0):
    return p.getQuaternionFromEuler((roll, pitch, yaw))


def _shape(half=None, radius=None, height=None, color=(1, 1, 1, 1), position=(0, 0, 0), solid=True):
    """Add a fixed box (``half``) or cylinder (``radius``, ``height``)."""
    if half is not None:
        kind, size = p.GEOM_BOX, {"halfExtents": half}
        visual = dict(size)
    else:
        kind, size = p.GEOM_CYLINDER, {"radius": radius, "height": height}
        visual = {"radius": radius, "length": height}
    return p.createMultiBody(
        baseMass=0.0,
        baseCollisionShapeIndex=p.createCollisionShape(kind, **size) if solid else -1,
        baseVisualShapeIndex=p.createVisualShape(
            kind, rgbaColor=color, specularColor=(0.05, 0.05, 0.05), **visual
        ),
        basePosition=position,
    )


class MovingObstacle:
    """A person-sized cylinder that walks straight and bounces off things."""

    HEIGHT = 1.2  # [m]

    def __init__(self, position, velocity, radius):
        self.position = np.array(position, float)
        self.velocity = np.array(velocity, float)
        self.radius = radius
        self.body = _shape(
            radius=radius, height=self.HEIGHT, color=(0.82, 0.25, 0.2, 1), position=self._pose()
        )

    def _pose(self):
        return (*self.position, self.HEIGHT / 2)

    def step(self, obstacles):
        new = self.position + self.velocity * DT
        if bar.clearance(new, obstacles) < self.radius:
            self.velocity = -self.velocity
        else:
            self.position = new
        p.resetBasePositionAndOrientation(self.body, self._pose(), IDENTITY)

    def state(self):
        """``(x, y, vx, vy, radius)``, as the MPC expects it."""
        return np.array([*self.position, *self.velocity, self.radius])


class World:
    """The simulated bar with the robot in it. Call :meth:`step` to advance it."""

    def __init__(self, bottle_spot=0, start=(0.0, 0.0, -np.pi / 2), gui=False):
        """``start`` is ``(x, y, heading)``. PyBullet allows one window per process."""
        self.gui = gui
        self.client = p.connect(p.GUI if gui else p.DIRECT)
        p.resetSimulation()
        p.setPhysicsEngineParameter(
            fixedTimeStep=DT, numSubSteps=SUB_STEPS, numSolverIterations=200
        )
        p.setGravity(0, 0, GRAVITY)
        self.time = 0.0
        self.moving: list[MovingObstacle] = []
        self.moving_paused = False
        self.brake = None
        self.on_step = []  # functions called after every step, e.g. a video recorder
        self.static_bodies: list[int] = []
        self.obstacles = self._build_bar()
        self._spot_bottle(bottle_spot)
        self._load_robot(start)

    # Scene ------------------------------------------------------------------

    def _load(self, model, position, yaw=0.0, upright=True, **kwargs):
        roll = np.pi / 2 if upright else 0.0  # the meshes are modelled y-up
        path = str(bar.MODELS / model)
        return p.loadURDF(path, position, _quaternion(roll, 0, yaw), **kwargs)

    def _furniture(self, model, position, yaw=0.0):
        """Load a piece of furniture and return its footprint circle."""
        body = self._load(model, (*position, 0.0), yaw, useFixedBase=True)
        self.static_bodies.append(body)
        low, high = np.array(p.getAABB(body))
        center, half = (low + high) / 2, (high - low) / 2
        return (float(center[0]), float(center[1]), float(half[:2].mean()))

    def _build_bar(self):
        hx, hy, height = bar.ROOM_HALF_X, bar.ROOM_HALF_Y, bar.WALL_HEIGHT
        floor = p.createCollisionShape(p.GEOM_PLANE)
        plane = p.createMultiBody(0.0, floor, -1)
        p.changeVisualShape(plane, -1, rgbaColor=(0.3, 0.32, 0.36, 1))  # outside the room
        _shape(
            half=(hx, hy, 0.01), color=(0.8, 0.74, 0.66, 1), position=(0, 0, -0.008), solid=False
        )
        for x, y, half_x, half_y in (
            (0, hy, hx, 0.05),
            (0, -hy, hx, 0.05),
            (hx, 0, 0.05, hy),
            (-hx, 0, 0.05, hy),
        ):
            self.static_bodies.append(
                _shape(
                    half=(half_x, half_y, height / 2),
                    color=(0.55, 0.6, 0.66, 1),
                    position=(x, y, height / 2),
                )
            )
        length_x, length_y, top = bar.COUNTER_SIZE
        self.static_bodies.append(
            _shape(
                half=(length_x / 2, length_y / 2, top / 2),
                color=(0.36, 0.22, 0.14, 1),
                position=(*bar.COUNTER_CENTER, top / 2),
            )
        )
        obstacles = bar.counter_circles()
        for center, sides in bar.TABLES:
            obstacles.append(self._furniture("table/table.urdf", center))
            for side in sides:
                offset, yaw = bar.CHAIR_SIDES[side]
                position = (center[0] + offset[0], center[1] + offset[1])
                obstacles.append(self._furniture("chair/chair.urdf", position, yaw))
        for position in bar.STOOLS:
            obstacles.append(self._furniture("barstool/barstool.urdf", position))
        obstacles.append(self._furniture("cabinet/cabinet.urdf", bar.CABINET, -np.pi / 2))
        return obstacles

    def _spot_bottle(self, spot):
        """Stand the bottle at one of the numbered places."""
        self.bottle = self._load("bottle/bottle.urdf", bar.SPOTS[spot][0], upright=False)
        p.changeDynamics(self.bottle, -1, lateralFriction=1.0, spinningFriction=0.01)

    def add_moving_obstacles(self, count, speed=0.4, radius=0.25, seed=0):
        """Place walking obstacles at random free spots away from the robot."""
        rng = random.Random(seed)
        start = self.base_pose()[:2]
        while len(self.moving) < count:
            position = (rng.uniform(-4, 4), rng.uniform(-8.5, 8.5))
            if (
                bar.clearance(position, self.obstacles) > radius + 0.3
                and np.linalg.norm(position - start) > 2.0
            ):
                angle = rng.uniform(0, 2 * np.pi)
                velocity = (speed * np.cos(angle), speed * np.sin(angle))
                self.moving.append(MovingObstacle(position, velocity, radius))

    def draw_path(self, points, color=(0.1, 0.55, 0.95, 1)):
        """Draw a path on the floor with visual-only markers, visible in recordings."""
        visual = p.createVisualShape(p.GEOM_CYLINDER, radius=0.04, length=0.004, rgbaColor=color)
        return [
            p.createMultiBody(0.0, -1, visual, basePosition=(float(x), float(y), 0.006))
            for x, y in points
        ]

    # Robot ------------------------------------------------------------------

    def _load_robot(self, start):
        x, y, heading = start
        urdf = RobotModel("albert").get_urdf_path()
        self.robot = p.loadURDF(
            urdf,
            (x, y, 0.15),
            _quaternion(yaw=heading + np.pi / 2),  # the model faces its own -y axis
            flags=p.URDF_USE_SELF_COLLISION_EXCLUDE_PARENT,
        )
        joints, links = {}, {}
        for i in range(p.getNumJoints(self.robot)):
            info = p.getJointInfo(self.robot, i)
            joints[info[1].decode()] = i
            links[info[12].decode()] = i
        self.wheels = [joints["wheel_right_joint"], joints["wheel_left_joint"]]
        self.arm = [joints[f"mmrobot_joint{i}"] for i in range(1, 8)]
        self.fingers = [joints["mmrobot_finger_joint1"], joints["mmrobot_finger_joint2"]]
        self.hand = links["mmrobot_hand"]
        self.movable = [
            i
            for i in range(p.getNumJoints(self.robot))
            if p.getJointInfo(self.robot, i)[2] != p.JOINT_FIXED
        ]
        info = [p.getJointInfo(self.robot, i) for i in self.arm]
        self.q_min = np.array([j[8] for j in info])
        self.q_max = np.array([j[9] for j in info])
        self.qd_max = np.array([j[11] for j in info])
        for name in ("rotacastor_right_joint", "rotacastor_left_joint"):
            p.setJointMotorControl2(self.robot, joints[name], p.VELOCITY_CONTROL, force=0.0)
            p.changeDynamics(self.robot, joints[name], lateralFriction=0)
        home = (self.q_min + self.q_max) / 2
        for joint, q in zip(self.arm, home):
            p.resetJointState(self.robot, joint, q)
        self.gripper_closed, self.grip = False, None
        for finger in self.fingers:
            p.resetJointState(self.robot, finger, GRIPPER_OPEN)
        self.hold_arm()
        self.command = (0.0, 0.0)
        self.drive(0.0, 0.0)

    def base_pose(self) -> np.ndarray:
        """``[x, y, heading]`` of the robot centre."""
        position, quaternion = p.getBasePositionAndOrientation(self.robot)
        heading = p.getEulerFromQuaternion(quaternion)[2] - np.pi / 2
        return np.array([position[0], position[1], np.arctan2(np.sin(heading), np.cos(heading))])

    def base_speed(self) -> float:
        """Measured speed of the base [m/s]."""
        return float(np.linalg.norm(p.getBaseVelocity(self.robot)[0][:2]))

    def drive(self, v, w):
        """Command forward speed [m/s] and turn rate [rad/s].

        The command changes no faster than the acceleration limits allow, as on a real
        base. This also keeps a carried bottle in the gripper.
        """
        v_old, w_old = self.command
        v = float(np.clip(v, v_old - MAX_ACCELERATION * DT, v_old + MAX_ACCELERATION * DT))
        w = float(
            np.clip(w, w_old - MAX_TURN_ACCELERATION * DT, w_old + MAX_TURN_ACCELERATION * DT)
        )
        self.command = (v, w)
        targets = ((v + 0.5 * WHEEL_DISTANCE * w), (v - 0.5 * WHEEL_DISTANCE * w))
        for wheel, target in zip(self.wheels, targets):
            p.setJointMotorControl2(
                self.robot, wheel, p.VELOCITY_CONTROL, targetVelocity=target / WHEEL_RADIUS
            )

    def arm_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Joint angles [rad] and joint velocities [rad/s]."""
        states = p.getJointStates(self.robot, self.arm)
        return np.array([s[0] for s in states]), np.array([s[1] for s in states])

    def move_arm(self, velocity):
        """Command the seven joint velocities [rad/s]."""
        for joint, qd in zip(self.arm, velocity):
            p.setJointMotorControl2(self.robot, joint, p.VELOCITY_CONTROL, targetVelocity=qd)

    def hold_arm(self):
        """Keep the arm where it is, for example while the base drives."""
        for joint, q in zip(self.arm, self.arm_state()[0]):
            p.setJointMotorControl2(
                self.robot, joint, p.POSITION_CONTROL, targetPosition=q, force=ARM_HOLD_FORCE
            )

    def set_gripper(self, closed: bool):
        """Close or open the fingers. Opening also lets go of the bottle."""
        self.gripper_closed = closed
        if not closed and self.grip is not None:
            p.removeConstraint(self.grip)
            self.grip = None

    def attach_bottle(self) -> bool:
        """Fix the bottle to the hand if both fingers touch it.

        Contact friction alone does not hold the bottle reliably in PyBullet, so a
        constraint carries it once the fingers have closed on it.
        """
        touching = all(
            p.getContactPoints(self.robot, self.bottle, finger) for finger in self.fingers
        )
        if touching:
            hand = p.getLinkState(self.robot, self.hand, computeForwardKinematics=True)[4:6]
            bottle = p.getBasePositionAndOrientation(self.bottle)
            position, orientation = p.multiplyTransforms(*p.invertTransform(*hand), *bottle)
            # PyBullet wants the pivot in the frame of the link's centre of mass.
            com = p.getLinkState(self.robot, self.hand)[2:4]
            position, orientation = p.multiplyTransforms(
                *p.invertTransform(*com), position, orientation
            )
            self.grip = p.createConstraint(
                self.robot,
                self.hand,
                self.bottle,
                -1,
                p.JOINT_FIXED,
                (0, 0, 0),
                position,
                (0, 0, 0),
                parentFrameOrientation=orientation,
            )
        return touching

    def hand_position(self) -> np.ndarray:
        return np.array(p.getLinkState(self.robot, self.hand, computeForwardKinematics=True)[0])

    def inverse_kinematics(self, position, rpy, near=None) -> np.ndarray:
        """Arm joint angles that put the hand at a pose. Leaves the robot unchanged.

        PyBullet's solver stops in a local minimum that depends on where it starts, and it
        ignores joint limits. So it starts from several postures and keeps the answer with
        the smallest pose error, preferring one close to the present posture. With
        ``near`` it starts from those joint angles only, so two poses a few centimetres
        apart get similar postures and the arm does not swing between them.
        """
        current = actual = self.arm_state()[0]
        target = _quaternion(*rpy)
        rng = np.random.default_rng(0)
        if near is None:
            starts = [current, *rng.uniform(self.q_min, self.q_max, (20, len(self.arm)))]
        else:
            starts, current = [near], near
        best, best_score = current, np.inf
        for start in starts:
            self._set_arm(start)
            solution = p.calculateInverseKinematics(
                self.robot,
                self.hand,
                targetPosition=position,
                targetOrientation=target,
                maxNumIterations=200,
                residualThreshold=1e-6,
            )
            q = np.array([solution[self.movable.index(joint)] for joint in self.arm])
            q = np.clip((q + np.pi) % (2 * np.pi) - np.pi, self.q_min, self.q_max)
            self._set_arm(q)
            state = p.getLinkState(self.robot, self.hand, computeForwardKinematics=True)
            position_error = np.linalg.norm(np.array(state[0]) - position)
            angle_error = 2 * np.arccos(min(1.0, abs(np.dot(state[1], target))))
            score = 20 * position_error + angle_error + 0.1 * np.linalg.norm(q - current)
            if score < best_score:
                best, best_score = q, score
        self._set_arm(actual)
        return best

    def _set_arm(self, q):
        for joint, angle in zip(self.arm, q):
            p.resetJointState(self.robot, joint, angle)

    @property
    def parked(self) -> bool:
        """True while the brake holds the base in place."""
        return self.brake is not None

    def park(self, engaged: bool):
        """Fix the base to the floor while the arm works."""
        if engaged and self.brake is None:
            position, quaternion = p.getBasePositionAndOrientation(self.robot)
            self.brake = p.createConstraint(
                self.robot,
                -1,
                -1,
                -1,
                p.JOINT_FIXED,
                (0, 0, 0),
                (0, 0, 0),
                position,
                childFrameOrientation=quaternion,
            )
        elif not engaged and self.brake is not None:
            p.removeConstraint(self.brake)
            self.brake = None

    def bottle_pose(self) -> tuple[np.ndarray, float]:
        """Position of the bottle base [m] and its tilt from upright [rad]."""
        position, quaternion = p.getBasePositionAndOrientation(self.bottle)
        up = np.array(p.getMatrixFromQuaternion(quaternion))[[2, 5, 8]]  # its own z axis
        base = np.array(position) - BOTTLE_MASS_HEIGHT * up  # PyBullet reports the mass centre
        return base, float(np.arccos(np.clip(up[2], -1.0, 1.0)))

    def touching_furniture(self) -> bool:
        """True if any part of the robot touches the room or a walking person."""
        obstacles = {*self.static_bodies, *(o.body for o in self.moving)}
        return any(c[2] in obstacles for c in p.getContactPoints(bodyA=self.robot))

    def step(self):
        """Advance the simulation by one control period."""
        if not self.moving_paused:
            for obstacle in self.moving:
                obstacle.step(self.obstacles)
        for finger in self.fingers:
            p.setJointMotorControl2(
                self.robot,
                finger,
                p.POSITION_CONTROL,
                targetPosition=GRIPPER_CLOSED if self.gripper_closed else GRIPPER_OPEN,
                force=GRIPPER_FORCE,
            )
        p.stepSimulation()
        self.time += DT
        for callback in self.on_step:
            callback()
        if self.gui:
            time.sleep(DT)

    def close(self):
        p.disconnect(self.client)
