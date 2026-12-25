"""Model predictive control of the base and of the arm with CasADi and IPOPT."""

import casadi as cs
import numpy as np

# "expand" turns the problem into scalar expressions, which makes each solve much faster.
IPOPT_OPTIONS = {"ipopt.print_level": 0, "print_time": 0, "ipopt.sb": "yes", "expand": True}


def _solve(opti):
    """Solve, and fall back to the last iterate if IPOPT stops early.

    The iteration limit keeps each step short. An unfinished answer is still usable and,
    as the next first guess, lets the solver finish over the following steps.
    """
    try:
        return opti.solve()
    except RuntimeError:
        return opti.debug


def _shift_warm_start(opti, states, inputs, solution) -> None:
    """Use the solution, one step later, as the first guess of the next solve."""
    for k in range(len(inputs)):
        opti.set_initial(states[k], solution.value(states[k + 1]))
    for k in range(len(inputs) - 1):
        opti.set_initial(inputs[k], solution.value(inputs[k + 1]))
    opti.set_initial(states[-1], solution.value(states[-1]))
    opti.set_initial(inputs[-1], solution.value(inputs[-1]))


class BaseMPC:
    """Unicycle MPC that follows position references and keeps away from obstacles.

    State ``[x, y, heading]`` of the robot centre, input ``[v, w]``. The wheel axle
    sits ``axle_offset`` behind the centre, so turning also moves the centre. The axle
    is the point that follows the reference, which therefore stays put when the robot
    turns on the spot. Static obstacles are circles with a
    quadratic penalty when the robot gets closer than its clearance. Moving obstacles
    are predicted at constant velocity and repel the robot.
    """

    V_MAX = 1.5  # [m/s]
    W_MAX = 1.5  # [rad/s]
    X_MAX = 4.65  # [m]
    Y_MAX = 9.65  # [m]
    CLEARANCE = 0.35  # [m], robot centre to obstacle surface
    MAX_MOVING = 5
    W_TERMINAL = 10.0
    W_STATIC = 8000.0
    W_MOVING = 700.0
    CHECK_EVERY = 3  # horizon steps between two obstacle penalties

    def __init__(
        self,
        dt: float,
        horizon: int,
        obstacles=(),
        w_pos: float = 50.0,
        w_input: float = 2.0,
        max_iter: int = 30,
        axle_offset: float = 0.0,  # [m]
    ) -> None:
        self.horizon = horizon
        self.axle = axle_offset  # [m]
        opti = cs.Opti()
        x = [opti.variable(3) for _ in range(horizon + 1)]
        u = [opti.variable(2) for _ in range(horizon)]
        x0 = opti.parameter(3)
        ref = [opti.parameter(2) for _ in range(horizon + 1)]
        moving = [opti.parameter(5) for _ in range(self.MAX_MOVING)]  # x, y, vx, vy, radius

        opti.subject_to(x[0] == x0)
        cost = 0
        for k in range(horizon):
            v, w = u[k][0], u[k][1]
            opti.subject_to(opti.bounded(-self.V_MAX, v, self.V_MAX))
            opti.subject_to(opti.bounded(-self.W_MAX, w, self.W_MAX))
            cos, sin = cs.cos(x[k][2]), cs.sin(x[k][2])
            step = cs.vertcat(v * cos - axle_offset * w * sin, v * sin + axle_offset * w * cos, w)
            opti.subject_to(x[k + 1] == x[k] + dt * step)
            opti.subject_to(opti.bounded(-self.X_MAX, x[k][0], self.X_MAX))
            opti.subject_to(opti.bounded(-self.Y_MAX, x[k][1], self.Y_MAX))
            tracked = x[k][:2] - axle_offset * cs.vertcat(cos, sin)
            cost += w_pos * cs.sumsqr(tracked - ref[k]) + w_input * cs.sumsqr(u[k])
            for obstacle in moving:
                predicted = obstacle[:2] + obstacle[2:4] * (k * dt)
                gap2 = cs.sumsqr(x[k][:2] - predicted)
                cost += self.W_MOVING * obstacle[4] / (gap2 + 0.1)
        heading = x[-1][2]
        tracked = x[-1][:2] - axle_offset * cs.vertcat(cs.cos(heading), cs.sin(heading))
        cost += self.W_TERMINAL * cs.sumsqr(tracked - ref[-1])

        for k in range(0, horizon + 1, self.CHECK_EVERY):
            for ox, oy, radius in obstacles:
                gap = cs.sqrt((x[k][0] - ox) ** 2 + (x[k][1] - oy) ** 2 + 1e-6)
                cost += self.W_STATIC * cs.fmax(0, radius + self.CLEARANCE - gap) ** 2

        opti.minimize(cost)
        opti.solver(
            "ipopt",
            IPOPT_OPTIONS
            | {
                "ipopt.max_iter": max_iter,
                "ipopt.tol": 1e-4,
                "ipopt.acceptable_tol": 1e-3,
                "ipopt.acceptable_iter": 5,
            },
        )
        for parameter in moving:
            opti.set_value(parameter, np.zeros(5))
        self.opti, self.x, self.u, self.x0, self.ref, self.moving = opti, x, u, x0, ref, moving

    def solve(self, state, reference, moving=()) -> np.ndarray:
        """Return ``[v, w]``.

        Args:
            state: ``[x, y, heading]``.
            reference: one goal ``(x, y)`` or ``horizon + 1`` positions.
            moving: rows ``(x, y, vx, vy, radius)`` of the moving obstacles.

        """
        reference = np.broadcast_to(np.asarray(reference, float), (self.horizon + 1, 2))
        for parameter, point in zip(self.ref, reference):
            self.opti.set_value(parameter, point)
        for i, parameter in enumerate(self.moving):
            self.opti.set_value(parameter, moving[i] if i < len(moving) else np.zeros(5))
        self.opti.set_value(self.x0, state)
        solution = _solve(self.opti)
        _shift_warm_start(self.opti, self.x, self.u, solution)
        limit = np.array([self.V_MAX, self.W_MAX])
        return np.clip(solution.value(self.u[0]), -limit, limit)


class ArmMPC:
    """Joint space MPC of the arm, a double integrator with joint and velocity limits.

    State ``[q, qd]``, input ``qdd``. Position and velocity limits are soft, with a
    small margin, so a measured state just outside them stays solvable.
    """

    MARGIN = 0.05  # [rad], [rad/s]
    W_SLACK = 1e3

    def __init__(
        self,
        dt: float,
        q_limits: tuple,
        qd_limit,
        qdd_limit: float = 10.0,
        horizon: int = 40,
        w_q: float = 50.0,
        w_v: float = 5.0,
        w_a: float = 0.5,
        max_iter: int = 50,
    ) -> None:
        q_min, q_max = (np.asarray(q, float) for q in q_limits)
        qd_max = np.asarray(qd_limit, float)
        self.n = n = len(q_min)
        opti = cs.Opti()
        x = [opti.variable(2 * n) for _ in range(horizon + 1)]
        u = [opti.variable(n) for _ in range(horizon)]
        x0 = opti.parameter(2 * n)
        target = opti.parameter(n)
        opti.subject_to(x[0] == x0)

        cost = 0
        for k in range(horizon + 1):
            q, qd = x[k][:n], x[k][n:]
            slack_q, slack_qd = opti.variable(n), opti.variable(n)
            opti.subject_to(slack_q >= 0)
            opti.subject_to(slack_qd >= 0)
            low, high = q_min - self.MARGIN, q_max + self.MARGIN
            opti.subject_to(opti.bounded(low - slack_q, q, high + slack_q))
            opti.subject_to(
                opti.bounded(-qd_max - self.MARGIN - slack_qd, qd, qd_max + self.MARGIN + slack_qd)
            )
            cost += self.W_SLACK * (cs.sumsqr(slack_q) + cs.sumsqr(slack_qd))
            if k < horizon:
                cost += w_q * cs.sumsqr(q - target) + w_v * cs.sumsqr(qd) + w_a * cs.sumsqr(u[k])
                opti.subject_to(opti.bounded(-qdd_limit, u[k], qdd_limit))
                opti.subject_to(x[k + 1] == x[k] + dt * cs.vertcat(qd, u[k]))
            else:
                cost += 10.0 * w_q * cs.sumsqr(q - target)

        opti.minimize(cost)
        opti.solver(
            "ipopt",
            IPOPT_OPTIONS
            | {
                "ipopt.max_iter": max_iter,
                "ipopt.tol": 1e-3,
                "ipopt.acceptable_tol": 1e-2,
                "ipopt.acceptable_iter": 10,
            },
        )
        self.opti, self.x, self.u, self.x0, self.target = opti, x, u, x0, target

    def solve(self, q, qd, q_target) -> tuple[np.ndarray, np.ndarray]:
        """Return the first acceleration and the joint velocity one step ahead."""
        self.opti.set_value(self.target, q_target)
        self.opti.set_value(self.x0, np.concatenate([q, qd]))
        solution = _solve(self.opti)
        _shift_warm_start(self.opti, self.x, self.u, solution)
        return np.array(solution.value(self.u[0])), np.array(solution.value(self.x[1]))[self.n :]
