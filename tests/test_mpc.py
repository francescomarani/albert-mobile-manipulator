import numpy as np

from albert.mpc import ArmMPC, BaseMPC

DT = 0.05
AXLE = 0.157


def simulate(mpc, state, goal, steps):
    """Drive the unicycle model that the MPC assumes."""
    states = [state]
    for _ in range(steps):
        v, w = mpc.solve(state, goal)
        x, y, heading = state
        step = [
            v * np.cos(heading) - mpc.axle * w * np.sin(heading),
            v * np.sin(heading) + mpc.axle * w * np.cos(heading),
            w,
        ]
        state = state + DT * np.array(step)
        states.append(state)
    return np.array(states)


def test_base_reaches_a_goal_around_an_obstacle():
    obstacle = (1.5, 0.15, 0.3)
    mpc = BaseMPC(DT, 40, [obstacle])
    states = simulate(mpc, np.zeros(3), (3.0, 0.0), 120)
    gaps = np.hypot(states[:, 0] - obstacle[0], states[:, 1] - obstacle[1])
    assert np.linalg.norm(states[-1, :2] - (3.0, 0.0)) < 0.15
    assert gaps.min() > obstacle[2] + 0.2


def test_tracked_point_is_the_wheel_axle():
    mpc = BaseMPC(DT, 40, axle_offset=AXLE)
    x, y, heading = simulate(mpc, np.zeros(3), (2.0, 1.0), 120)[-1]
    axle = np.array([x - AXLE * np.cos(heading), y - AXLE * np.sin(heading)])
    assert np.linalg.norm(axle - (2.0, 1.0)) < 0.1


def test_arm_moves_to_the_target_within_its_velocity_limit():
    limit = np.full(7, 2.0)
    mpc = ArmMPC(DT, (-np.full(7, 2.8), np.full(7, 2.8)), limit)
    q, qd, target = np.zeros(7), np.zeros(7), np.linspace(-1.0, 1.0, 7)
    for _ in range(80):
        _, qd = mpc.solve(q, qd, target)
        assert np.all(np.abs(qd) <= limit + mpc.MARGIN + 1e-6)
        q = q + DT * qd
    np.testing.assert_allclose(q, target, atol=0.02)
