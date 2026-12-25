"""Sampling-based path planners for the base: PRM, RRT and RRT*.

Positions are ``(x, y)`` tuples in metres. A position is free when it keeps
``clearance`` metres from every circular obstacle.
"""

import heapq
import random

import numpy as np
from scipy.spatial import KDTree

Point = tuple[float, float]

BOUNDS = (-4.5, 4.5, -9.5, 9.5)  # x_min, x_max, y_min, y_max [m]
CLEARANCE = 0.38  # [m], a little more than the MPC keeps, so it can follow the path
STEP = 0.1  # [m], tree step and collision check resolution


def distance(a: Point, b: Point) -> float:
    """Straight-line distance [m]."""
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


class Planner:
    """Common sampling and collision checking."""

    def __init__(self, obstacles, bounds=BOUNDS, clearance: float = CLEARANCE):
        self.circles = np.asarray(obstacles, float).reshape(-1, 3)
        self.bounds = bounds
        self.clearance = clearance

    def is_free(self, point: Point) -> bool:
        """True if the robot fits at this point without coming too close to anything."""
        gap = np.hypot(self.circles[:, 0] - point[0], self.circles[:, 1] - point[1])
        return bool(np.all(gap > self.circles[:, 2] + self.clearance))

    def segment_free(self, a: Point, b: Point) -> bool:
        """True if the robot can drive straight from one point to the other."""
        steps = max(1, int(distance(a, b) / STEP))
        alphas = np.linspace(0.0, 1.0, steps + 1)
        return all(
            self.is_free(((1 - s) * a[0] + s * b[0], (1 - s) * a[1] + s * b[1])) for s in alphas
        )

    def sample_free(self, attempts: int = 1000) -> Point:
        """Random point where the robot fits."""
        x_min, x_max, y_min, y_max = self.bounds
        for _ in range(attempts):
            point = (random.uniform(x_min, x_max), random.uniform(y_min, y_max))
            if self.is_free(point):
                return point
        raise RuntimeError("no free position found")

    def steer(self, start: Point, target: Point) -> Point:
        """Move from ``start`` towards ``target`` by at most one step."""
        length = distance(start, target)
        if length < STEP:
            return target
        return tuple(float(s + (t - s) / length * STEP) for s, t in zip(start, target))

    def edges(self) -> list[tuple[Point, Point]]:
        """Segments of the roadmap or tree, for drawing."""
        raise NotImplementedError


class PRM(Planner):
    """Probabilistic roadmap: built once, queried with A* for every trip."""

    def __init__(self, obstacles, samples: int = 500, neighbours: int = 20, **kwargs):
        super().__init__(obstacles, **kwargs)
        self.samples = [self.sample_free() for _ in range(samples)]
        self.graph: list[list[int]] = [[] for _ in self.samples]
        points = np.array(self.samples)
        for i, point in enumerate(points):
            nearest = np.argsort(np.linalg.norm(points - point, axis=1))[1 : neighbours + 1]
            for j in map(int, nearest):
                if j > i and self.segment_free(self.samples[i], self.samples[j]):
                    self.graph[i].append(j)
                    self.graph[j].append(i)
        self.tree = KDTree(points)

    def find_path(self, start: Point, goal: Point) -> list[Point]:
        """Connect start and goal to the roadmap and search it with A*."""
        nodes = [*self.samples, start, goal]
        graph = [list(links) for links in self.graph] + [[], []]
        start_index, goal_index = len(self.samples), len(self.samples) + 1
        for point, index in ((start, start_index), (goal, goal_index)):
            for gap, j in zip(*self.tree.query(point, k=15)):
                if gap < 5.0 and self.segment_free(point, nodes[j]):
                    graph[index].append(int(j))
                    graph[j].append(index)

        queue = [(0.0, start_index, -1, 0.0)]  # estimated total, node, parent, cost so far
        parents: dict[int, int] = {}
        while queue:
            _, node, parent, cost = heapq.heappop(queue)
            if node in parents:
                continue
            parents[node] = parent
            if node == goal_index:
                path = []
                while node != -1:
                    path.append(nodes[node])
                    node = parents[node]
                return path[::-1]
            for other in graph[node]:
                if other not in parents:
                    new_cost = cost + distance(nodes[node], nodes[other])
                    heapq.heappush(
                        queue, (new_cost + distance(nodes[other], goal), other, node, new_cost)
                    )
        return []

    def edges(self):
        return [
            (self.samples[i], self.samples[j])
            for i, links in enumerate(self.graph)
            for j in links
            if i < j
        ]


class RRT(Planner):
    """Rapidly-exploring random tree, stops at the first path."""

    def __init__(self, obstacles, max_iter: int = 4000, goal_bias: float = 0.1, **kwargs):
        super().__init__(obstacles, **kwargs)
        self.max_iter = max_iter
        self.goal_bias = goal_bias
        self.nodes: list[Point] = []
        self.parents: list[int] = []

    def find_path(self, start: Point, goal: Point) -> list[Point]:
        """Grow the tree from the start until it reaches the goal. Empty list if it does not."""
        self.nodes, self.parents = [start], [-1]
        for _ in range(self.max_iter):
            target = goal if random.random() < self.goal_bias else self.sample_free()
            nearest = int(np.argmin(np.linalg.norm(np.subtract(self.nodes, target), axis=1)))
            new = self.steer(self.nodes[nearest], target)
            if not self.segment_free(self.nodes[nearest], new):
                continue
            self.nodes.append(new)
            self.parents.append(nearest)
            if distance(new, goal) < STEP and self.segment_free(new, goal):
                path, index = [goal], len(self.nodes) - 1
                while index != -1:
                    path.append(self.nodes[index])
                    index = self.parents[index]
                return path[::-1]
        return []

    def edges(self):
        return [(self.nodes[p], node) for node, p in zip(self.nodes, self.parents) if p != -1]


class Node:
    """RRT* tree node that keeps its cost from the start up to date."""

    def __init__(self, point: Point, parent: "Node | None" = None, cost: float = 0.0):
        self.point = point
        self.parent = parent
        self.cost = cost
        self.children: list[Node] = []
        if parent:
            parent.children.append(self)

    def rewire(self, parent: "Node", cost: float) -> None:
        """Reach this node through a new, cheaper parent."""
        self.parent.children.remove(self)
        self.parent = parent
        parent.children.append(self)
        self.cost = cost
        self._update_children()

    def _update_children(self) -> None:
        """Pass the lower cost on to every node behind this one."""
        for child in self.children:
            child.cost = self.cost + distance(child.point, self.point)
            child._update_children()


class RRTStar(Planner):
    """RRT with parent selection and rewiring; uses all iterations to shorten the path."""

    def __init__(self, obstacles, max_iter: int = 5000, goal_bias: float = 0.1, **kwargs):
        super().__init__(obstacles, **kwargs)
        self.max_iter = max_iter
        self.goal_bias = goal_bias
        self.nodes: list[Node] = []

    def radius(self, n: int) -> float:
        """Neighbourhood radius [m] for a tree of ``n`` nodes."""
        if n < 2:
            return STEP * 5
        return float(min(3.0 * np.sqrt(np.log(n) / n), STEP * 5))

    def find_path(self, start: Point, goal: Point) -> list[Point]:
        """Grow the tree with all iterations and return the shortest path found, if any."""
        if not (self.is_free(start) and self.is_free(goal)):
            return []
        root = Node(start)
        self.nodes = [root]
        points = np.empty((self.max_iter + 1, 2))
        points[0] = start
        best: Node | None = None
        for _ in range(self.max_iter):
            use_goal = best is None and random.random() < self.goal_bias
            target = goal if use_goal else self.sample_free()
            count = len(self.nodes)
            nearest = self.nodes[int(np.argmin(np.linalg.norm(points[:count] - target, axis=1)))]
            new = self.steer(nearest.point, target)
            if not self.segment_free(nearest.point, new):
                continue

            close = np.linalg.norm(points[:count] - new, axis=1) < self.radius(count)
            neighbours = [self.nodes[i] for i in np.flatnonzero(close)]
            parent, cost = nearest, nearest.cost + distance(new, nearest.point)
            for other in neighbours:
                candidate = other.cost + distance(new, other.point)
                if candidate < cost and self.segment_free(other.point, new):
                    parent, cost = other, candidate

            node = Node(new, parent, cost)
            points[count] = new
            self.nodes.append(node)
            for other in neighbours:
                if other is parent or other is root:
                    continue
                candidate = node.cost + distance(other.point, new)
                if candidate < other.cost and self.segment_free(new, other.point):
                    other.rewire(node, candidate)

            if distance(new, goal) < 2 * STEP and self.segment_free(new, goal):
                total = node.cost + distance(new, goal)
                if best is None or total < best.cost + distance(best.point, goal):
                    best = node

        if best is None:
            return []
        path, node = [], best
        while node:
            path.append(node.point)
            node = node.parent
        path.reverse()
        if distance(path[-1], goal) > 1e-6:
            path.append(goal)
        return path

    def edges(self):
        return [(n.parent.point, n.point) for n in self.nodes if n.parent]


PLANNERS = {"prm": PRM, "rrt": RRT, "rrt_star": RRTStar}


def shortcut(path: list[Point], planner: Planner, attempts: int = 100) -> list[Point]:
    """Remove waypoints by joining random pairs with a free straight line."""
    path = list(path)
    for _ in range(attempts):
        if len(path) < 3:
            break
        i = random.randint(0, len(path) - 3)
        j = random.randint(i + 2, len(path) - 1)
        if planner.segment_free(path[i], path[j]):
            path = path[: i + 1] + path[j:]
    return path


def arc_lengths(path) -> np.ndarray:
    """Distance along the path [m] at every waypoint."""
    steps = np.linalg.norm(np.diff(np.asarray(path, float), axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(steps)])


def resample(path, s) -> np.ndarray:
    """Points of the path at the distances ``s``, clamped to its ends."""
    path = np.asarray(path, float)
    lengths = arc_lengths(path)
    return np.column_stack([np.interp(s, lengths, path[:, i]) for i in range(2)])
