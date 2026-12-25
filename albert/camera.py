"""Follow camera that renders the simulation to an animated GIF, without a window."""

import numpy as np
import pybullet as p
from PIL import Image

from albert.sim import DT, World

SIZE = (800, 450)  # [px]
SUPERSAMPLE = 2  # render larger, then scale down to smooth the edges
FOV = 45.0  # vertical [deg]
LIGHT = (0.2, -0.2, 1.0)


class Recorder:
    """Takes a frame every few simulation steps while the world runs.

    The camera stays behind the robot's shoulder: close while the arm works and further
    back, looking down, while the base drives.
    """

    def __init__(self, world: World, every: int = 6, fps: int = 12):
        self.world = world
        self.every = every
        self.fps = fps
        self.frames: list[Image.Image] = []
        self.steps = 0
        self.view = None  # smoothed [target x, target y, distance, yaw, pitch]
        world.on_step.append(self._on_step)

    def _goal_view(self) -> np.ndarray:
        x, y, heading = self.world.base_pose()
        if self.world.parked:  # side view of the hand and the bottle
            target = (x + 0.4 * np.cos(heading), y + 0.4 * np.sin(heading))
            return np.array([*target, 2.3, np.degrees(heading) - 35.0, -32.0])
        return np.array([x, y, 4.6, np.degrees(heading) - 90.0 - 25.0, -48.0])

    def _on_step(self):
        goal = self._goal_view()
        if self.view is None:
            self.view = goal
        turn = (goal[3] - self.view[3] + 180.0) % 360.0 - 180.0
        self.view[[0, 1, 2, 4]] += 0.06 * (goal[[0, 1, 2, 4]] - self.view[[0, 1, 2, 4]])
        self.view[3] += 0.025 * turn
        if self.steps % self.every == 0:
            self.frames.append(self.snapshot(*self.view))
        self.steps += 1

    @staticmethod
    def snapshot(x, y, distance, yaw, pitch, size=SIZE) -> Image.Image:
        width, height = (side * SUPERSAMPLE for side in size)
        view = p.computeViewMatrixFromYawPitchRoll((x, y, 0.7), distance, yaw, pitch, 0.0, 2)
        projection = p.computeProjectionMatrixFOV(FOV, width / height, 0.1, 40.0)
        pixels = p.getCameraImage(
            width,
            height,
            view,
            projection,
            renderer=p.ER_TINY_RENDERER,
            shadow=1,
            lightDirection=LIGHT,
            lightDistance=25.0,
            lightAmbientCoeff=0.52,
            lightDiffuseCoeff=0.43,
            lightSpecularCoeff=0.05,
            flags=p.ER_NO_SEGMENTATION_MASK,
        )[2]
        image = Image.fromarray(np.reshape(pixels, (height, width, 4))[..., :3].astype(np.uint8))
        return image.resize(size, Image.LANCZOS)

    def save(self, path: str):
        """Write the frames, played at ``fps``, with one palette for all of them."""
        if not self.frames:
            raise RuntimeError("nothing was recorded")
        sample = Image.new("RGB", (SIZE[0], SIZE[1] * 8))
        for i, frame in enumerate(self.frames[:: max(1, len(self.frames) // 8)][:8]):
            sample.paste(frame, (0, i * SIZE[1]))
        palette = sample.quantize(colors=128, method=Image.MEDIANCUT)
        frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in self.frames]
        frames[0].save(
            path,
            save_all=True,
            append_images=frames[1:],
            duration=round(1000 / self.fps),
            loop=0,
            optimize=True,
        )

    @property
    def speedup(self) -> float:
        """How much faster than the simulation the GIF plays."""
        return self.every * DT * self.fps
