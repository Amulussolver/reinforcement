"""Gymnasium environment for an indoor quadcopter navigating dense dynamic obstacles.

Environment specification:
    - Indoor arena: 10 m x 6 m x 3 m (x in [-5, 5], y in [-3, 3], z in [0, 3]).
    - Static cylindrical obstacles (pillars/furniture) + dynamic moving obstacles
      (e.g., walking people or mobile robots) that bounce off walls and obstacles.
    - Quadcopter forward/planar velocity strictly bounded within 0.7 m/s.
    - Planar 2D lidar returning both normalized distance and normalized radial
      closing speed per ray so RL policies can observe moving obstacles directly.

Reward objectives:
    1. Maintain target altitude (1.4 m).
    2. Maintain smooth cruise planar (XY) speed (0.5 m/s, capped at 0.7 m/s).
    3. Gain relative progress reward as the quadcopter approaches the target.
    4. Maintain safe clearance and smooth accelerations.

Penalty objectives:
    - Large negative penalty (and termination) on collision with a static obstacle,
      dynamic obstacle, arena wall, floor, or ceiling.
    - Soft safety-margin penalty when approaching obstacles too closely.
    - Mild step penalty to discourage loitering/orbiting near the target.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np


@dataclass
class RewardWeights:
    """Weights and shaping parameters for the quadcopter reward function."""

    altitude: float = 1.0
    altitude_sigma: float = 0.25  # meters around target_altitude (1.4 m)

    xy_speed: float = 0.8
    xy_speed_sigma: float = 0.15  # m/s around target_xy_speed (0.5 m/s)

    progress: float = 12.0  # per meter moved closer to target
    proximity: float = 0.15  # small relative closeness bonus
    step_penalty: float = 0.02  # discourages hovering/orbiting

    safety_margin: float = 0.55  # surface-to-surface clearance threshold (m)
    safety_penalty: float = 1.5  # max quadratic penalty at zero clearance

    smoothness: float = 0.05  # weight on ||a_t - a_{t-1}||^2

    goal_bonus: float = 100.0
    collision_penalty: float = 100.0


@dataclass
class EnvConfig:
    """Physical, indoor arena, obstacle, sensor, and episode parameters."""

    # Indoor 10 m x 6 m x 3 m arena: x in [-5, 5], y in [-3, 3], z in [0, 3]
    arena_half_x: float = 5.0
    arena_half_y: float = 3.0
    arena_height: float = 3.0

    # Target flight parameters
    target_altitude: float = 1.4  # m
    target_xy_speed: float = 0.5  # m/s (cruise target within 0.7 m/s limit)
    goal_radius: float = 0.45  # m

    # Quadcopter physical parameters
    drone_radius: float = 0.20  # m
    max_accel: float = 1.5  # m/s^2 per axis
    max_xy_speed: float = 0.7  # m/s hard cap on planar forward velocity
    max_z_speed: float = 0.7  # m/s hard cap on vertical velocity
    drag: float = 0.2  # linear velocity damping (1/s)

    # Simulation timing
    dt: float = 0.1  # seconds per step (10 Hz)
    max_steps: int = 450  # 45 s max episode (~31 m possible at 0.7 m/s)

    # Dense static obstacles: [x, y, radius, height]
    num_obstacles: int = 6
    obstacle_radius_range: tuple[float, float] = (0.25, 0.42)
    obstacle_height_range: tuple[float, float] = (2.0, 3.0)
    min_obstacle_clearance: float = 0.80  # min passable gap between static obstacles (m)

    # Dynamic moving obstacles: [x, y, radius, height, vx, vy]
    num_dynamic_obstacles: int = 4
    dynamic_radius_range: tuple[float, float] = (0.20, 0.28)
    dynamic_height_range: tuple[float, float] = (1.8, 2.2)
    dynamic_speed_range: tuple[float, float] = (0.20, 0.45)  # m/s

    # Start/target placement constraints
    min_start_target_dist: float = 5.5  # m
    spawn_clearance: float = 0.75  # m from start/target centers to obstacle surface

    # Planar rangefinder (lidar) with radial closing speed per ray
    num_lidar_rays: int = 16
    lidar_max_range: float = 4.0  # m

    # Reward configuration
    rewards: RewardWeights = field(default_factory=RewardWeights)


class DroneObstacleAvoidanceEnv(gym.Env):
    """Indoor 10 m x 6 m dense dynamic obstacle-avoidance quadcopter environment.

    Action Space (`Box(3,)` in `[-1, 1]`):
        Normalized linear acceleration commands `[ax, ay, az]`, scaled by `max_accel`.
        Planar speed `hypot(vx, vy)` is physically clamped to `max_xy_speed` (0.7 m/s).

    Observation Space (`Box(9 + 2 * num_lidar_rays,)`, float32):
        - `[0:3]`               Relative vector to target: `(target - pos)` (m)
        - `[3]`                 Euclidean distance to target (m)
        - `[4:7]`               Quadcopter velocity: `(vx, vy, vz)` (m/s)
        - `[7]`                 Altitude error: `z - target_altitude` (m)
        - `[8]`                 Planar speed error: `hypot(vx, vy) - target_xy_speed` (m/s)
        - `[9:9+R]`             Normalized lidar distances in `[0, 1]` (static + dynamic + walls)
        - `[9+R:9+2R]`          Normalized relative closing speed along each ray in `[-1, 1]`
                                (positive = obstacle approaching drone along that ray)
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(
        self,
        config: EnvConfig | None = None,
        render_mode: str | None = None,
        fixed_obstacles: np.ndarray | None = None,
        fixed_dynamic_obstacles: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.config = config if config is not None else EnvConfig()
        self.render_mode = render_mode
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode={render_mode!r}. "
                f"Expected one of {self.metadata['render_modes']} or None."
            )

        # Optional fixed static obstacles: (N, 4) -> [x, y, radius, height]
        self._fixed_obstacles: np.ndarray | None = None
        if fixed_obstacles is not None:
            obs_arr = np.asarray(fixed_obstacles, dtype=np.float64)
            if obs_arr.ndim != 2 or obs_arr.shape[1] != 4:
                raise ValueError(
                    "fixed_obstacles must have shape (N, 4) with columns [x, y, radius, height]."
                )
            self._fixed_obstacles = obs_arr.copy()

        # Optional fixed dynamic obstacles: (M, 6) -> [x, y, radius, height, vx, vy]
        self._fixed_dynamic_obstacles: np.ndarray | None = None
        if fixed_dynamic_obstacles is not None:
            dyn_arr = np.asarray(fixed_dynamic_obstacles, dtype=np.float64)
            if dyn_arr.ndim != 2 or dyn_arr.shape[1] != 6:
                raise ValueError(
                    "fixed_dynamic_obstacles must have shape (M, 6) "
                    "with columns [x, y, radius, height, vx, vy]."
                )
            self._fixed_dynamic_obstacles = dyn_arr.copy()

        c = self.config
        self._arena_diag = float(
            np.sqrt((2.0 * c.arena_half_x) ** 2 + (2.0 * c.arena_half_y) ** 2 + c.arena_height**2)
        )
        # Max plausible radial closing speed between quadcopter and a dynamic obstacle
        self._max_closing_speed = max(c.max_xy_speed + c.dynamic_speed_range[1], 1e-6)

        # Precompute lidar unit direction vectors in XY plane (ray 0 along +x, CCW)
        angles = np.linspace(0.0, 2.0 * np.pi, c.num_lidar_rays, endpoint=False)
        self._ray_dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)  # (R, 2)

        # Action space: normalized acceleration [ax, ay, az]
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(3,),
            dtype=np.float32,
        )

        # Observation space bounds
        low = np.concatenate(
            [
                np.array(
                    [
                        -2.0 * c.arena_half_x,
                        -2.0 * c.arena_half_y,
                        -c.arena_height,
                        0.0,
                        -c.max_xy_speed,
                        -c.max_xy_speed,
                        -c.max_z_speed,
                        -c.arena_height,
                        -c.target_xy_speed,
                    ],
                    dtype=np.float32,
                ),
                np.zeros(c.num_lidar_rays, dtype=np.float32),
                -np.ones(c.num_lidar_rays, dtype=np.float32),
            ]
        )
        high = np.concatenate(
            [
                np.array(
                    [
                        2.0 * c.arena_half_x,
                        2.0 * c.arena_half_y,
                        c.arena_height,
                        self._arena_diag,
                        c.max_xy_speed,
                        c.max_xy_speed,
                        c.max_z_speed,
                        c.arena_height,
                        c.max_xy_speed,
                    ],
                    dtype=np.float32,
                ),
                np.ones(c.num_lidar_rays, dtype=np.float32),
                np.ones(c.num_lidar_rays, dtype=np.float32),
            ]
        )
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        # Runtime state
        self.pos = np.zeros(3, dtype=np.float64)
        self.vel = np.zeros(3, dtype=np.float64)
        self.target = np.zeros(3, dtype=np.float64)
        self.prev_action = np.zeros(3, dtype=np.float64)
        self.obstacles = np.zeros((0, 4), dtype=np.float64)
        self.dynamic_obstacles = np.zeros((0, 6), dtype=np.float64)
        self.trajectory: list[np.ndarray] = []
        self.step_count = 0
        self.initial_dist = 1.0
        self.prev_dist = 1.0

        # Lazy matplotlib handles for rendering
        self._fig: Any = None
        self._axes: Any = None

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        c = self.config
        options = options or {}

        margin = c.drone_radius + 0.55
        if "start" in options:
            start = np.asarray(options["start"], dtype=np.float64).copy()
        else:
            start = np.array(
                [
                    self.np_random.uniform(-c.arena_half_x + margin, c.arena_half_x - margin),
                    self.np_random.uniform(-c.arena_half_y + margin, c.arena_half_y - margin),
                    c.target_altitude,
                ],
                dtype=np.float64,
            )

        if "target" in options:
            target = np.asarray(options["target"], dtype=np.float64).copy()
        else:
            for _ in range(300):
                candidate = np.array(
                    [
                        self.np_random.uniform(-c.arena_half_x + margin, c.arena_half_x - margin),
                        self.np_random.uniform(-c.arena_half_y + margin, c.arena_half_y - margin),
                        c.target_altitude,
                    ],
                    dtype=np.float64,
                )
                if np.linalg.norm(candidate - start) >= c.min_start_target_dist:
                    target = candidate
                    break
            else:
                target = np.array([-start[0], -start[1], c.target_altitude], dtype=np.float64)

        self.pos = start
        self.vel = np.zeros(3, dtype=np.float64)
        self.prev_action = np.zeros(3, dtype=np.float64)
        self.target = target
        self.step_count = 0

        if self._fixed_obstacles is not None:
            self.obstacles = self._fixed_obstacles.copy()
        else:
            self.obstacles = self._generate_static_obstacles(start, target)

        if self._fixed_dynamic_obstacles is not None:
            self.dynamic_obstacles = self._fixed_dynamic_obstacles.copy()
        else:
            self.dynamic_obstacles = self._generate_dynamic_obstacles(start, target)

        self.initial_dist = max(float(np.linalg.norm(self.target - self.pos)), 1e-6)
        self.prev_dist = self.initial_dist
        self.trajectory = [self.pos.copy()]

        obs = self._get_obs()
        info = self._get_info(
            reward_terms={},
            collision_type=None,
            is_success=False,
            min_clearance=self._compute_min_clearance(),
        )
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        c = self.config
        rw = c.rewards

        act = np.asarray(action, dtype=np.float64)
        if act.shape != (3,):
            raise ValueError(f"Expected action of shape (3,), got {act.shape}.")
        act = np.clip(act, -1.0, 1.0)

        # 1. Advance dynamic obstacles first
        self._step_dynamic_obstacles()

        # 2. Advance quadcopter kinematics (semi-implicit Euler with drag)
        accel = act * c.max_accel - c.drag * self.vel
        self.vel = self.vel + accel * c.dt

        # Strictly enforce forward/planar velocity <= max_xy_speed (0.7 m/s)
        xy_speed = float(np.hypot(self.vel[0], self.vel[1]))
        if xy_speed > c.max_xy_speed:
            scale = c.max_xy_speed / xy_speed
            self.vel[0] *= scale
            self.vel[1] *= scale
            xy_speed = c.max_xy_speed

        # Enforce vertical speed limit
        self.vel[2] = float(np.clip(self.vel[2], -c.max_z_speed, c.max_z_speed))

        self.pos = self.pos + self.vel * c.dt
        self.step_count += 1
        self.trajectory.append(self.pos.copy())

        # 3. Compute state quantities and rewards
        curr_dist = float(np.linalg.norm(self.target - self.pos))
        alt_error = float(self.pos[2] - c.target_altitude)
        speed_error = xy_speed - c.target_xy_speed
        min_clearance = self._compute_min_clearance()

        r_altitude = rw.altitude * float(np.exp(-((alt_error / rw.altitude_sigma) ** 2)))
        r_speed = rw.xy_speed * float(np.exp(-((speed_error / rw.xy_speed_sigma) ** 2)))
        r_progress = rw.progress * (self.prev_dist - curr_dist)
        relative_closeness = float(np.clip(1.0 - curr_dist / self.initial_dist, -1.0, 1.0))
        r_proximity = rw.proximity * relative_closeness
        r_step = -rw.step_penalty

        # Soft safety-margin penalty when close to static/dynamic obstacles or walls
        if min_clearance < rw.safety_margin:
            deficit = (rw.safety_margin - max(min_clearance, 0.0)) / rw.safety_margin
            r_safety = -rw.safety_penalty * float(deficit**2)
        else:
            r_safety = 0.0

        # Smoothness penalty to reduce jerky accelerations
        action_delta = act - self.prev_action
        r_smoothness = -rw.smoothness * float(np.dot(action_delta, action_delta))

        collision_type = self._check_collision()
        is_collision = collision_type is not None
        is_success = (not is_collision) and (curr_dist <= c.goal_radius)

        r_collision = -rw.collision_penalty if is_collision else 0.0
        r_goal = rw.goal_bonus if is_success else 0.0

        total_reward = float(
            r_altitude
            + r_speed
            + r_progress
            + r_proximity
            + r_step
            + r_safety
            + r_smoothness
            + r_collision
            + r_goal
        )

        self.prev_dist = curr_dist
        self.prev_action = act.copy()
        terminated = bool(is_collision or is_success)
        truncated = bool((not terminated) and (self.step_count >= c.max_steps))

        reward_terms = {
            "altitude": r_altitude,
            "xy_speed": r_speed,
            "progress": r_progress,
            "proximity": r_proximity,
            "step": r_step,
            "safety": r_safety,
            "smoothness": r_smoothness,
            "collision": r_collision,
            "goal": r_goal,
        }

        obs = self._get_obs()
        info = self._get_info(
            reward_terms=reward_terms,
            collision_type=collision_type,
            is_success=is_success,
            min_clearance=min_clearance,
        )
        return obs, total_reward, terminated, truncated, info

    def _generate_static_obstacles(self, start: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Generate dense non-overlapping static cylindrical obstacles."""
        c = self.config
        obstacles: list[list[float]] = []
        r_min, r_max = c.obstacle_radius_range
        h_min, h_max = c.obstacle_height_range

        for _ in range(max(c.num_obstacles * 120, 1)):
            if len(obstacles) >= c.num_obstacles:
                break
            radius = float(self.np_random.uniform(r_min, r_max))
            height = float(self.np_random.uniform(h_min, h_max))
            margin = radius + c.drone_radius + 0.35
            x = float(self.np_random.uniform(-c.arena_half_x + margin, c.arena_half_x - margin))
            y = float(self.np_random.uniform(-c.arena_half_y + margin, c.arena_half_y - margin))

            if np.hypot(x - start[0], y - start[1]) < radius + c.drone_radius + c.spawn_clearance:
                continue
            if np.hypot(x - target[0], y - target[1]) < radius + c.goal_radius + c.spawn_clearance:
                continue
            if any(
                np.hypot(x - ox, y - oy) < radius + orad + c.min_obstacle_clearance
                for ox, oy, orad, _ in obstacles
            ):
                continue

            obstacles.append([x, y, radius, height])

        if not obstacles:
            return np.zeros((0, 4), dtype=np.float64)
        return np.asarray(obstacles, dtype=np.float64)

    def _generate_dynamic_obstacles(self, start: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Generate moving cylindrical obstacles clear of start, target, and static pillars."""
        c = self.config
        dyn: list[list[float]] = []
        r_min, r_max = c.dynamic_radius_range
        h_min, h_max = c.dynamic_height_range
        v_min, v_max = c.dynamic_speed_range

        for _ in range(max(c.num_dynamic_obstacles * 150, 1)):
            if len(dyn) >= c.num_dynamic_obstacles:
                break
            radius = float(self.np_random.uniform(r_min, r_max))
            height = float(self.np_random.uniform(h_min, h_max))
            margin = radius + 0.3
            x = float(self.np_random.uniform(-c.arena_half_x + margin, c.arena_half_x - margin))
            y = float(self.np_random.uniform(-c.arena_half_y + margin, c.arena_half_y - margin))

            # Keep initial spawn clear of start/target so episode never starts in danger
            if np.hypot(x - start[0], y - start[1]) < radius + c.drone_radius + c.spawn_clearance:
                continue
            if np.hypot(x - target[0], y - target[1]) < radius + c.goal_radius + 0.45:
                continue
            if any(
                np.hypot(x - ox, y - oy) < radius + orad + 0.15
                for ox, oy, orad, _ in self.obstacles
            ):
                continue
            if any(
                np.hypot(x - dx, y - dy) < radius + drad + 0.25
                for dx, dy, drad, _, _, _ in dyn
            ):
                continue

            speed = float(self.np_random.uniform(v_min, v_max))
            angle = float(self.np_random.uniform(0.0, 2.0 * np.pi))
            vx = speed * float(np.cos(angle))
            vy = speed * float(np.sin(angle))
            dyn.append([x, y, radius, height, vx, vy])

        if not dyn:
            return np.zeros((0, 6), dtype=np.float64)
        return np.asarray(dyn, dtype=np.float64)

    def _step_dynamic_obstacles(self) -> None:
        """Advance dynamic obstacles with wall, static-pillar, and mutual bounces."""
        n = self.dynamic_obstacles.shape[0]
        if n == 0:
            return

        c = self.config
        dt = c.dt
        dyn = self.dynamic_obstacles

        # Integrate positions
        dyn[:, 0] += dyn[:, 4] * dt
        dyn[:, 1] += dyn[:, 5] * dt

        # Reflect off arena walls
        for i in range(n):
            r = dyn[i, 2]
            max_x = c.arena_half_x - r
            max_y = c.arena_half_y - r
            if dyn[i, 0] < -max_x:
                dyn[i, 0] = -max_x
                dyn[i, 4] = abs(dyn[i, 4])
            elif dyn[i, 0] > max_x:
                dyn[i, 0] = max_x
                dyn[i, 4] = -abs(dyn[i, 4])
            if dyn[i, 1] < -max_y:
                dyn[i, 1] = -max_y
                dyn[i, 5] = abs(dyn[i, 5])
            elif dyn[i, 1] > max_y:
                dyn[i, 1] = max_y
                dyn[i, 5] = -abs(dyn[i, 5])

        # Bounce off static obstacles
        for i in range(n):
            xi, yi, ri, _, vx, vy = dyn[i]
            for ox, oy, orad, _ in self.obstacles:
                dx = xi - ox
                dy = yi - oy
                dist = float(np.hypot(dx, dy))
                min_dist = ri + orad + 0.02
                if dist < min_dist:
                    if dist > 1e-8:
                        nx, ny = dx / dist, dy / dist
                    else:
                        nx, ny = 1.0, 0.0
                    # Push out along normal
                    xi = ox + nx * min_dist
                    yi = oy + ny * min_dist
                    vn = vx * nx + vy * ny
                    if vn < 0.0:
                        vx -= 2.0 * vn * nx
                        vy -= 2.0 * vn * ny
            dyn[i, 0], dyn[i, 1], dyn[i, 4], dyn[i, 5] = xi, yi, vx, vy

        # Elastic equal-mass bounce between pairs of dynamic obstacles
        for i in range(n):
            for j in range(i + 1, n):
                dx = dyn[j, 0] - dyn[i, 0]
                dy = dyn[j, 1] - dyn[i, 1]
                dist = float(np.hypot(dx, dy))
                min_dist = dyn[i, 2] + dyn[j, 2] + 0.02
                if dist < min_dist:
                    if dist > 1e-8:
                        nx, ny = dx / dist, dy / dist
                    else:
                        nx, ny = 1.0, 0.0
                    overlap = 0.5 * (min_dist - dist)
                    dyn[i, 0] -= nx * overlap
                    dyn[i, 1] -= ny * overlap
                    dyn[j, 0] += nx * overlap
                    dyn[j, 1] += ny * overlap
                    # Relative velocity along normal
                    dvx = dyn[j, 4] - dyn[i, 4]
                    dvy = dyn[j, 5] - dyn[i, 5]
                    vn = dvx * nx + dvy * ny
                    if vn < 0.0:
                        dyn[i, 4] += vn * nx
                        dyn[i, 5] += vn * ny
                        dyn[j, 4] -= vn * nx
                        dyn[j, 5] -= vn * ny

    def _compute_min_clearance(self) -> float:
        """Return minimum surface-to-surface clearance from walls, floor, ceiling, and obstacles."""
        c = self.config
        x, y, z = self.pos
        r = c.drone_radius

        clearance = min(
            z - r,
            (c.arena_height - r) - z,
            (c.arena_half_x - r) - abs(x),
            (c.arena_half_y - r) - abs(y),
        )

        if self.obstacles.shape[0] > 0:
            active = self.obstacles[self.obstacles[:, 3] >= (z - r)]
            if active.shape[0] > 0:
                dists = np.hypot(x - active[:, 0], y - active[:, 1]) - (active[:, 2] + r)
                clearance = min(clearance, float(np.min(dists)))

        if self.dynamic_obstacles.shape[0] > 0:
            active_d = self.dynamic_obstacles[self.dynamic_obstacles[:, 3] >= (z - r)]
            if active_d.shape[0] > 0:
                dists_d = np.hypot(x - active_d[:, 0], y - active_d[:, 1]) - (active_d[:, 2] + r)
                clearance = min(clearance, float(np.min(dists_d)))

        return float(clearance)

    def _check_collision(self) -> str | None:
        """Return collision source name or None if collision-free."""
        c = self.config
        x, y, z = self.pos
        r = c.drone_radius

        if z <= r:
            return "floor"
        if z >= c.arena_height - r:
            return "ceiling"
        if abs(x) >= c.arena_half_x - r or abs(y) >= c.arena_half_y - r:
            return "wall"

        for ox, oy, orad, oheight in self.obstacles:
            if z - r <= oheight and np.hypot(x - ox, y - oy) <= orad + r:
                return "static_obstacle"

        for dx, dy, drad, dheight, _, _ in self.dynamic_obstacles:
            if z - r <= dheight and np.hypot(x - dx, y - dy) <= drad + r:
                return "dynamic_obstacle"

        return None

    def _ray_cast_cylinders(
        self, obstacles: np.ndarray, obs_vx: np.ndarray, obs_vy: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (distance, closing_speed) arrays of shape (R,) for a set of cylinders."""
        c = self.config
        r_count = c.num_lidar_rays
        if obstacles.shape[0] == 0:
            return (
                np.full(r_count, np.inf, dtype=np.float64),
                np.zeros(r_count, dtype=np.float64),
            )

        px, py, pz = self.pos
        active_mask = obstacles[:, 3] >= (pz - c.drone_radius)
        if not np.any(active_mask):
            return (
                np.full(r_count, np.inf, dtype=np.float64),
                np.zeros(r_count, dtype=np.float64),
            )

        active = obstacles[active_mask]
        avx = obs_vx[active_mask]
        avy = obs_vy[active_mask]

        dx = self._ray_dirs[:, 0]
        dy = self._ray_dirs[:, 1]

        oc_x = active[:, 0] - px
        oc_y = active[:, 1] - py
        radii = active[:, 2]

        proj = np.outer(dx, oc_x) + np.outer(dy, oc_y)  # (R, M)
        oc_sq = (oc_x**2 + oc_y**2)[None, :]
        r_sq = (radii**2)[None, :]
        disc = r_sq - (oc_sq - proj**2)

        valid = (disc >= 0.0) & (proj >= 0.0)
        sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
        t_hit = np.where(valid, proj - sqrt_disc, np.inf)
        inside = oc_sq <= r_sq
        t_hit = np.where(inside, 0.0, t_hit)
        t_hit = np.where(t_hit >= 0.0, t_hit, np.inf)

        best_idx = np.argmin(t_hit, axis=1)
        min_t = t_hit[np.arange(r_count), best_idx]

        # Closing speed along each ray: (v_drone - v_obs) . ray_dir
        # Positive means drone and hit surface are closing in along the ray.
        rel_vx = self.vel[0] - avx[best_idx]
        rel_vy = self.vel[1] - avy[best_idx]
        closing = np.where(np.isfinite(min_t), rel_vx * dx + rel_vy * dy, 0.0)
        return min_t, closing

    def _compute_lidar(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute normalized lidar distances [0, 1] and closing speeds [-1, 1]."""
        c = self.config
        max_r = c.lidar_max_range
        px, py, _ = self.pos
        dx = self._ray_dirs[:, 0]
        dy = self._ray_dirs[:, 1]

        # 1. Arena walls (stationary)
        with np.errstate(divide="ignore", invalid="ignore"):
            tx_pos = np.where(dx > 1e-9, (c.arena_half_x - px) / dx, np.inf)
            tx_neg = np.where(dx < -1e-9, (-c.arena_half_x - px) / dx, np.inf)
            ty_pos = np.where(dy > 1e-9, (c.arena_half_y - py) / dy, np.inf)
            ty_neg = np.where(dy < -1e-9, (-c.arena_half_y - py) / dy, np.inf)
        wall_t = np.minimum.reduce([tx_pos, tx_neg, ty_pos, ty_neg])
        wall_t = np.where(wall_t >= 0.0, wall_t, max_r)
        wall_closing = self.vel[0] * dx + self.vel[1] * dy

        dists = np.minimum(wall_t, max_r)
        closing = np.where(wall_t <= max_r, wall_closing, 0.0)

        # 2. Static cylindrical obstacles (zero velocity)
        if self.obstacles.shape[0] > 0:
            zeros = np.zeros(self.obstacles.shape[0], dtype=np.float64)
            s_dist, s_close = self._ray_cast_cylinders(self.obstacles, zeros, zeros)
            closer = s_dist < dists
            dists = np.where(closer, s_dist, dists)
            closing = np.where(closer, s_close, closing)

        # 3. Dynamic moving obstacles
        if self.dynamic_obstacles.shape[0] > 0:
            d_dist, d_close = self._ray_cast_cylinders(
                self.dynamic_obstacles[:, :4],
                self.dynamic_obstacles[:, 4],
                self.dynamic_obstacles[:, 5],
            )
            closer = d_dist < dists
            dists = np.where(closer, d_dist, dists)
            closing = np.where(closer, d_close, closing)

        dists_norm = (np.clip(dists, 0.0, max_r) / max_r).astype(np.float32)
        closing_norm = np.clip(closing / self._max_closing_speed, -1.0, 1.0).astype(np.float32)
        return dists_norm, closing_norm

    def _get_obs(self) -> np.ndarray:
        c = self.config
        rel_target = self.target - self.pos
        dist = float(np.linalg.norm(rel_target))
        xy_speed = float(np.hypot(self.vel[0], self.vel[1]))
        alt_error = float(self.pos[2] - c.target_altitude)
        speed_error = xy_speed - c.target_xy_speed
        lidar_dist, lidar_closing = self._compute_lidar()

        obs = np.concatenate(
            [
                rel_target.astype(np.float32),
                np.array(
                    [
                        dist,
                        self.vel[0],
                        self.vel[1],
                        self.vel[2],
                        alt_error,
                        speed_error,
                    ],
                    dtype=np.float32,
                ),
                lidar_dist,
                lidar_closing,
            ]
        )
        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    def _get_info(
        self,
        *,
        reward_terms: dict[str, float],
        collision_type: str | None,
        is_success: bool,
        min_clearance: float,
    ) -> dict[str, Any]:
        xy_speed = float(np.hypot(self.vel[0], self.vel[1]))
        return {
            "position": self.pos.copy(),
            "velocity": self.vel.copy(),
            "target": self.target.copy(),
            "distance_to_target": float(np.linalg.norm(self.target - self.pos)),
            "altitude": float(self.pos[2]),
            "altitude_error": float(self.pos[2] - self.config.target_altitude),
            "xy_speed": xy_speed,
            "xy_speed_error": xy_speed - self.config.target_xy_speed,
            "min_clearance": float(min_clearance),
            "dynamic_obstacles": self.dynamic_obstacles.copy(),
            "collision_type": collision_type,
            "is_collision": collision_type is not None,
            "is_success": is_success,
            "step_count": self.step_count,
            "reward_terms": reward_terms,
        }

    def render(self) -> np.ndarray | None:
        if self.render_mode is None:
            return None

        try:
            import matplotlib.pyplot as plt
            from matplotlib.patches import Circle
        except ImportError as exc:
            raise ImportError(
                "Rendering requires matplotlib. Install it with: pip install matplotlib"
            ) from exc

        c = self.config
        if self._fig is None or self._axes is None:
            if self.render_mode == "human":
                plt.ion()
            self._fig, self._axes = plt.subplots(1, 2, figsize=(11, 4.6))

        ax_xy, ax_z = self._axes
        ax_xy.clear()
        ax_z.clear()

        # Left panel: top-down 10 m x 6 m indoor arena
        ax_xy.set_xlim(-c.arena_half_x, c.arena_half_x)
        ax_xy.set_ylim(-c.arena_half_y, c.arena_half_y)
        ax_xy.set_aspect("equal")
        ax_xy.set_title("Indoor Top-Down View (10 m x 6 m)")
        ax_xy.set_xlabel("X (m)")
        ax_xy.set_ylabel("Y (m)")
        ax_xy.grid(True, alpha=0.3)

        # Static obstacles
        for ox, oy, orad, _ in self.obstacles:
            ax_xy.add_patch(Circle((ox, oy), orad, color="slategray", alpha=0.85))

        # Dynamic obstacles + velocity arrows
        for dx, dy, drad, _, vx, vy in self.dynamic_obstacles:
            ax_xy.add_patch(Circle((dx, dy), drad, color="crimson", alpha=0.8))
            ax_xy.arrow(
                dx,
                dy,
                vx * 1.2,
                vy * 1.2,
                head_width=0.12,
                head_length=0.12,
                fc="darkred",
                ec="darkred",
            )

        # Target
        ax_xy.add_patch(
            Circle((self.target[0], self.target[1]), c.goal_radius, color="limegreen", alpha=0.5)
        )
        ax_xy.plot(self.target[0], self.target[1], "g*", markersize=12, label="Target")

        # Trajectory
        traj = np.asarray(self.trajectory)
        if traj.shape[0] > 1:
            ax_xy.plot(traj[:, 0], traj[:, 1], "b-", linewidth=1.2, alpha=0.75)

        # Lidar rays colored by closing speed (red = approaching, cyan = receding/static)
        lidar_dist, lidar_closing = self._compute_lidar()
        for i, (d_norm, close_norm) in enumerate(zip(lidar_dist, lidar_closing)):
            d = float(d_norm) * c.lidar_max_range
            end_x = self.pos[0] + self._ray_dirs[i, 0] * d
            end_y = self.pos[1] + self._ray_dirs[i, 1] * d
            color = "orangered" if close_norm > 0.25 else "c"
            ax_xy.plot([self.pos[0], end_x], [self.pos[1], end_y], color=color, linewidth=0.7, alpha=0.6)

        ax_xy.add_patch(Circle((self.pos[0], self.pos[1]), c.drone_radius, color="royalblue"))
        ax_xy.legend(loc="upper right", fontsize=8)

        # Right panel: altitude profile
        steps = np.arange(traj.shape[0])
        ax_z.plot(steps, traj[:, 2], "b-", linewidth=1.5, label="Quadcopter z")
        ax_z.axhline(
            c.target_altitude,
            color="orange",
            linestyle="--",
            label=f"Target ({c.target_altitude} m)",
        )
        ax_z.set_ylim(0.0, c.arena_height)
        ax_z.set_xlim(0, max(50, self.step_count + 5))
        ax_z.set_title("Altitude Profile (Z)")
        ax_z.set_xlabel("Step")
        ax_z.set_ylabel("Height (m)")
        ax_z.grid(True, alpha=0.3)
        ax_z.legend(loc="upper right", fontsize=8)

        xy_speed = float(np.hypot(self.vel[0], self.vel[1]))
        dist = float(np.linalg.norm(self.target - self.pos))
        self._fig.suptitle(
            f"Step {self.step_count} | z={self.pos[2]:.2f}m | v_xy={xy_speed:.2f}/{c.max_xy_speed:.1f}m/s | dist={dist:.2f}m",
            fontsize=10,
        )
        self._fig.tight_layout()

        if self.render_mode == "human":
            self._fig.canvas.draw()
            self._fig.canvas.flush_events()
            plt.pause(0.001)
            return None

        self._fig.canvas.draw()
        rgba = np.asarray(self._fig.canvas.buffer_rgba())
        return rgba[:, :, :3].copy()

    def close(self) -> None:
        if self._fig is not None:
            import matplotlib.pyplot as plt

            plt.close(self._fig)
            self._fig = None
            self._axes = None


def register_drone_env(env_id: str = "DroneObstacleAvoidance-v0") -> None:
    """Register the environment with Gymnasium's global registry."""
    if env_id not in gym.registry:
        gym.register(
            id=env_id,
            entry_point="drone_env:DroneObstacleAvoidanceEnv",
        )
