# Indoor Dynamic Obstacle-Avoidance Quadcopter (Gymnasium)

A Gymnasium reinforcement learning environment for autonomous quadcopter navigation in a **dense `10 m × 6 m` indoor environment** with **static and dynamic moving obstacles**, strictly capping planar forward velocity within **`0.7 m/s`**.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Optional for `render_mode="human"` or `"rgb_array"`:

```powershell
pip install matplotlib
```

## Quick Start

```powershell
python demo.py
python -m unittest test_drone_env.py -v
```

## Default Environment Parameters

| Parameter | Default | Description |
| --- | --- | --- |
| Indoor arena | `10 m × 6 m × 3 m` | `x ∈ [-5, 5]`, `y ∈ [-3, 3]`, `z ∈ [0, 3]` |
| Static obstacles | `6` cylinders | Radius `0.25–0.42 m`, min gap `0.80 m` |
| Dynamic obstacles | `4` moving cylinders | Radius `0.20–0.28 m`, speed `0.20–0.45 m/s`, bounce off walls/pillars/each other |
| Quadcopter radius | `0.20 m` | Physical collision radius |
| Forward (XY) velocity limit | `<= 0.7 m/s` | Hard planar speed clamp (`max_xy_speed`) |
| Cruise XY speed target | `0.5 m/s` | Gaussian reward target within `0.7 m/s` |
| Target altitude | `1.4 m` | Gaussian reward target |
| Goal radius | `0.45 m` | Success threshold |
| Timestep / horizon | `0.1 s` / `450` steps | 10 Hz control, 45 s max episode |

## Spaces

- **Action space**: `Box(low=-1, high=1, shape=(3,), dtype=float32)` — normalized linear acceleration `[ax, ay, az]` scaled by `max_accel` (`1.5 m/s²`).
- **Observation space**: `Box(shape=(41,), dtype=float32)` with default `num_lidar_rays=16`:
  - `[0:3]` Relative vector to target `(dx, dy, dz)` (m)
  - `[3]` Distance to target (m)
  - `[4:7]` Velocity `(vx, vy, vz)` (m/s)
  - `[7]` Altitude error `z - 1.4` (m)
  - `[8]` Planar speed error `hypot(vx, vy) - 0.5` (m/s)
  - `[9:25]` Normalized planar lidar distances in `[0, 1]` (walls + static + dynamic)
  - `[25:41]` Normalized radial closing speeds in `[-1, 1]` (positive = approaching)

## Reward Structure

Every component is returned in `info["reward_terms"]`:

| Term | Formula | Default Weight |
| --- | --- | --- |
| Altitude | `exp(-((z - 1.4) / 0.25)^2)` | `+1.0` |
| XY speed | `exp(-((v_xy - 0.5) / 0.15)^2)` | `+0.8` |
| Progress | `prev_dist - curr_dist` | `+12.0` |
| Proximity | `clip(1 - curr_dist / initial_dist, -1, 1)` | `+0.15` |
| Step penalty | `-step_penalty` | `-0.02` |
| Safety margin | `-((0.55 - clearance) / 0.55)^2` when `clearance < 0.55 m` | `-1.5` |
| Action smoothness | `-||a_t - a_{t-1}||^2` | `-0.05` |
| Goal bonus | `+100.0` on reaching target | `+100.0` |
| Collision penalty | `-100.0` on static/dynamic/wall/floor/ceiling hit | `-100.0` |

## Curriculum Training Example (Stable-Baselines3)

```python
from stable_baselines3 import PPO
from drone_env import DroneObstacleAvoidanceEnv, EnvConfig

# Stage 1: sparse static room
env = DroneObstacleAvoidanceEnv(config=EnvConfig(num_obstacles=3, num_dynamic_obstacles=0))
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=150_000)

# Stage 2: dense room with dynamic obstacles
env2 = DroneObstacleAvoidanceEnv(config=EnvConfig(num_obstacles=6, num_dynamic_obstacles=4))
model.set_env(env2)
model.learn(total_timesteps=300_000)
model.save("ppo_indoor_dynamic_quadcopter")
```
