"""Demo, check_env(), and multi-episode benchmark for the indoor dynamic drone env."""

from __future__ import annotations

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np

from drone_env import DroneObstacleAvoidanceEnv, EnvConfig, register_drone_env


def dynamic_heuristic_policy(obs: np.ndarray, env: DroneObstacleAvoidanceEnv) -> np.ndarray:
    """Velocity-aware potential-field baseline using lidar range and closing speed."""
    c = env.config
    n_rays = c.num_lidar_rays
    rel_target = obs[0:3]
    vel = obs[4:7]
    alt_error = obs[7]
    lidar_dist = obs[9 : 9 + n_rays]
    lidar_closing = obs[9 + n_rays : 9 + 2 * n_rays]

    to_target_xy = rel_target[:2]
    dist_xy = float(np.linalg.norm(to_target_xy))
    if dist_xy > 1e-6:
        attract = (to_target_xy / dist_xy) * c.target_xy_speed
    else:
        attract = np.zeros(2)

    angles = np.linspace(0.0, 2.0 * np.pi, n_rays, endpoint=False)
    repulse = np.zeros(2)
    for angle, d_norm, close_norm in zip(angles, lidar_dist, lidar_closing):
        dist_m = float(d_norm) * c.lidar_max_range
        # Boost repulsion when an obstacle is both close and actively approaching
        approach_boost = 1.0 + 1.5 * max(0.0, float(close_norm))
        trigger_m = 1.45 if close_norm > 0.1 else 1.15
        if dist_m < trigger_m:
            strength = ((trigger_m - dist_m) / trigger_m) ** 2
            ray_dir = np.array([np.cos(angle), np.sin(angle)])
            # Radial push away + gentle tangential slide to avoid head-on deadlock
            tangent = np.array([-ray_dir[1], ray_dir[0]])
            side = 1.0 if float(np.dot(tangent, attract)) >= 0.0 else -1.0
            repulse += (-ray_dir * 1.8 + tangent * side * 0.45) * strength * approach_boost

    v_cmd_xy = attract + repulse
    v_norm = float(np.linalg.norm(v_cmd_xy))
    max_cmd = min(c.max_xy_speed, max(c.target_xy_speed, v_norm))
    if v_norm > 1e-6:
        v_cmd_xy = (v_cmd_xy / v_norm) * max_cmd

    ax_ay = 2.5 * (v_cmd_xy - vel[:2])
    az = -3.0 * alt_error - 2.0 * vel[2]
    action = np.array([ax_ay[0], ax_ay[1], az], dtype=np.float32) / c.max_accel
    return np.clip(action, -1.0, 1.0)


def main() -> None:
    print("1) Running Gymnasium check_env()...")
    env = DroneObstacleAvoidanceEnv()
    check_env(env.unwrapped, skip_render_check=True)
    print("   check_env() passed!")

    print("\n2) Registering and creating via gymnasium.make()...")
    register_drone_env("DroneObstacleAvoidance-v0")
    reg_env = gym.make("DroneObstacleAvoidance-v0")
    obs, info = reg_env.reset(seed=42)
    c = reg_env.unwrapped.config
    print(f"   Arena: {2*c.arena_half_x:.0f}m x {2*c.arena_half_y:.0f}m x {c.arena_height:.0f}m")
    print(
        f"   Static obstacles: {c.num_obstacles} | Dynamic obstacles: {c.num_dynamic_obstacles} | "
        f"Max XY speed: {c.max_xy_speed} m/s"
    )
    print(f"   Obs shape: {obs.shape}, Action shape: {reg_env.action_space.shape}")
    print(
        f"   Start: {np.round(info['position'], 2)}, "
        f"Target: {np.round(info['target'], 2)}, "
        f"Initial dist: {info['distance_to_target']:.2f} m"
    )
    reg_env.close()

    print("\n3) Running 20-episode dynamic obstacle benchmark (baseline heuristic)...")
    eval_env = DroneObstacleAvoidanceEnv(config=EnvConfig())
    successes = 0
    collisions: dict[str, int] = {}
    timeouts = 0
    max_xy_seen = 0.0
    alt_errors: list[float] = []
    min_clearances: list[float] = []
    rewards: list[float] = []

    for ep_seed in range(20):
        obs, info = eval_env.reset(seed=ep_seed)
        ep_reward = 0.0
        ep_min_clr = info["min_clearance"]
        terminated = False
        truncated = False
        while not (terminated or truncated):
            action = dynamic_heuristic_policy(obs, eval_env)
            obs, reward, terminated, truncated, info = eval_env.step(action)
            ep_reward += reward
            max_xy_seen = max(max_xy_seen, info["xy_speed"])
            alt_errors.append(abs(info["altitude_error"]))
            ep_min_clr = min(ep_min_clr, info["min_clearance"])

        rewards.append(ep_reward)
        min_clearances.append(ep_min_clr)
        if info["is_success"]:
            successes += 1
        elif info["is_collision"]:
            ctype = str(info["collision_type"])
            collisions[ctype] = collisions.get(ctype, 0) + 1
        else:
            timeouts += 1

    print(f"   Successes: {successes}/20 | Timeouts: {timeouts} | Collisions: {collisions}")
    print(f"   Mean episode reward: {np.mean(rewards):.2f}")
    print(
        f"   Max XY speed observed: {max_xy_seen:.4f} m/s "
        f"(limit {eval_env.config.max_xy_speed:.2f} m/s)"
    )
    print(f"   Mean |altitude error|: {np.mean(alt_errors):.4f} m (target 1.4 m)")
    print(f"   Mean min clearance: {np.mean(min_clearances):.3f} m")
    eval_env.close()


if __name__ == "__main__":
    main()
