"""Unit tests for the indoor 10 m x 6 m dynamic obstacle-avoidance quadcopter env."""

from __future__ import annotations

import unittest

from gymnasium.utils.env_checker import check_env
import numpy as np

from drone_env import DroneObstacleAvoidanceEnv, EnvConfig


class TestDroneObstacleAvoidanceEnv(unittest.TestCase):
    def test_gymnasium_check_env(self) -> None:
        env = DroneObstacleAvoidanceEnv()
        check_env(env.unwrapped, skip_render_check=True)
        env.close()

    def test_arena_dimensions_and_defaults(self) -> None:
        env = DroneObstacleAvoidanceEnv()
        c = env.config
        self.assertEqual(2.0 * c.arena_half_x, 10.0)
        self.assertEqual(2.0 * c.arena_half_y, 6.0)
        self.assertEqual(c.target_altitude, 1.4)
        self.assertEqual(c.max_xy_speed, 0.7)
        self.assertGreater(c.num_obstacles, 0)
        self.assertGreater(c.num_dynamic_obstacles, 0)
        env.close()

    def test_seeded_reset_determinism(self) -> None:
        env1 = DroneObstacleAvoidanceEnv()
        env2 = DroneObstacleAvoidanceEnv()
        obs1, info1 = env1.reset(seed=123)
        obs2, info2 = env2.reset(seed=123)
        np.testing.assert_allclose(obs1, obs2)
        np.testing.assert_allclose(info1["position"], info2["position"])
        np.testing.assert_allclose(info1["target"], info2["target"])
        np.testing.assert_allclose(env1.obstacles, env2.obstacles)
        np.testing.assert_allclose(env1.dynamic_obstacles, env2.dynamic_obstacles)
        env1.close()
        env2.close()

    def test_xy_velocity_capped_within_0_7(self) -> None:
        env = DroneObstacleAvoidanceEnv(
            fixed_obstacles=np.zeros((0, 4)),
            fixed_dynamic_obstacles=np.zeros((0, 6)),
        )
        env.reset(seed=0, options={"start": [-4.0, 0.0, 1.4], "target": [4.0, 0.0, 1.4]})
        for _ in range(30):
            _, _, term, trunc, info = env.step(np.array([1.0, 1.0, 0.0], dtype=np.float32))
            self.assertLessEqual(info["xy_speed"], 0.7 + 1e-6)
            if term or trunc:
                break
        env.close()

    def test_dynamic_obstacles_move_and_bounce_off_walls(self) -> None:
        dyn = np.array([[4.65, 0.0, 0.25, 2.0, 0.5, 0.0]], dtype=np.float64)
        env = DroneObstacleAvoidanceEnv(
            fixed_obstacles=np.zeros((0, 4)),
            fixed_dynamic_obstacles=dyn,
        )
        env.reset(seed=0, options={"start": [-4.0, 0.0, 1.4], "target": [-2.0, 0.0, 1.4]})
        x0 = env.dynamic_obstacles[0, 0]
        for _ in range(10):
            env.step(np.zeros(3, dtype=np.float32))
        # Obstacle should stay inside wall (x <= 5.0 - 0.25 = 4.75) and reverse vx
        self.assertLessEqual(env.dynamic_obstacles[0, 0], 4.75 + 1e-9)
        self.assertLess(env.dynamic_obstacles[0, 4], 0.0)
        self.assertNotEqual(env.dynamic_obstacles[0, 0], x0)
        env.close()

    def test_lidar_detects_dynamic_obstacle_and_closing_speed(self) -> None:
        # Dynamic obstacle directly on +x moving left toward stationary drone at 0.4 m/s
        dyn = np.array([[2.0, 0.0, 0.3, 2.0, -0.4, 0.0]], dtype=np.float64)
        env = DroneObstacleAvoidanceEnv(
            fixed_obstacles=np.zeros((0, 4)),
            fixed_dynamic_obstacles=dyn,
        )
        obs, _ = env.reset(seed=0, options={"start": [0.0, 0.0, 1.4], "target": [-3.0, 0.0, 1.4]})
        r_count = env.config.num_lidar_rays
        ray0_dist_m = obs[9] * env.config.lidar_max_range
        ray0_closing = obs[9 + r_count]
        # Surface at x = 2.0 - 0.3 = 1.7 m
        self.assertAlmostEqual(ray0_dist_m, 1.7, places=4)
        # Positive closing speed because obstacle is moving toward the drone
        self.assertGreater(ray0_closing, 0.0)
        env.close()

    def test_dynamic_obstacle_collision_penalty(self) -> None:
        # Moving obstacle headed straight into stationary drone
        dyn = np.array([[0.55, 0.0, 0.25, 2.0, -0.45, 0.0]], dtype=np.float64)
        env = DroneObstacleAvoidanceEnv(
            fixed_obstacles=np.zeros((0, 4)),
            fixed_dynamic_obstacles=dyn,
        )
        env.reset(seed=0, options={"start": [0.0, 0.0, 1.4], "target": [-3.0, 0.0, 1.4]})
        term = False
        info = {}
        for _ in range(20):
            _, _, term, _, info = env.step(np.zeros(3, dtype=np.float32))
            if term:
                break
        self.assertTrue(term)
        self.assertEqual(info["collision_type"], "dynamic_obstacle")
        self.assertEqual(info["reward_terms"]["collision"], -env.config.rewards.collision_penalty)
        env.close()

    def test_static_obstacle_collision_penalty(self) -> None:
        obstacle = np.array([[0.6, 0.0, 0.25, 2.5]], dtype=np.float64)
        env = DroneObstacleAvoidanceEnv(
            fixed_obstacles=obstacle,
            fixed_dynamic_obstacles=np.zeros((0, 6)),
        )
        env.reset(seed=0, options={"start": [0.0, 0.0, 1.4], "target": [4.0, 0.0, 1.4]})
        term = False
        info = {}
        for _ in range(30):
            _, _, term, _, info = env.step(np.array([1.0, 0.0, 0.0], dtype=np.float32))
            if term:
                break
        self.assertTrue(term)
        self.assertEqual(info["collision_type"], "static_obstacle")
        self.assertEqual(info["reward_terms"]["collision"], -env.config.rewards.collision_penalty)
        env.close()

    def test_floor_ceiling_and_wall_collisions(self) -> None:
        env = DroneObstacleAvoidanceEnv(
            fixed_obstacles=np.zeros((0, 4)),
            fixed_dynamic_obstacles=np.zeros((0, 6)),
        )
        cases = [
            ("floor", [0.0, 0.0, 0.25], [3.0, 0.0, 1.4], [0.0, 0.0, -1.0]),
            ("ceiling", [0.0, 0.0, 2.75], [3.0, 0.0, 1.4], [0.0, 0.0, 1.0]),
            ("wall", [4.75, 0.0, 1.4], [-3.0, 0.0, 1.4], [1.0, 0.0, 0.0]),
        ]
        for expected_type, start, target, action in cases:
            env.reset(seed=0, options={"start": start, "target": target})
            act = np.array(action, dtype=np.float32)
            term = False
            info = {}
            for _ in range(20):
                _, _, term, _, info = env.step(act)
                if term:
                    break
            self.assertTrue(term, f"Expected termination for {expected_type}")
            self.assertEqual(info["collision_type"], expected_type)
            self.assertEqual(
                info["reward_terms"]["collision"], -env.config.rewards.collision_penalty
            )
        env.close()

    def test_reward_terms_altitude_speed_progress_and_goal(self) -> None:
        env = DroneObstacleAvoidanceEnv(
            fixed_obstacles=np.zeros((0, 4)),
            fixed_dynamic_obstacles=np.zeros((0, 6)),
        )
        env.reset(seed=0, options={"start": [0.0, 0.0, 1.4], "target": [3.0, 0.0, 1.4]})
        _, _, _, _, info_at = env.step(np.zeros(3, dtype=np.float32))
        env.reset(seed=0, options={"start": [0.0, 0.0, 2.2], "target": [3.0, 0.0, 1.4]})
        _, _, _, _, info_high = env.step(np.zeros(3, dtype=np.float32))
        self.assertGreater(info_at["reward_terms"]["altitude"], info_high["reward_terms"]["altitude"])

        env.reset(seed=0, options={"start": [0.0, 0.0, 1.4], "target": [3.0, 0.0, 1.4]})
        env.vel = np.array([0.5, 0.0, 0.0], dtype=np.float64)
        _, _, _, _, info_good = env.step(np.zeros(3, dtype=np.float32))
        env.reset(seed=0, options={"start": [0.0, 0.0, 1.4], "target": [3.0, 0.0, 1.4]})
        env.vel = np.array([0.05, 0.0, 0.0], dtype=np.float64)
        _, _, _, _, info_slow = env.step(np.zeros(3, dtype=np.float32))
        self.assertGreater(info_good["reward_terms"]["xy_speed"], info_slow["reward_terms"]["xy_speed"])

        env.reset(seed=0, options={"start": [0.0, 0.0, 1.4], "target": [3.0, 0.0, 1.4]})
        _, _, _, _, info_close = env.step(np.array([1.0, 0.0, 0.0], dtype=np.float32))
        env.reset(seed=0, options={"start": [0.0, 0.0, 1.4], "target": [3.0, 0.0, 1.4]})
        _, _, _, _, info_far = env.step(np.array([-1.0, 0.0, 0.0], dtype=np.float32))
        self.assertGreater(info_close["reward_terms"]["progress"], 0.0)
        self.assertLess(info_far["reward_terms"]["progress"], 0.0)

        env.reset(seed=0, options={"start": [0.0, 0.0, 1.4], "target": [0.55, 0.0, 1.4]})
        term = False
        info = {}
        for _ in range(20):
            _, _, term, _, info = env.step(np.array([1.0, 0.0, 0.0], dtype=np.float32))
            if term:
                break
        self.assertTrue(term)
        self.assertTrue(info["is_success"])
        self.assertEqual(info["reward_terms"]["goal"], env.config.rewards.goal_bonus)
        env.close()

    def test_truncation_at_max_steps(self) -> None:
        cfg = EnvConfig(max_steps=5, num_obstacles=0, num_dynamic_obstacles=0)
        env = DroneObstacleAvoidanceEnv(config=cfg)
        env.reset(seed=0, options={"start": [-3.0, 0.0, 1.4], "target": [3.0, 0.0, 1.4]})
        truncated = False
        for i in range(5):
            _, _, terminated, truncated, _ = env.step(np.zeros(3, dtype=np.float32))
            if i < 4:
                self.assertFalse(terminated)
                self.assertFalse(truncated)
        self.assertTrue(truncated)
        env.close()


if __name__ == "__main__":
    unittest.main()
