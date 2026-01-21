"""Tests for VecAzulEnv."""

import numpy as np
import pytest

from azul.env.opponents import RandomOpponent
from azul.env.vec_env import VecAzulEnv


class TestVecAzulEnv:
    """Tests for vectorized Azul environment."""

    def test_init(self):
        """Test VecAzulEnv initialization."""
        vec_env = VecAzulEnv(
            num_envs=4,
            num_players=2,
            make_opponent_policy=lambda: RandomOpponent(seed=42),
            base_seed=123,
        )

        assert vec_env.num_envs == 4
        assert vec_env.num_players == 2
        assert len(vec_env.envs) == 4
        # Hero players distributed: 0, 1, 0, 1
        assert vec_env.hero_players == [0, 1, 0, 1]

    def test_reset_returns_correct_shapes(self):
        """Test that reset returns correctly shaped observations."""
        num_envs = 4
        vec_env = VecAzulEnv(
            num_envs=num_envs,
            num_players=2,
            make_opponent_policy=lambda: RandomOpponent(seed=42),
        )

        obs, infos = vec_env.reset()

        # Check observation shapes have batch dimension
        assert obs["factories"].shape == (num_envs, 9, 5)
        assert obs["center"].shape == (num_envs, 5)
        assert obs["hero_score"].shape == (num_envs, 1)

        # Check infos is a list
        assert len(infos) == num_envs
        for info in infos:
            assert "legal_actions" in info

    def test_step_returns_correct_shapes(self):
        """Test that step returns correctly shaped outputs."""
        num_envs = 4
        vec_env = VecAzulEnv(
            num_envs=num_envs,
            num_players=2,
            make_opponent_policy=lambda: RandomOpponent(seed=42),
        )

        obs, infos = vec_env.reset()

        # Get legal actions and pick first legal one for each env
        legal_masks = vec_env.get_legal_masks()
        actions = np.array([np.argmax(mask) for mask in legal_masks])

        next_obs, rewards, terminateds, truncateds, next_infos = vec_env.step(actions)

        # Check shapes
        assert next_obs["factories"].shape == (num_envs, 9, 5)
        assert rewards.shape == (num_envs,)
        assert terminateds.shape == (num_envs,)
        assert truncateds.shape == (num_envs,)
        assert len(next_infos) == num_envs

    def test_get_legal_masks_shape(self):
        """Test that get_legal_masks returns correct shape."""
        num_envs = 4
        vec_env = VecAzulEnv(
            num_envs=num_envs,
            num_players=2,
            make_opponent_policy=lambda: RandomOpponent(seed=42),
        )
        vec_env.reset()

        masks = vec_env.get_legal_masks()

        # 2 players: (5+1) factories * 5 colors * 6 targets = 180 actions
        assert masks.shape == (num_envs, 180)
        assert masks.dtype == np.bool_

    def test_auto_reset_on_termination(self):
        """Test that envs auto-reset when terminated."""
        vec_env = VecAzulEnv(
            num_envs=2,
            num_players=2,
            make_opponent_policy=lambda: RandomOpponent(seed=42),
            base_seed=123,
        )
        vec_env.reset()

        # Play until at least one env terminates
        max_steps = 200
        for _ in range(max_steps):
            legal_masks = vec_env.get_legal_masks()
            actions = np.array([np.argmax(mask) for mask in legal_masks])
            obs, rewards, terminateds, truncateds, infos = vec_env.step(actions)

            if np.any(terminateds):
                # Check that terminated envs have terminal_info
                for i, terminated in enumerate(terminateds):
                    if terminated:
                        assert "terminal_info" in infos[i]
                        # Observation should be from reset (new game)
                        # just verify we got a valid obs
                        assert obs["hero_score"][i].shape == (1,)
                break
        else:
            pytest.skip("No termination within max_steps")

    def test_hero_player_rotation(self):
        """Test that hero player rotates after termination."""
        vec_env = VecAzulEnv(
            num_envs=2,
            num_players=2,
            make_opponent_policy=lambda: RandomOpponent(seed=42),
            base_seed=456,
        )
        vec_env.reset()

        initial_heroes = vec_env.hero_players.copy()

        # Play until termination
        max_steps = 200
        for _ in range(max_steps):
            legal_masks = vec_env.get_legal_masks()
            actions = np.array([np.argmax(mask) for mask in legal_masks])
            obs, rewards, terminateds, truncateds, infos = vec_env.step(actions)

            if np.any(terminateds):
                # Check hero rotation for terminated envs
                for i, terminated in enumerate(terminateds):
                    if terminated:
                        expected_hero = (initial_heroes[i] + 1) % 2
                        assert vec_env.hero_players[i] == expected_hero
                break

    def test_three_player_game(self):
        """Test VecAzulEnv with 3 players."""
        vec_env = VecAzulEnv(
            num_envs=3,
            num_players=3,
            make_opponent_policy=lambda: RandomOpponent(seed=42),
        )

        obs, infos = vec_env.reset()

        # 3 players: (7+1) factories * 5 colors * 6 targets = 240 actions
        masks = vec_env.get_legal_masks()
        assert masks.shape == (3, 240)

        # Hero players: 0, 1, 2
        assert vec_env.hero_players == [0, 1, 2]

    def test_four_player_game(self):
        """Test VecAzulEnv with 4 players."""
        vec_env = VecAzulEnv(
            num_envs=4,
            num_players=4,
            make_opponent_policy=lambda: RandomOpponent(seed=42),
        )

        obs, infos = vec_env.reset()

        # 4 players: (9+1) factories * 5 colors * 6 targets = 300 actions
        masks = vec_env.get_legal_masks()
        assert masks.shape == (4, 300)

        # Hero players: 0, 1, 2, 3
        assert vec_env.hero_players == [0, 1, 2, 3]
