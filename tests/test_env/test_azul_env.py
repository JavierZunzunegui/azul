"""Tests for AzulEnv gymnasium environment."""

import numpy as np
import pytest
import gymnasium

from azul.env import AzulEnv


class TestAzulEnvCreation:
    """Tests for environment creation."""

    def test_create_default_env(self):
        """Test creating environment with default parameters."""
        env = AzulEnv()

        assert env.num_players == 2
        assert env.hero_player == 0
        assert env.num_factories == 5

    def test_create_env_custom_players(self):
        """Test creating environment with custom player count."""
        for num_players in [2, 3, 4]:
            env = AzulEnv(num_players=num_players)
            assert env.num_players == num_players

    def test_create_env_invalid_players_raises(self):
        """Test that invalid player count raises ValueError."""
        with pytest.raises(ValueError, match="must be 2, 3, or 4"):
            AzulEnv(num_players=1)

        with pytest.raises(ValueError, match="must be 2, 3, or 4"):
            AzulEnv(num_players=5)

    def test_create_env_invalid_hero_raises(self):
        """Test that invalid hero player raises ValueError."""
        with pytest.raises(ValueError):
            AzulEnv(num_players=2, hero_player=2)

        with pytest.raises(ValueError):
            AzulEnv(num_players=2, hero_player=-1)

    def test_action_space_is_discrete(self):
        """Test that action space is discrete."""
        env = AzulEnv()
        assert isinstance(env.action_space, gymnasium.spaces.Discrete)

    def test_action_space_size_2_players(self):
        """Test action space size for 2 players."""
        env = AzulEnv(num_players=2)
        # (5 factories + 1 center) * 5 colors * 6 targets = 180
        assert isinstance(env.action_space, gymnasium.spaces.Discrete)
        assert env.action_space.n == 180

    def test_action_space_size_4_players(self):
        """Test action space size for 4 players."""
        env = AzulEnv(num_players=4)
        # (9 factories + 1 center) * 5 colors * 6 targets = 300
        assert isinstance(env.action_space, gymnasium.spaces.Discrete)
        assert env.action_space.n == 300

    def test_observation_space_is_dict(self):
        """Test that observation space is Dict."""
        env = AzulEnv()
        assert isinstance(env.observation_space, gymnasium.spaces.Dict)


class TestAzulEnvReset:
    """Tests for environment reset."""

    def test_reset_returns_tuple(self):
        """Test that reset returns (obs, info) tuple."""
        env = AzulEnv()
        result = env.reset()

        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_reset_returns_valid_observation(self):
        """Test that reset returns valid observation."""
        env = AzulEnv()
        obs, info = env.reset()

        assert isinstance(obs, dict)
        assert env.observation_space.contains(obs)

    def test_reset_returns_info_dict(self):
        """Test that reset returns info dictionary."""
        env = AzulEnv()
        obs, info = env.reset()

        assert isinstance(info, dict)
        assert "round_number" in info
        assert "current_player" in info
        assert "hero_score" in info
        assert "legal_actions" in info

    def test_reset_with_seed_reproducible(self):
        """Test that reset with same seed produces same state."""
        env1 = AzulEnv()
        env2 = AzulEnv()

        obs1, _ = env1.reset(seed=42)
        obs2, _ = env2.reset(seed=42)

        for key in obs1:
            np.testing.assert_array_equal(obs1[key], obs2[key])

    def test_reset_initializes_state(self):
        """Test that reset initializes game state."""
        env = AzulEnv()
        env.reset()

        assert env.state is not None
        assert env.state.round_number == 1

    def test_reset_hero_is_current_player(self):
        """Test that hero is current player after reset."""
        env = AzulEnv(hero_player=0)
        obs, info = env.reset()

        # After opponent turns, it should be hero's turn
        assert info["current_player"] == 0


class TestAzulEnvStep:
    """Tests for environment step."""

    def test_step_returns_tuple(self):
        """Test that step returns 5-tuple."""
        env = AzulEnv()
        env.reset(seed=42)

        mask = env.get_legal_action_mask()
        action = int(np.argmax(mask))  # First legal action

        result = env.step(action)

        assert isinstance(result, tuple)
        assert len(result) == 5

    def test_step_returns_valid_observation(self):
        """Test that step returns valid observation."""
        env = AzulEnv()
        env.reset(seed=42)

        mask = env.get_legal_action_mask()
        action = int(np.argmax(mask))

        obs, reward, terminated, truncated, info = env.step(action)

        assert isinstance(obs, dict)
        assert env.observation_space.contains(obs)

    def test_step_returns_float_reward(self):
        """Test that step returns float reward."""
        env = AzulEnv()
        env.reset(seed=42)

        mask = env.get_legal_action_mask()
        action = int(np.argmax(mask))

        obs, reward, terminated, truncated, info = env.step(action)

        assert isinstance(reward, (int, float))

    def test_step_returns_bool_terminated(self):
        """Test that step returns bool terminated."""
        env = AzulEnv()
        env.reset(seed=42)

        mask = env.get_legal_action_mask()
        action = int(np.argmax(mask))

        obs, reward, terminated, truncated, info = env.step(action)

        assert isinstance(terminated, bool)

    def test_step_returns_bool_truncated(self):
        """Test that step returns bool truncated."""
        env = AzulEnv()
        env.reset(seed=42)

        mask = env.get_legal_action_mask()
        action = int(np.argmax(mask))

        obs, reward, terminated, truncated, info = env.step(action)

        assert isinstance(truncated, bool)

    def test_step_returns_info_dict(self):
        """Test that step returns info dictionary."""
        env = AzulEnv()
        env.reset(seed=42)

        mask = env.get_legal_action_mask()
        action = int(np.argmax(mask))

        obs, reward, terminated, truncated, info = env.step(action)

        assert isinstance(info, dict)
        assert "round_number" in info
        assert "hero_score" in info
        assert "legal_actions" in info

    def test_step_illegal_action_raises(self):
        """Test that illegal action raises ValueError."""
        env = AzulEnv()
        env.reset(seed=42)

        mask = env.get_legal_action_mask()
        # Find an illegal action
        illegal_actions = np.where(~mask)[0]
        if len(illegal_actions) > 0:
            with pytest.raises(ValueError, match="not legal"):
                env.step(illegal_actions[0])

    def test_step_without_reset_raises(self):
        """Test that step without reset raises RuntimeError."""
        env = AzulEnv()

        with pytest.raises(RuntimeError, match="not initialized"):
            env.step(0)


class TestAzulEnvLegalActionMask:
    """Tests for legal action mask."""

    def test_get_legal_action_mask_shape(self):
        """Test legal action mask shape."""
        env = AzulEnv(num_players=2)
        env.reset(seed=42)

        mask = env.get_legal_action_mask()

        assert mask.shape == (180,)  # (5+1) * 5 * 6
        assert mask.dtype == np.bool_

    def test_get_legal_action_mask_has_true_values(self):
        """Test that legal action mask has at least one True."""
        env = AzulEnv()
        env.reset(seed=42)

        mask = env.get_legal_action_mask()

        assert np.any(mask)

    def test_get_legal_action_mask_without_reset_raises(self):
        """Test that get_legal_action_mask without reset raises."""
        env = AzulEnv()

        with pytest.raises(RuntimeError, match="not initialized"):
            env.get_legal_action_mask()

    def test_legal_action_mask_matches_state(self):
        """Test that legal action mask matches state's legal actions."""
        env = AzulEnv(num_players=2)
        env.reset(seed=42)

        mask = env.get_legal_action_mask()
        assert env.state is not None
        legal_actions = env.state.get_legal_actions(env.hero_player)

        # Mask should have same number of True values as legal actions
        assert np.sum(mask) == len(legal_actions)


class TestAzulEnvRender:
    """Tests for environment rendering."""

    def test_render_ansi_returns_string(self):
        """Test that ansi render returns string."""
        env = AzulEnv(render_mode="ansi")
        env.reset(seed=42)

        output = env.render()

        assert isinstance(output, str)
        assert len(output) > 0

    def test_render_human_returns_none(self):
        """Test that human render returns None (prints instead)."""
        env = AzulEnv(render_mode="human")
        env.reset(seed=42)

        output = env.render()

        assert output is None

    def test_render_none_mode_returns_none(self):
        """Test that None render mode returns None."""
        env = AzulEnv(render_mode=None)
        env.reset(seed=42)

        output = env.render()

        assert output is None


class TestAzulEnvEpisode:
    """Tests for full episode execution."""

    def test_episode_terminates(self):
        """Test that episode eventually terminates."""
        env = AzulEnv()
        env.reset(seed=42)

        terminated = False
        steps = 0
        max_steps = 1000

        while not terminated and steps < max_steps:
            mask = env.get_legal_action_mask()
            legal_indices = np.where(mask)[0]
            action = np.random.choice(legal_indices)

            _, _, terminated, _, _ = env.step(action)
            steps += 1

        assert terminated, f"Episode did not terminate within {max_steps} steps"

    def test_episode_winner_in_info(self):
        """Test that winner info is present at termination."""
        env = AzulEnv()
        env.reset(seed=42)

        terminated = False
        info = {}

        while not terminated:
            mask = env.get_legal_action_mask()
            legal_indices = np.where(mask)[0]
            action = np.random.choice(legal_indices)

            _, _, terminated, _, info = env.step(action)

        assert "winners" in info
        assert "final_scores" in info
        assert "hero_won" in info
        assert "hero_draw" in info

    def test_hero_won_and_draw_semantics(self):
        """Test that hero_won is True only for solo wins, hero_draw only for ties."""
        env = AzulEnv()

        # Run many episodes to get various outcomes
        solo_win_count = 0
        draw_count = 0
        loss_count = 0

        for seed in range(50):
            env.reset(seed=seed)
            terminated = False
            info = {}

            while not terminated:
                mask = env.get_legal_action_mask()
                legal_indices = np.where(mask)[0]
                action = np.random.choice(legal_indices)
                _, _, terminated, _, info = env.step(action)

            winners = info["winners"]
            hero_won = info["hero_won"]
            hero_draw = info["hero_draw"]

            # Verify semantics
            if env.hero_player in winners:
                if len(winners) == 1:
                    # Solo win
                    assert hero_won is True, "hero_won should be True for solo win"
                    assert hero_draw is False, "hero_draw should be False for solo win"
                    solo_win_count += 1
                else:
                    # Tie
                    assert hero_won is False, "hero_won should be False for tie"
                    assert hero_draw is True, "hero_draw should be True for tie"
                    draw_count += 1
            else:
                # Loss
                assert hero_won is False, "hero_won should be False for loss"
                assert hero_draw is False, "hero_draw should be False for loss"
                loss_count += 1

            # hero_won and hero_draw should never both be True
            assert not (hero_won and hero_draw), "hero_won and hero_draw cannot both be True"

    def test_multiple_episodes(self):
        """Test running multiple episodes."""
        env = AzulEnv()

        for episode in range(3):
            env.reset(seed=episode)

            terminated = False
            while not terminated:
                mask = env.get_legal_action_mask()
                legal_indices = np.where(mask)[0]
                action = np.random.choice(legal_indices)

                _, _, terminated, _, _ = env.step(action)


class TestAzulEnvMultiPlayer:
    """Tests for multi-player handling."""

    def test_opponent_turns_executed(self):
        """Test that opponent turns are executed between hero turns."""
        env = AzulEnv(num_players=2, hero_player=0)
        env.reset(seed=42)

        # After reset, it should be hero's turn
        assert env.state is not None
        assert env.state.current_player == 0

        # Take a step
        mask = env.get_legal_action_mask()
        action = int(np.argmax(mask))
        env.step(action)

        # After step, opponent should have moved, and it should be hero's turn again
        # (unless game ended)
        assert env.state is not None
        if not env.state.is_terminal():
            assert env.state.current_player == 0

    def test_hero_player_1(self):
        """Test environment with hero_player=1."""
        env = AzulEnv(num_players=2, hero_player=1)
        obs, info = env.reset(seed=42)

        # After opponent (player 0) moves, it should be hero's (player 1) turn
        assert env.state is not None
        assert env.state.current_player == 1

        # Should be able to take actions
        mask = env.get_legal_action_mask()
        assert np.any(mask)

    def test_opponent_receives_correct_player_idx(self):
        """Test that opponent policy receives correct player_idx during gameplay."""
        from azul.env.opponents import SelfPlayOpponent

        received_player_indices = []

        def tracking_policy(state, legal_mask, player_idx):
            received_player_indices.append(player_idx)
            # Return first legal action
            return int(np.argmax(legal_mask))

        opponent = SelfPlayOpponent(tracking_policy, num_factories=5)
        env = AzulEnv(num_players=2, hero_player=0, opponent_policy=opponent)

        # Reset - opponent (player 1) should NOT move yet since hero is player 0
        env.reset(seed=42)

        # Hero takes a turn
        mask = env.get_legal_action_mask()
        action = int(np.argmax(mask))
        env.step(action)

        # Opponent (player 1) should have been called with player_idx=1
        assert 1 in received_player_indices, f"Expected player 1, got {received_player_indices}"

        # Verify opponent was called with correct index
        for idx in received_player_indices:
            assert idx == 1, f"Opponent should only be called as player 1, got {idx}"

    def test_opponent_receives_correct_player_idx_hero_player_1(self):
        """Test opponent gets correct player_idx when hero is player 1."""
        from azul.env.opponents import SelfPlayOpponent

        received_player_indices = []

        def tracking_policy(state, legal_mask, player_idx):
            received_player_indices.append(player_idx)
            return int(np.argmax(legal_mask))

        opponent = SelfPlayOpponent(tracking_policy, num_factories=5)
        env = AzulEnv(num_players=2, hero_player=1, opponent_policy=opponent)

        # Reset - opponent (player 0) should move first
        env.reset(seed=42)

        # During reset, opponent (player 0) should have moved
        assert 0 in received_player_indices, f"Expected player 0 in reset, got {received_player_indices}"

        # All opponent calls should be for player 0
        for idx in received_player_indices:
            assert idx == 0, f"Opponent should only be called as player 0, got {idx}"


class TestAzulEnvGymnasiumCompliance:
    """Tests for Gymnasium API compliance."""

    def test_env_checker(self):
        """Test environment passes Gymnasium env_checker (with action masking caveats)."""
        from gymnasium.utils.env_checker import (
            check_reset_return_type,
            check_reset_options,
            check_reset_seed_determinism,
        )
        from gymnasium.utils.passive_env_checker import (
            check_observation_space,
            check_action_space,
        )

        env = AzulEnv()
        env.reset(seed=42)

        # Run individual checks that work with action masking
        # Note: check_step_determinism doesn't work with action masking
        # because it samples random actions which may be illegal
        check_reset_return_type(env)
        check_reset_options(env)
        check_reset_seed_determinism(env)
        check_observation_space(env.observation_space)
        check_action_space(env.action_space)

        # Manually verify step works with legal action
        mask = env.get_legal_action_mask()
        action = int(np.argmax(mask))
        obs, reward, terminated, truncated, info = env.step(action)

        # Verify return types
        assert isinstance(obs, dict)
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

    def test_metadata_has_render_modes(self):
        """Test that metadata has render_modes."""
        env = AzulEnv()
        assert "render_modes" in env.metadata

    def test_close_doesnt_raise(self):
        """Test that close() doesn't raise."""
        env = AzulEnv()
        env.reset()
        env.close()  # Should not raise
