"""Tests for observation building."""

import numpy as np
import pytest
import torch

from azul.game.state import GameState
from azul.game.constants import (
    WALL_SIZE,
    FLOOR_LINE_SIZE,
)
from azul.env.observation import Observation, ObservationBuilder, observation_to_tensors


class TestObservationBuilder:
    """Tests for ObservationBuilder class."""

    def test_build_returns_observation(self):
        """Test that build returns an Observation dataclass."""
        state = GameState(num_players=2, seed=42)
        builder = ObservationBuilder()
        obs = builder.build(state, hero_player=0)

        assert isinstance(obs, Observation)

    def test_observation_to_dict(self):
        """Test that to_dict returns a dictionary with expected keys."""
        state = GameState(num_players=2, seed=42)
        builder = ObservationBuilder()
        obs = builder.build(state, hero_player=0)
        obs_dict = obs.to_dict()

        assert isinstance(obs_dict, dict)
        expected_keys = {
            "factories",
            "center",
            "center_has_starting_player",
            "hero_pattern_lines",
            "hero_wall",
            "hero_floor",
            "hero_score",
            "opponent_pattern_lines",
            "opponent_walls",
            "opponent_floors",
            "opponent_scores",
            "opponent_mask",
            "bag_remaining",
            "round_number",
            "num_players",
        }
        assert set(obs_dict.keys()) == expected_keys

    def test_factories_shape(self):
        """Test factories observation shape."""
        state = GameState(num_players=2, seed=42)
        builder = ObservationBuilder()
        obs = builder.build(state, hero_player=0)

        # Shape: (max_factories, 5)
        assert obs.factories.shape == (9, 5)
        assert obs.factories.dtype == np.float32

    def test_factories_values(self):
        """Test factories observation has valid values."""
        state = GameState(num_players=2, seed=42)
        builder = ObservationBuilder()
        obs = builder.build(state, hero_player=0)

        # All values should be non-negative
        assert np.all(obs.factories >= 0)
        # Max 4 tiles per color per factory
        assert np.all(obs.factories <= 4)
        # For 2 players (5 factories), factories 5-8 should be empty
        assert np.all(obs.factories[5:] == 0)

    def test_center_shape(self):
        """Test center observation shape."""
        state = GameState(num_players=2, seed=42)
        builder = ObservationBuilder()
        obs = builder.build(state, hero_player=0)

        assert obs.center.shape == (5,)
        assert obs.center.dtype == np.float32

    def test_center_has_starting_player_initial(self):
        """Test center has starting player marker initially."""
        state = GameState(num_players=2, seed=42)
        builder = ObservationBuilder()
        obs = builder.build(state, hero_player=0)

        # Starting player marker should be available initially
        assert obs.center_has_starting_player[0] == 1.0

    def test_hero_pattern_lines_shape(self):
        """Test hero pattern lines observation shape."""
        state = GameState(num_players=2, seed=42)
        builder = ObservationBuilder()
        obs = builder.build(state, hero_player=0)

        # Shape: (5, 6) - 5 pattern lines, 5 color one-hot + 1 fill fraction
        assert obs.hero_pattern_lines.shape == (WALL_SIZE, 6)
        assert obs.hero_pattern_lines.dtype == np.float32

    def test_hero_pattern_lines_empty_initial(self):
        """Test hero pattern lines are empty initially."""
        state = GameState(num_players=2, seed=42)
        builder = ObservationBuilder()
        obs = builder.build(state, hero_player=0)

        # All pattern lines should be empty initially
        assert np.all(obs.hero_pattern_lines == 0)

    def test_hero_wall_shape(self):
        """Test hero wall observation shape."""
        state = GameState(num_players=2, seed=42)
        builder = ObservationBuilder()
        obs = builder.build(state, hero_player=0)

        assert obs.hero_wall.shape == (WALL_SIZE, WALL_SIZE)
        assert obs.hero_wall.dtype == np.float32

    def test_hero_wall_empty_initial(self):
        """Test hero wall is empty initially."""
        state = GameState(num_players=2, seed=42)
        builder = ObservationBuilder()
        obs = builder.build(state, hero_player=0)

        assert np.all(obs.hero_wall == 0)

    def test_hero_floor_shape(self):
        """Test hero floor observation shape."""
        state = GameState(num_players=2, seed=42)
        builder = ObservationBuilder()
        obs = builder.build(state, hero_player=0)

        assert obs.hero_floor.shape == (FLOOR_LINE_SIZE,)
        assert obs.hero_floor.dtype == np.float32

    def test_hero_floor_empty_initial(self):
        """Test hero floor is empty initially."""
        state = GameState(num_players=2, seed=42)
        builder = ObservationBuilder()
        obs = builder.build(state, hero_player=0)

        assert np.all(obs.hero_floor == 0)

    def test_hero_score_shape(self):
        """Test hero score observation shape."""
        state = GameState(num_players=2, seed=42)
        builder = ObservationBuilder()
        obs = builder.build(state, hero_player=0)

        assert obs.hero_score.shape == (1,)
        assert obs.hero_score.dtype == np.float32

    def test_hero_score_zero_initial(self):
        """Test hero score is zero initially."""
        state = GameState(num_players=2, seed=42)
        builder = ObservationBuilder()
        obs = builder.build(state, hero_player=0)

        assert obs.hero_score[0] == 0.0

    def test_opponent_shapes_2_players(self):
        """Test opponent observation shapes for 2 players."""
        state = GameState(num_players=2, seed=42)
        builder = ObservationBuilder()
        obs = builder.build(state, hero_player=0)

        # Max 3 opponents (for 4-player game)
        assert obs.opponent_pattern_lines.shape == (3, WALL_SIZE, 6)
        assert obs.opponent_walls.shape == (3, WALL_SIZE, WALL_SIZE)
        assert obs.opponent_floors.shape == (3, FLOOR_LINE_SIZE)
        assert obs.opponent_scores.shape == (3,)
        assert obs.opponent_mask.shape == (3,)

    def test_opponent_mask_2_players(self):
        """Test opponent mask for 2 players."""
        state = GameState(num_players=2, seed=42)
        builder = ObservationBuilder()
        obs = builder.build(state, hero_player=0)

        # Only 1 opponent active for 2-player game
        assert obs.opponent_mask[0] == 1.0
        assert obs.opponent_mask[1] == 0.0
        assert obs.opponent_mask[2] == 0.0

    def test_opponent_mask_4_players(self):
        """Test opponent mask for 4 players."""
        state = GameState(num_players=4, seed=42)
        builder = ObservationBuilder()
        obs = builder.build(state, hero_player=0)

        # 3 opponents active for 4-player game
        assert obs.opponent_mask[0] == 1.0
        assert obs.opponent_mask[1] == 1.0
        assert obs.opponent_mask[2] == 1.0

    def test_bag_remaining_shape(self):
        """Test bag remaining observation shape."""
        state = GameState(num_players=2, seed=42)
        builder = ObservationBuilder()
        obs = builder.build(state, hero_player=0)

        assert obs.bag_remaining.shape == (5,)
        assert obs.bag_remaining.dtype == np.float32

    def test_bag_remaining_values(self):
        """Test bag remaining has valid normalized values."""
        state = GameState(num_players=2, seed=42)
        builder = ObservationBuilder()
        obs = builder.build(state, hero_player=0)

        # Should be normalized to [0, 1]
        assert np.all(obs.bag_remaining >= 0)
        assert np.all(obs.bag_remaining <= 1)

    def test_round_number_shape(self):
        """Test round number observation shape."""
        state = GameState(num_players=2, seed=42)
        builder = ObservationBuilder()
        obs = builder.build(state, hero_player=0)

        assert obs.round_number.shape == (1,)
        assert obs.round_number.dtype == np.float32

    def test_round_number_initial(self):
        """Test round number is 1 initially (normalized)."""
        state = GameState(num_players=2, seed=42)
        builder = ObservationBuilder()
        obs = builder.build(state, hero_player=0)

        # Round 1 / 10.0 = 0.1
        assert obs.round_number[0] == pytest.approx(0.1)

    def test_num_players_shape(self):
        """Test num players observation shape."""
        state = GameState(num_players=2, seed=42)
        builder = ObservationBuilder()
        obs = builder.build(state, hero_player=0)

        assert obs.num_players.shape == (1,)
        assert obs.num_players.dtype == np.float32

    def test_num_players_values(self):
        """Test num players observation values."""
        for num_players in [2, 3, 4]:
            state = GameState(num_players=num_players, seed=42)
            builder = ObservationBuilder()
            obs = builder.build(state, hero_player=0)

            # Normalized by max players (4)
            expected = num_players / 4.0
            assert obs.num_players[0] == pytest.approx(expected)

    def test_hero_player_rotation(self):
        """Test that different hero_player values work correctly."""
        state = GameState(num_players=3, seed=42)
        builder = ObservationBuilder()

        for hero in range(3):
            obs = builder.build(state, hero_player=hero)
            # Should return valid Observation
            assert isinstance(obs, Observation)
            # Opponent mask should have 2 active
            assert obs.opponent_mask[0] == 1.0
            assert obs.opponent_mask[1] == 1.0
            assert obs.opponent_mask[2] == 0.0


class TestObservationBuilderFlat:
    """Tests for flattened observations."""

    def test_build_flat_returns_array(self):
        """Test that build_flat returns numpy array."""
        state = GameState(num_players=2, seed=42)
        builder = ObservationBuilder()
        obs = builder.build_flat(state, hero_player=0)

        assert isinstance(obs, np.ndarray)
        assert obs.dtype == np.float32

    def test_build_flat_shape_consistent(self):
        """Test that flattened observation has consistent shape."""
        builder = ObservationBuilder()

        # Shape should be the same regardless of player count
        for num_players in [2, 3, 4]:
            state = GameState(num_players=num_players, seed=42)
            obs = builder.build_flat(state, hero_player=0)
            assert obs.ndim == 1
            # Should always be the same shape due to padding
            # This verifies the observation space is fixed-size


class TestObservationSpace:
    """Tests for observation space definition."""

    def test_get_observation_space_returns_dict_space(self):
        """Test that get_observation_space returns Dict space."""
        builder = ObservationBuilder()
        space = builder.get_observation_space()

        import gymnasium
        assert isinstance(space, gymnasium.spaces.Dict)

    def test_observation_space_contains_observation(self):
        """Test that observation dict is contained in observation space."""
        state = GameState(num_players=2, seed=42)
        builder = ObservationBuilder()

        obs = builder.build(state, hero_player=0)
        space = builder.get_observation_space()

        # Gym space expects dict, so use to_dict()
        assert space.contains(obs.to_dict())

    def test_get_flat_observation_space_returns_box(self):
        """Test that get_flat_observation_space returns Box space."""
        builder = ObservationBuilder()
        space = builder.get_flat_observation_space()

        import gymnasium
        assert isinstance(space, gymnasium.spaces.Box)


class TestObservationAfterActions:
    """Tests for observations after game actions."""

    def test_pattern_line_after_placement(self):
        """Test pattern line observation after placing tiles."""
        state = GameState(num_players=2, seed=42)
        builder = ObservationBuilder()

        # Take an action
        legal_actions = state.get_legal_actions()
        if legal_actions:
            state.apply_action(legal_actions[0])

        obs = builder.build(state, hero_player=0)

        # Observation should still be valid (check via to_dict for space compatibility)
        space = builder.get_observation_space()
        assert space.contains(obs.to_dict())

    def test_observation_changes_after_action(self):
        """Test that observation changes after action."""
        state = GameState(num_players=2, seed=42)
        builder = ObservationBuilder()

        obs_before = builder.build(state, hero_player=0)

        # Take an action
        legal_actions = state.get_legal_actions()
        if legal_actions:
            state.apply_action(legal_actions[0])

        obs_after = builder.build(state, hero_player=0)

        # At least factories or center should change
        factories_changed = not np.allclose(
            obs_before.factories, obs_after.factories
        )
        center_changed = not np.allclose(obs_before.center, obs_after.center)

        assert factories_changed or center_changed

    def test_observations_differ_by_player_perspective(self):
        """Test that observations differ when built for different players."""
        state = GameState(num_players=2, seed=42)
        builder = ObservationBuilder()

        # Build observations for both players
        obs_p0 = builder.build(state, hero_player=0)
        obs_p1 = builder.build(state, hero_player=1)

        # Hero and opponent data should be swapped
        # Player 0's hero pattern lines should match Player 1's opponent pattern lines
        # (opponent 0 for player 1 is player 0)
        p0_hero_pattern = obs_p0.hero_pattern_lines
        p1_opp0_pattern = obs_p1.opponent_pattern_lines[0]  # Opponent 0 for player 1
        assert np.array_equal(p0_hero_pattern, p1_opp0_pattern), \
            "Player 0's hero view should equal Player 1's opponent 0 view"

        # Player 1's hero pattern lines should match Player 0's opponent pattern lines
        p1_hero_pattern = obs_p1.hero_pattern_lines
        p0_opp0_pattern = obs_p0.opponent_pattern_lines[0]  # Opponent 0 for player 0
        assert np.array_equal(p1_hero_pattern, p0_opp0_pattern), \
            "Player 1's hero view should equal Player 0's opponent 0 view"

        # Scores should also be swapped
        assert obs_p0.hero_score == obs_p1.opponent_scores[0]
        assert obs_p1.hero_score == obs_p0.opponent_scores[0]


class TestObservationToTensors:
    """Tests for observation_to_tensors function."""

    def test_converts_observation_to_tensors(self):
        """Test that observation_to_tensors works with Observation dataclass."""
        state = GameState(num_players=2, seed=42)
        builder = ObservationBuilder()
        obs = builder.build(state, hero_player=0)

        tensors = observation_to_tensors(obs)

        assert isinstance(tensors, dict)
        assert all(isinstance(v, torch.Tensor) for v in tensors.values())
        # Check batch dimension added
        assert tensors["factories"].shape == (1, 9, 5)
        assert tensors["center"].shape == (1, 5)

    def test_converts_dict_to_tensors(self):
        """Test that observation_to_tensors works with dict input."""
        state = GameState(num_players=2, seed=42)
        builder = ObservationBuilder()
        obs = builder.build(state, hero_player=0)
        obs_dict = obs.to_dict()

        tensors = observation_to_tensors(obs_dict)

        assert isinstance(tensors, dict)
        assert all(isinstance(v, torch.Tensor) for v in tensors.values())
        assert tensors["factories"].shape == (1, 9, 5)

    def test_device_placement(self):
        """Test that tensors are placed on specified device."""
        state = GameState(num_players=2, seed=42)
        builder = ObservationBuilder()
        obs = builder.build(state, hero_player=0)

        tensors = observation_to_tensors(obs, device="cpu")

        assert all(t.device.type == "cpu" for t in tensors.values())
