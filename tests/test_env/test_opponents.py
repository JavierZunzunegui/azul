"""Tests for opponent policies."""

import numpy as np
import pytest

from azul.game.state import GameState
from azul.game.action import Action
from azul.agents.random_agent import RandomAgent
from azul.env.opponents import (
    RandomOpponent,
    AgentOpponent,
    SelfPlayOpponent,
)


class TestRandomOpponent:
    """Tests for RandomOpponent class."""

    def test_select_action_returns_action(self):
        """Test that select_action returns an Action."""
        state = GameState(num_players=2, seed=42)
        opponent = RandomOpponent(seed=123)

        legal_actions = state.get_legal_actions()
        action = opponent.select_action(state, legal_actions, player_idx=0)

        assert isinstance(action, Action)

    def test_select_action_returns_legal_action(self):
        """Test that select_action returns a legal action."""
        state = GameState(num_players=2, seed=42)
        opponent = RandomOpponent(seed=123)

        legal_actions = state.get_legal_actions()
        action = opponent.select_action(state, legal_actions, player_idx=0)

        assert action in legal_actions

    def test_select_action_raises_on_empty_actions(self):
        """Test that select_action raises ValueError on empty actions."""
        state = GameState(num_players=2, seed=42)
        opponent = RandomOpponent(seed=123)

        with pytest.raises(ValueError, match="No legal actions"):
            opponent.select_action(state, [], player_idx=0)

    def test_select_action_reproducible_with_seed(self):
        """Test that same seed produces same action sequence."""
        state = GameState(num_players=2, seed=42)
        legal_actions = state.get_legal_actions()

        opponent1 = RandomOpponent(seed=123)
        opponent2 = RandomOpponent(seed=123)

        actions1 = [opponent1.select_action(state, legal_actions, player_idx=0) for _ in range(10)]
        actions2 = [opponent2.select_action(state, legal_actions, player_idx=0) for _ in range(10)]

        assert actions1 == actions2

    def test_reset_is_noop(self):
        """Test that reset doesn't raise."""
        opponent = RandomOpponent(seed=123)
        opponent.reset()  # Should not raise


class TestAgentOpponent:
    """Tests for AgentOpponent class."""

    def test_select_action_delegates_to_agent(self):
        """Test that select_action delegates to wrapped agent."""
        state = GameState(num_players=2, seed=42)
        agent = RandomAgent(player_id=1, seed=456)
        opponent = AgentOpponent(agent)

        legal_actions = state.get_legal_actions()
        action = opponent.select_action(state, legal_actions, player_idx=1)

        assert isinstance(action, Action)
        assert action in legal_actions

    def test_reset_is_noop(self):
        """Test that reset doesn't raise."""
        agent = RandomAgent(player_id=1, seed=456)
        opponent = AgentOpponent(agent)
        opponent.reset()  # Should not raise


class TestSelfPlayOpponent:
    """Tests for SelfPlayOpponent class."""

    def test_select_action_calls_policy_fn(self):
        """Test that select_action calls the policy function."""
        state = GameState(num_players=2, seed=42)
        num_factories = 5

        # Create a simple policy that always selects first legal action
        def simple_policy(state, legal_mask, player_idx) -> int:
            return int(np.argmax(legal_mask))

        opponent = SelfPlayOpponent(simple_policy, num_factories=num_factories)

        legal_actions = state.get_legal_actions()
        action = opponent.select_action(state, legal_actions, player_idx=0)

        assert isinstance(action, Action)
        assert action in legal_actions

    def test_select_action_with_random_policy(self):
        """Test select_action with a random policy function."""
        state = GameState(num_players=2, seed=42)
        num_factories = 5

        rng = np.random.default_rng(seed=789)

        def random_policy(state, legal_mask, player_idx):
            legal_indices = np.where(legal_mask)[0]
            return rng.choice(legal_indices)

        opponent = SelfPlayOpponent(random_policy, num_factories=num_factories)

        legal_actions = state.get_legal_actions()
        action = opponent.select_action(state, legal_actions, player_idx=0)

        assert isinstance(action, Action)
        assert action in legal_actions

    def test_legal_mask_is_correct(self):
        """Test that legal mask is correctly built."""
        state = GameState(num_players=2, seed=42)
        num_factories = 5

        received_masks = []

        def capture_policy(state, legal_mask, player_idx) -> int:
            received_masks.append(legal_mask.copy())
            return int(np.argmax(legal_mask))

        opponent = SelfPlayOpponent(capture_policy, num_factories=num_factories)

        legal_actions = state.get_legal_actions()
        opponent.select_action(state, legal_actions, player_idx=0)

        # Verify mask shape
        assert len(received_masks) == 1
        mask = received_masks[0]
        action_space_size = (num_factories + 1) * 5 * 6
        assert mask.shape == (action_space_size,)

        # Verify mask has correct number of True values
        assert np.sum(mask) == len(legal_actions)

        # Verify each legal action has True in mask
        for action in legal_actions:
            idx = action.to_index(num_factories)
            assert mask[idx]

    def test_reset_is_noop(self):
        """Test that reset doesn't raise."""
        def dummy_policy(state, legal_mask, player_idx):
            return 0

        opponent = SelfPlayOpponent(dummy_policy, num_factories=5)
        opponent.reset()  # Should not raise

    def test_player_idx_passed_to_policy(self):
        """Test that correct player_idx is passed to policy function."""
        state = GameState(num_players=2, seed=42)
        num_factories = 5

        received_player_indices = []

        def tracking_policy(state, legal_mask, player_idx) -> int:
            received_player_indices.append(player_idx)
            return int(np.argmax(legal_mask))

        opponent = SelfPlayOpponent(tracking_policy, num_factories=num_factories)

        legal_actions = state.get_legal_actions()

        # Test with player 0
        opponent.select_action(state, legal_actions, player_idx=0)
        assert received_player_indices[-1] == 0

        # Test with player 1
        opponent.select_action(state, legal_actions, player_idx=1)
        assert received_player_indices[-1] == 1

        # Test with player 2 (3-player game)
        opponent.select_action(state, legal_actions, player_idx=2)
        assert received_player_indices[-1] == 2
