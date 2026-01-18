"""Tests for reward calculation."""

import pytest

from azul.game.state import GameState
from azul.game.constants import GamePhase
from azul.env.reward import RewardCalculator, RewardConfig


class TestRewardCalculator:
    """Tests for RewardCalculator class."""

    def test_default_config(self):
        """Test default configuration values."""
        calc = RewardCalculator()

        assert calc.config.win_reward == 1.0
        assert calc.config.lose_reward == -1.0
        assert calc.config.tie_reward == 0.0
        assert calc.config.score_differential_weight == 0.01

    def test_custom_config(self):
        """Test custom configuration."""
        config = RewardConfig(
            win_reward=10.0,
            lose_reward=-10.0,
            score_differential_weight=0.1,
        )
        calc = RewardCalculator(config)

        assert calc.config.win_reward == 10.0
        assert calc.config.lose_reward == -10.0
        assert calc.config.score_differential_weight == 0.1


class TestRewardComputeNonTerminal:
    """Tests for non-terminal reward computation."""

    def test_no_score_change_zero_reward(self):
        """Test that no score change gives zero reward."""
        state = GameState(num_players=2, seed=42)
        calc = RewardCalculator()

        # No score change (both start at 0)
        prev_hero_score = 0
        new_state = state.clone()

        reward = calc.compute(prev_hero_score, new_state, hero_player=0)
        # Should be zero (no score change)
        assert reward == 0.0

    def test_score_differential_positive(self):
        """Test positive score differential reward."""
        state = GameState(num_players=2, seed=42)
        calc = RewardCalculator()

        prev_hero_score = 0
        new_state = state.clone()

        # Manually increase hero's score
        new_state.player_boards[0].score = 10

        reward = calc.compute(prev_hero_score, new_state, hero_player=0)
        # Score went up by 10, so reward should be positive
        # 10 / 100 * 0.01 = 0.001
        assert reward > 0
        assert reward == pytest.approx(0.001)

    def test_score_differential_negative(self):
        """Test negative score differential (floor penalties)."""
        state = GameState(num_players=2, seed=42)
        calc = RewardCalculator()

        prev_hero_score = 0
        new_state = state.clone()

        # Manually decrease hero's score
        new_state.player_boards[0].score = -5

        reward = calc.compute(prev_hero_score, new_state, hero_player=0)
        # Score went down by 5, so reward should be negative
        assert reward < 0

    def test_zero_weight_disables_score_differential(self):
        """Test that zero weight disables score differential reward."""
        config = RewardConfig(score_differential_weight=0.0)
        calc = RewardCalculator(config)

        state = GameState(num_players=2, seed=42)
        new_state = state.clone()

        # Change score
        new_state.player_boards[0].score = 100

        reward = calc.compute(0, new_state, hero_player=0)
        # Should be zero with zero weight
        assert reward == 0.0


class TestRewardComputeTerminal:
    """Tests for terminal reward computation."""

    def test_terminal_win_reward(self):
        """Test terminal reward for winning."""
        calc = RewardCalculator()

        # Create terminal state where player 0 wins
        state = GameState(num_players=2, seed=42)

        # Force terminal state by completing a horizontal line
        board = state.player_boards[0]
        for col in range(5):
            board.wall[0, col] = True
        board.score = 100

        # Make sure player 1 has lower score
        state.player_boards[1].score = 50
        state.phase = GamePhase.GAME_OVER

        reward = calc.compute_terminal(state, hero_player=0)
        assert reward == 1.0

    def test_terminal_lose_reward(self):
        """Test terminal reward for losing."""
        calc = RewardCalculator()

        # Create terminal state where player 0 loses
        state = GameState(num_players=2, seed=42)

        # Force terminal state by completing a horizontal line for player 1
        board = state.player_boards[1]
        for col in range(5):
            board.wall[0, col] = True
        board.score = 100

        # Player 0 has lower score
        state.player_boards[0].score = 50
        state.phase = GamePhase.GAME_OVER

        reward = calc.compute_terminal(state, hero_player=0)
        assert reward == -1.0

    def test_terminal_tie_reward(self):
        """Test terminal reward for tie."""
        calc = RewardCalculator()

        # Create terminal state with tie
        state = GameState(num_players=2, seed=42)

        # Both players complete a horizontal line with same score
        for player_idx in range(2):
            board = state.player_boards[player_idx]
            for col in range(5):
                board.wall[0, col] = True
            board.score = 100

        state.phase = GamePhase.GAME_OVER

        reward = calc.compute_terminal(state, hero_player=0)
        assert reward == 0.0  # Tie

    def test_custom_terminal_rewards(self):
        """Test custom terminal reward values."""
        config = RewardConfig(
            win_reward=100.0,
            lose_reward=-50.0,
            tie_reward=10.0,
        )
        calc = RewardCalculator(config)

        # Create winning terminal state
        state = GameState(num_players=2, seed=42)
        board = state.player_boards[0]
        for col in range(5):
            board.wall[0, col] = True
        board.score = 100
        state.player_boards[1].score = 50
        state.phase = GamePhase.GAME_OVER

        reward = calc.compute_terminal(state, hero_player=0)
        assert reward == 100.0

    def test_terminal_win_with_score_diff(self):
        """Test terminal win reward with score differential."""
        config = RewardConfig(
            win_reward=1.0,
            terminal_score_diff_weight=1.0,
            max_score_for_normalization=100.0,
        )
        calc = RewardCalculator(config)

        state = GameState(num_players=2, seed=42)
        board = state.player_boards[0]
        for col in range(5):
            board.wall[0, col] = True
        board.score = 80  # Winner
        state.player_boards[1].score = 50  # Loser
        state.phase = GamePhase.GAME_OVER

        reward = calc.compute_terminal(state, hero_player=0)
        # 1.0 + 1.0 * (80 - 50) / 100 = 1.0 + 0.3 = 1.3
        assert reward == pytest.approx(1.3)

    def test_terminal_lose_with_score_diff(self):
        """Test terminal lose reward with score differential."""
        config = RewardConfig(
            lose_reward=-1.0,
            terminal_score_diff_weight=1.0,
            max_score_for_normalization=100.0,
        )
        calc = RewardCalculator(config)

        state = GameState(num_players=2, seed=42)
        board = state.player_boards[1]
        for col in range(5):
            board.wall[0, col] = True
        board.score = 80  # Winner
        state.player_boards[0].score = 50  # Loser (hero)
        state.phase = GamePhase.GAME_OVER

        reward = calc.compute_terminal(state, hero_player=0)
        # -1.0 + 1.0 * (50 - 80) / 100 = -1.0 + (-0.3) = -1.3
        assert reward == pytest.approx(-1.3)

    def test_terminal_score_diff_zero_weight_backward_compatible(self):
        """Test that zero terminal_score_diff_weight gives original behavior."""
        config = RewardConfig(
            win_reward=1.0,
            lose_reward=-1.0,
            terminal_score_diff_weight=0.0,
        )
        calc = RewardCalculator(config)

        state = GameState(num_players=2, seed=42)
        board = state.player_boards[0]
        for col in range(5):
            board.wall[0, col] = True
        board.score = 80
        state.player_boards[1].score = 50
        state.phase = GamePhase.GAME_OVER

        reward = calc.compute_terminal(state, hero_player=0)
        assert reward == 1.0  # No score differential added


class TestRewardIntegration:
    """Integration tests for reward computation."""

    def test_compute_returns_terminal_for_game_over(self):
        """Test that compute returns terminal reward when game is over."""
        calc = RewardCalculator()

        # Create terminal state
        state = GameState(num_players=2, seed=42)
        prev_hero_score = state.player_boards[0].score

        # Force terminal state
        board = state.player_boards[0]
        for col in range(5):
            board.wall[0, col] = True
        board.score = 100
        state.player_boards[1].score = 50
        state.phase = GamePhase.GAME_OVER

        reward = calc.compute(prev_hero_score, state, hero_player=0)
        # Should return terminal win reward
        assert reward == 1.0
