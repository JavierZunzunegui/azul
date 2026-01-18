"""Reward calculation for Azul RL environment."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from azul.game.state import GameState


@dataclass
class RewardConfig:
    """Configuration for reward calculation."""

    # Terminal rewards
    win_reward: float = 1.0
    lose_reward: float = -1.0
    tie_reward: float = 0.0

    # Per-turn rewards (score differential)
    score_differential_weight: float = 0.01

    # Terminal score differential weight
    # Win: adds weight * (hero_score - second_best) / normalization
    # Lose: adds weight * (hero_score - winner_score) / normalization (negative)
    terminal_score_diff_weight: float = 0.0

    # Normalization
    max_score_for_normalization: float = 100.0


class RewardCalculator:
    """Calculates rewards for state transitions."""

    def __init__(self, config: RewardConfig | None = None) -> None:
        """
        Initialize reward calculator.

        Args:
            config: Configuration for reward calculation
        """
        self.config = config or RewardConfig()

    def compute(
        self,
        prev_hero_score: int,
        new_state: "GameState",
        hero_player: int,
    ) -> float:
        """
        Compute reward for a state transition.

        Args:
            prev_hero_score: Hero's score before action
            new_state: State after action
            hero_player: Index of the hero player

        Returns:
            Scalar reward
        """
        reward = 0.0

        # Check if game ended
        if new_state.is_terminal():
            return self.compute_terminal(new_state, hero_player)

        # Score differential reward
        if self.config.score_differential_weight > 0:
            new_score = new_state.player_boards[hero_player].score
            score_diff = new_score - prev_hero_score

            # Normalize by max score
            normalized_diff = score_diff / self.config.max_score_for_normalization
            reward += self.config.score_differential_weight * normalized_diff

        return reward

    def compute_terminal(
        self,
        final_state: "GameState",
        hero_player: int,
    ) -> float:
        """
        Compute terminal reward at game end.

        Args:
            final_state: Terminal game state
            hero_player: Index of the hero player

        Returns:
            Terminal reward
        """
        winners = final_state.get_winners()
        hero_score = final_state.player_boards[hero_player].score

        if hero_player in winners:
            if len(winners) == 1:
                base_reward = self.config.win_reward
                # Compute margin to second best
                if self.config.terminal_score_diff_weight > 0:
                    other_scores = [
                        final_state.player_boards[i].score
                        for i in range(final_state.num_players)
                        if i != hero_player
                    ]
                    second_best = max(other_scores)
                    margin = (hero_score - second_best) / self.config.max_score_for_normalization
                    return base_reward + self.config.terminal_score_diff_weight * margin
                return base_reward
            else:
                # Shared victory (tie)
                return self.config.tie_reward
        else:
            base_reward = self.config.lose_reward
            # Compute margin to winner (will be negative)
            if self.config.terminal_score_diff_weight > 0:
                winner_score = max(
                    final_state.player_boards[i].score for i in winners
                )
                margin = (hero_score - winner_score) / self.config.max_score_for_normalization
                return base_reward + self.config.terminal_score_diff_weight * margin
            return base_reward
