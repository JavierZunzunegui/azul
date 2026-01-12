"""Reward calculation for Azul RL environment."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from azul.game.state import GameState
    from azul.game.action import Action


@dataclass
class RewardConfig:
    """Configuration for reward calculation."""

    # Terminal rewards
    win_reward: float = 1.0
    lose_reward: float = -1.0
    tie_reward: float = 0.0

    # Per-turn rewards (score differential)
    score_differential_weight: float = 0.01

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
        prev_state: "GameState",
        action: "Action",
        new_state: "GameState",
        hero_player: int,
    ) -> float:
        """
        Compute reward for a state transition.

        Args:
            prev_state: State before action
            action: Action taken (unused but available for shaped rewards)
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
            prev_score = prev_state.player_boards[hero_player].score
            new_score = new_state.player_boards[hero_player].score
            score_diff = new_score - prev_score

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

        if hero_player in winners:
            if len(winners) == 1:
                return self.config.win_reward
            else:
                # Shared victory (tie)
                return self.config.tie_reward
        else:
            return self.config.lose_reward
