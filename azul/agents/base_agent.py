"""Base agent interface for Azul."""

from abc import ABC, abstractmethod
from typing import List

from azul.game.state import GameState
from azul.game.action import Action


class BaseAgent(ABC):
    """Abstract agent interface."""

    player_id: int

    def __init__(self, player_id: int):
        """
        Initialize agent.

        Args:
            player_id: Player ID this agent is playing as
        """
        self.player_id = player_id

    @abstractmethod
    def select_action(self, state: GameState, legal_actions: List[Action]) -> Action:
        """
        Select an action from legal actions.

        Args:
            state: Current game state
            legal_actions: List of legal actions

        Returns:
            Selected action
        """

    def game_over(self, final_state: GameState, reward: float) -> None:
        """
        Called when game ends.

        Args:
            final_state: Final game state
            reward: Final reward/score
        """
        pass  # Default: do nothing
