"""Random agent for Azul."""

import random
from typing import List

from azul.game.state import GameState
from azul.game.action import Action
from azul.agents.base_agent import BaseAgent


class RandomAgent(BaseAgent):
    """Agent that selects actions uniformly at random."""

    rng: random.Random

    def __init__(self, player_id: int, seed: int | None = None):
        """
        Initialize random agent.

        Args:
            player_id: Player ID
            seed: Random seed (optional)
        """
        super().__init__(player_id)
        self.rng = random.Random(seed)

    def select_action(self, state: GameState, legal_actions: List[Action]) -> Action:
        """
        Select a random legal action.

        Args:
            state: Current game state
            legal_actions: List of legal actions

        Returns:
            Randomly selected action
        """
        if not legal_actions:
            raise ValueError("No legal actions available")

        return self.rng.choice(legal_actions)
