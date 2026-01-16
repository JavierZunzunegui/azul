"""Opponent policies for multi-player handling in RL environment."""

import random
from abc import ABC, abstractmethod
from typing import Callable, TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from azul.game.state import GameState
    from azul.game.action import Action
    from azul.agents.base_agent import BaseAgent


class OpponentPolicy(ABC):
    """Abstract base class for opponent policies."""

    @abstractmethod
    def select_action(
        self, state: "GameState", legal_actions: list["Action"], player_idx: int
    ) -> "Action":
        """
        Select action given state and legal actions.

        Args:
            state: Current game state
            legal_actions: List of legal actions
            player_idx: Index of the player selecting the action

        Returns:
            Selected action
        """

    def reset(self) -> None:
        """Reset policy state for new episode."""
        pass


class RandomOpponent(OpponentPolicy):
    """Random action selection."""

    def __init__(self, seed: int | None = None) -> None:
        """
        Initialize random opponent.

        Args:
            seed: Random seed for reproducibility
        """
        self.rng = random.Random(seed)

    def select_action(
        self, state: "GameState", legal_actions: list["Action"], player_idx: int
    ) -> "Action":
        """Select random legal action."""
        if not legal_actions:
            raise ValueError("No legal actions available")
        return self.rng.choice(legal_actions)

    def reset(self) -> None:
        """Reset is no-op for random policy."""
        pass


class AgentOpponent(OpponentPolicy):
    """Wrapper for BaseAgent implementations."""

    def __init__(self, agent: "BaseAgent") -> None:
        """
        Initialize agent opponent wrapper.

        Args:
            agent: BaseAgent implementation to wrap
        """
        self.agent = agent

    def select_action(
        self, state: "GameState", legal_actions: list["Action"], player_idx: int
    ) -> "Action":
        """Delegate to wrapped agent."""
        return self.agent.select_action(state, legal_actions)

    def reset(self) -> None:
        """Reset is no-op for agent wrapper."""
        pass


class SelfPlayOpponent(OpponentPolicy):
    """
    Uses a policy function for self-play training.

    The policy function takes the game state, legal action mask, and player index,
    and returns an action index.
    """

    def __init__(
        self,
        policy_fn: Callable[["GameState", npt.NDArray[np.bool_], int], int],
        num_factories: int = 9,
    ) -> None:
        """
        Initialize self-play opponent.

        Args:
            policy_fn: Function that takes (state, legal_mask, player_idx) and returns action index
            num_factories: Number of factories (for action space size)
        """
        self.policy_fn = policy_fn
        self.num_factories = num_factories

    def select_action(
        self, state: "GameState", legal_actions: list["Action"], player_idx: int
    ) -> "Action":
        """
        Select action using policy function.

        Converts legal_actions to a mask and calls policy_fn.
        """
        from azul.game.action import Action

        # Build legal action mask
        action_space_size = (self.num_factories + 1) * 5 * 6
        legal_mask = np.zeros(action_space_size, dtype=np.bool_)
        for action in legal_actions:
            idx = action.to_index(self.num_factories)
            legal_mask[idx] = True

        # Get action index from policy
        action_idx = self.policy_fn(state, legal_mask, player_idx)

        # Convert back to Action
        return Action.from_index(action_idx, self.num_factories)

    def reset(self) -> None:
        """Reset is no-op for self-play policy."""
        pass
