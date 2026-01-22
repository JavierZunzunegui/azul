"""Gymnasium environment for Azul board game."""

from typing import Any, cast

import numpy as np
import numpy.typing as npt
import gymnasium
from gymnasium import spaces
from gymnasium.core import RenderFrame

from azul.game.state import GameState
from azul.game.action import Action
from azul.game.constants import GamePhase, FACTORIES_BY_PLAYER_COUNT
from azul.env.observation import ObservationBuilder, ObservationConfig
from azul.env.reward import RewardCalculator, RewardConfig
from azul.env.opponents import OpponentPolicy, RandomOpponent


class AzulEnv(gymnasium.Env):
    """Gymnasium environment for Azul board game."""

    metadata = {"render_modes": ["human", "ansi"], "render_fps": 1}

    def __init__(
        self,
        num_players: int = 2,
        hero_player: int = 0,
        opponent_policy: OpponentPolicy | None = None,
        observation_config: ObservationConfig | None = None,
        reward_config: RewardConfig | None = None,
        render_mode: str | None = None,
        seed: int | None = None,
    ) -> None:
        """
        Initialize Azul environment.

        Args:
            num_players: Number of players (2, 3, or 4)
            hero_player: Which player index the RL agent controls
            opponent_policy: Policy for non-hero players (None = RandomOpponent)
            observation_config: Configuration for observation building
            reward_config: Configuration for reward calculation
            render_mode: Render mode ("human", "ansi", or None)
            seed: Random seed for reproducibility
        """
        super().__init__()

        if num_players < 2 or num_players > 4:
            raise ValueError("num_players must be 2, 3, or 4")
        if hero_player < 0 or hero_player >= num_players:
            raise ValueError(f"hero_player must be in [0, {num_players - 1}]")

        self.num_players = num_players
        self.hero_player = hero_player
        self.num_factories = FACTORIES_BY_PLAYER_COUNT[num_players]

        # Components
        self.opponent_policy = opponent_policy or RandomOpponent(seed)
        self.obs_builder = ObservationBuilder(observation_config)
        self.reward_calculator = RewardCalculator(reward_config)

        # Render mode
        self.render_mode = render_mode

        # Seed for game state initialization
        self._seed = seed

        # Current game state (initialized in reset)
        self.state: GameState | None = None

        # Action space: discrete actions indexed by ActionRegistry
        # Size = (num_factories + 1) * 5 colors * 6 targets
        self._action_space_size = (self.num_factories + 1) * 5 * 6
        self.action_space = spaces.Discrete(self._action_space_size)

        # Observation space
        self.observation_space = self.obs_builder.get_observation_space()

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, npt.NDArray[np.float32]], dict[str, Any]]:
        """
        Reset environment to initial state.

        Args:
            seed: Random seed for this episode
            options: Additional options. Supports:
                - hero_player: Change which player the RL agent controls

        Returns:
            Tuple of (observation, info)
        """
        super().reset(seed=seed)

        # Allow changing hero_player via options
        if options and "hero_player" in options:
            new_hero = options["hero_player"]
            if new_hero < 0 or new_hero >= self.num_players:
                raise ValueError(f"hero_player must be in [0, {self.num_players - 1}]")
            self.hero_player = new_hero

        # Generate game seed: use provided seed, or generate from Gymnasium's RNG
        # Don't fall back to self._seed as that would make all episodes identical
        if seed is not None:
            game_seed = seed
        else:
            # Use Gymnasium's RNG (initialized by super().reset()) to generate unique seed
            # Convert to Python int (numpy int64 not accepted by random.Random)
            game_seed = int(self.np_random.integers(0, 2**31 - 1))

        # Create new game state
        self.state = GameState(self.num_players, seed=game_seed)

        # Reset opponent policy
        self.opponent_policy.reset()

        # Execute opponent turns until hero's turn (if hero isn't player 0)
        self._execute_opponent_turns()

        # Build observation (gym expects dict)
        obs = self.obs_builder.build(self.state, self.hero_player).to_dict()

        info = {
            "round_number": self.state.round_number,
            "current_player": self.state.current_player,
            "hero_score": self.state.player_boards[self.hero_player].score,
            "legal_actions": self.get_legal_action_mask(),
        }

        return obs, info

    def step(
        self, action: int
    ) -> tuple[dict[str, npt.NDArray[np.float32]], float, bool, bool, dict[str, Any]]:
        """
        Execute action and return new state.

        Args:
            action: Action index to execute

        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        if self.state is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")

        # Validate action
        legal_mask = self.get_legal_action_mask()
        if not legal_mask[action]:
            raise ValueError(f"Action {action} is not legal in current state")

        # Convert action index to Action object
        action_obj = Action.from_index(action, self.num_factories)

        # Store hero's score before action for reward calculation
        prev_hero_score = self.state.player_boards[self.hero_player].score

        # Apply hero's action
        self.state.apply_action(action_obj)

        # Execute opponent turns until hero's next turn or game over
        self._execute_opponent_turns()

        # Compute reward
        reward = self.reward_calculator.compute(
            prev_hero_score, self.state, self.hero_player
        )

        # Check termination
        terminated = self.state.phase == GamePhase.GAME_OVER
        truncated = False

        # Build observation (gym expects dict)
        obs = self.obs_builder.build(self.state, self.hero_player).to_dict()

        # Info dict
        info = {
            "round_number": self.state.round_number,
            "current_player": self.state.current_player,
            "hero_score": self.state.player_boards[self.hero_player].score,
            "legal_actions": self.get_legal_action_mask(),
        }

        if terminated:
            winners = self.state.get_winners()
            info["winners"] = winners
            info["final_scores"] = [
                board.score for board in self.state.player_boards
            ]
            hero_in_winners = self.hero_player in winners
            info["hero_won"] = hero_in_winners and len(winners) == 1  # Solo win only
            info["hero_draw"] = hero_in_winners and len(winners) > 1  # Tie

        # Render if in human mode
        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, truncated, info

    def get_legal_action_mask(self) -> npt.NDArray[np.bool_]:
        """
        Return boolean mask of legal actions.

        Returns:
            Boolean array of shape (action_space_size,) where True indicates legal
        """
        if self.state is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")

        mask = np.zeros(self._action_space_size, dtype=np.bool_)

        # Get legal actions for hero player
        legal_actions = self.state.get_legal_actions(self.hero_player)

        for action in legal_actions:
            idx = action.to_index(self.num_factories)
            mask[idx] = True

        return mask

    def render(self) -> RenderFrame | list[RenderFrame] | None:
        """
        Render current state.

        Returns:
            String representation if render_mode is "ansi", None otherwise
        """
        if self.state is None:
            return None

        if self.render_mode == "ansi" or self.render_mode == "human":
            output = self._render_ansi()
            if self.render_mode == "human":
                print(output)
                return None
            # Cast to RenderFrame - str is valid for "ansi" render mode
            return cast(RenderFrame, output)

        return None

    def close(self) -> None:
        """Clean up resources."""
        pass

    def _execute_opponent_turns(self) -> None:
        """Execute turns for all non-hero players until hero's turn or game over."""
        if self.state is None:
            return

        while (
            self.state.phase == GamePhase.FACTORY_OFFER
            and self.state.current_player != self.hero_player
        ):
            # Get legal actions for current opponent
            legal_actions = self.state.get_legal_actions()

            if not legal_actions:
                # No legal actions means phase transition (shouldn't happen normally)
                break

            # Select action using opponent policy
            action = self.opponent_policy.select_action(
                self.state, legal_actions, self.state.current_player
            )

            # Apply action
            self.state.apply_action(action)

    def _render_ansi(self) -> str:
        """Render game state as ASCII string."""
        if self.state is None:
            return ""

        lines = []
        lines.append(f"=== Round {self.state.round_number} ===")
        lines.append(f"Phase: {self.state.phase}")
        lines.append(f"Current Player: {self.state.current_player}")
        lines.append(f"Hero Player: {self.hero_player}")
        lines.append("")

        # Factories
        lines.append("Factories:")
        for i, factory in enumerate(self.state.factories):
            tiles_str = " ".join(str(t) for t in factory) if factory else "(empty)"
            lines.append(f"  F{i}: {tiles_str}")

        # Center
        center_str = " ".join(str(t) for t in self.state.center) if self.state.center else "(empty)"
        lines.append(f"Center: {center_str}")
        lines.append("")

        # Player boards
        for player_idx, board in enumerate(self.state.player_boards):
            marker = "*" if player_idx == self.hero_player else " "
            lines.append(f"Player {player_idx}{marker} (Score: {board.score}):")

            # Pattern lines
            for line_idx in range(5):
                line = board.pattern_lines[line_idx]
                if line is not None:
                    color, count = line
                    tiles_str = f"{color}x{count}"
                else:
                    tiles_str = "empty"
                lines.append(f"  Line {line_idx}: {tiles_str}")

            # Wall
            lines.append("  Wall:")
            for row in range(5):
                row_str = "    "
                for col in range(5):
                    row_str += "X" if board.wall[row, col] else "."
                lines.append(row_str)

            # Floor
            floor_str = " ".join(str(t) for t in board.floor_line) if board.floor_line else "(empty)"
            lines.append(f"  Floor: {floor_str}")
            lines.append("")

        return "\n".join(lines)
