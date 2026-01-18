"""Observation builder for converting GameState to tensor observations."""

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import gymnasium
import torch

from azul.game.tile import TileColor
from azul.game.constants import (
    TILES_PER_COLOR,
    FACTORIES_BY_PLAYER_COUNT,
    PATTERN_LINE_SIZES,
    WALL_SIZE,
    FLOOR_LINE_SIZE,
)

if TYPE_CHECKING:
    from azul.game.state import GameState
    from azul.game.player_board import PlayerBoard


# Number of regular tile colors (excluding starting player marker)
NUM_COLORS = 5

# Maximum factories (4-player game)
MAX_FACTORIES = FACTORIES_BY_PLAYER_COUNT[4]

# Maximum players
MAX_PLAYERS = 4


@dataclass
class Observation:
    """Structured observation for RL agent."""

    factories: npt.NDArray[np.float32]  # (9, 5)
    center: npt.NDArray[np.float32]  # (5,)
    center_has_starting_player: npt.NDArray[np.float32]  # (1,)
    hero_pattern_lines: npt.NDArray[np.float32]  # (5, 6)
    hero_wall: npt.NDArray[np.float32]  # (5, 5)
    hero_floor: npt.NDArray[np.float32]  # (7,)
    hero_score: npt.NDArray[np.float32]  # (1,)
    opponent_pattern_lines: npt.NDArray[np.float32]  # (3, 5, 6)
    opponent_walls: npt.NDArray[np.float32]  # (3, 5, 5)
    opponent_floors: npt.NDArray[np.float32]  # (3, 7)
    opponent_scores: npt.NDArray[np.float32]  # (3,)
    opponent_mask: npt.NDArray[np.float32]  # (3,)
    bag_remaining: npt.NDArray[np.float32]  # (5,)
    round_number: npt.NDArray[np.float32]  # (1,)
    num_players: npt.NDArray[np.float32]  # (1,)

    def to_dict(self) -> dict[str, npt.NDArray[np.float32]]:
        """Convert to dict for backward compatibility."""
        return {field.name: getattr(self, field.name) for field in fields(self)}


def observation_to_tensors(
    obs: Observation | dict[str, npt.NDArray[np.float32]],
    device: str = "cpu",
) -> dict[str, torch.Tensor]:
    """
    Convert Observation to dict of tensors with batch dimension.

    Replaces duplicate _dict_to_tensors() methods in trainer, evaluator, neural_agent.

    Args:
        obs: Observation dataclass or dict of numpy arrays
        device: Device to place tensors on

    Returns:
        Dict of tensors with batch dimension
    """
    obs_dict = obs.to_dict() if isinstance(obs, Observation) else obs

    tensor_dict = {}
    for key, value in obs_dict.items():
        # Ensure value is at least 1D
        if value.ndim == 0:
            value = value.reshape(1)

        # Convert to tensor and add batch dimension
        tensor = torch.from_numpy(value).unsqueeze(0).to(device)
        tensor_dict[key] = tensor

    return tensor_dict


@dataclass
class ObservationConfig:
    """Configuration for observation building."""

    max_players: int = MAX_PLAYERS
    max_factories: int = MAX_FACTORIES
    normalize_scores: bool = True
    max_score_for_normalization: float = 150.0


class ObservationBuilder:
    """Converts GameState to observation tensors for RL."""

    def __init__(self, config: ObservationConfig | None = None) -> None:
        """
        Initialize observation builder.

        Args:
            config: Configuration for observation building
        """
        self.config = config or ObservationConfig()
        self._color_to_index = {
            color: i for i, color in enumerate(TileColor.get_tile_colors())
        }

    def build(self, state: "GameState", hero_player: int) -> Observation:
        """
        Build observation from game state.

        Args:
            state: Current GameState
            hero_player: Index of the player we're building observation for

        Returns:
            Observation dataclass
        """
        # Hero player's board
        hero_board = state.player_boards[hero_player]

        # Opponent boards (rotated so hero's opponents are in consistent order)
        opponent_obs = self._build_opponents(state, hero_player)

        return Observation(
            factories=self._build_factories(state),
            center=self._build_center(state),
            center_has_starting_player=np.array(
                [1.0 if state.starting_player_available else 0.0], dtype=np.float32
            ),
            hero_pattern_lines=self._build_pattern_lines(hero_board),
            hero_wall=self._build_wall(hero_board),
            hero_floor=self._build_floor(hero_board),
            hero_score=self._build_score(hero_board),
            opponent_pattern_lines=opponent_obs["pattern_lines"],
            opponent_walls=opponent_obs["walls"],
            opponent_floors=opponent_obs["floors"],
            opponent_scores=opponent_obs["scores"],
            opponent_mask=opponent_obs["mask"],
            bag_remaining=self._build_bag_state(state),
            round_number=np.array(
                [min(state.round_number / 10.0, 1.0)], dtype=np.float32
            ),
            num_players=np.array(
                [state.num_players / MAX_PLAYERS], dtype=np.float32
            ),
        )

    def build_flat(
        self, state: "GameState", hero_player: int
    ) -> npt.NDArray[np.float32]:
        """
        Build flattened observation array.

        Args:
            state: Current GameState
            hero_player: Index of the player we're building observation for

        Returns:
            Flattened numpy array
        """
        obs = self.build(state, hero_player)
        obs_dict = obs.to_dict()
        arrays = [obs_dict[key].flatten() for key in sorted(obs_dict.keys())]
        return np.concatenate(arrays).astype(np.float32)

    def get_observation_space(self) -> gymnasium.spaces.Dict:
        """Return the observation space specification."""
        max_opponents = self.config.max_players - 1

        return gymnasium.spaces.Dict(
            {
                "factories": gymnasium.spaces.Box(
                    low=0.0,
                    high=4.0,  # Max 4 tiles per color per factory
                    shape=(self.config.max_factories, NUM_COLORS),
                    dtype=np.float32,
                ),
                "center": gymnasium.spaces.Box(
                    low=0.0,
                    high=float(TILES_PER_COLOR),
                    shape=(NUM_COLORS,),
                    dtype=np.float32,
                ),
                "center_has_starting_player": gymnasium.spaces.Box(
                    low=0.0, high=1.0, shape=(1,), dtype=np.float32
                ),
                "hero_pattern_lines": gymnasium.spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(WALL_SIZE, NUM_COLORS + 1),  # color one-hot + fill fraction
                    dtype=np.float32,
                ),
                "hero_wall": gymnasium.spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(WALL_SIZE, WALL_SIZE),
                    dtype=np.float32,
                ),
                "hero_floor": gymnasium.spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(FLOOR_LINE_SIZE,),
                    dtype=np.float32,
                ),
                "hero_score": gymnasium.spaces.Box(
                    low=-1.0, high=1.0, shape=(1,), dtype=np.float32
                ),
                "opponent_pattern_lines": gymnasium.spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(max_opponents, WALL_SIZE, NUM_COLORS + 1),
                    dtype=np.float32,
                ),
                "opponent_walls": gymnasium.spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(max_opponents, WALL_SIZE, WALL_SIZE),
                    dtype=np.float32,
                ),
                "opponent_floors": gymnasium.spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(max_opponents, FLOOR_LINE_SIZE),
                    dtype=np.float32,
                ),
                "opponent_scores": gymnasium.spaces.Box(
                    low=-1.0, high=1.0, shape=(max_opponents,), dtype=np.float32
                ),
                "opponent_mask": gymnasium.spaces.Box(
                    low=0.0, high=1.0, shape=(max_opponents,), dtype=np.float32
                ),
                "bag_remaining": gymnasium.spaces.Box(
                    low=0.0, high=1.0, shape=(NUM_COLORS,), dtype=np.float32
                ),
                "round_number": gymnasium.spaces.Box(
                    low=0.0, high=1.0, shape=(1,), dtype=np.float32
                ),
                "num_players": gymnasium.spaces.Box(
                    low=0.0, high=1.0, shape=(1,), dtype=np.float32
                ),
            }
        )

    def get_flat_observation_space(self) -> gymnasium.spaces.Box:
        """Return flattened observation space."""
        obs_space = self.get_observation_space()
        total_size = sum(
            int(np.prod(space.shape)) for space in obs_space.spaces.values() if space.shape is not None
        )
        return gymnasium.spaces.Box(
            low=-1.0, high=float(TILES_PER_COLOR), shape=(total_size,), dtype=np.float32
        )

    def _build_factories(self, state: "GameState") -> npt.NDArray[np.float32]:
        """Build factory observation: (max_factories, 5) tile counts."""
        factories = np.zeros(
            (self.config.max_factories, NUM_COLORS), dtype=np.float32
        )

        for factory_idx, factory in enumerate(state.factories):
            for tile in factory:
                if tile != TileColor.STARTING_PLAYER:
                    color_idx = self._color_to_index[tile]
                    factories[factory_idx, color_idx] += 1.0

        return factories

    def _build_center(self, state: "GameState") -> npt.NDArray[np.float32]:
        """Build center observation: (5,) tile counts per color."""
        center = np.zeros(NUM_COLORS, dtype=np.float32)

        for tile in state.center:
            if tile != TileColor.STARTING_PLAYER:
                color_idx = self._color_to_index[tile]
                center[color_idx] += 1.0

        return center

    def _build_pattern_lines(
        self, board: "PlayerBoard"
    ) -> npt.NDArray[np.float32]:
        """
        Build pattern lines observation: (5, 6) - color one-hot + fill fraction.

        For each pattern line:
        - First 5 values: one-hot encoding of color (all zeros if empty)
        - Last value: fill fraction (count / max_size)
        """
        pattern_lines = np.zeros((WALL_SIZE, NUM_COLORS + 1), dtype=np.float32)

        for line_idx, line in enumerate(board.pattern_lines):
            if line is not None:
                color, count = line
                color_idx = self._color_to_index[color]
                pattern_lines[line_idx, color_idx] = 1.0
                pattern_lines[line_idx, NUM_COLORS] = count / PATTERN_LINE_SIZES[line_idx]

        return pattern_lines

    def _build_wall(self, board: "PlayerBoard") -> npt.NDArray[np.float32]:
        """Build wall observation: (5, 5) boolean grid as float."""
        return board.wall.astype(np.float32)

    def _build_floor(self, board: "PlayerBoard") -> npt.NDArray[np.float32]:
        """Build floor observation: (7,) occupancy."""
        floor = np.zeros(FLOOR_LINE_SIZE, dtype=np.float32)
        for i in range(min(len(board.floor_line), FLOOR_LINE_SIZE)):
            floor[i] = 1.0
        return floor

    def _build_score(self, board: "PlayerBoard") -> npt.NDArray[np.float32]:
        """Build normalized score observation."""
        if self.config.normalize_scores:
            normalized = board.score / self.config.max_score_for_normalization
            # Clamp to [-1, 1] range (scores can be negative due to floor)
            normalized = max(-1.0, min(1.0, normalized))
            return np.array([normalized], dtype=np.float32)
        return np.array([float(board.score)], dtype=np.float32)

    def _build_opponents(
        self, state: "GameState", hero_player: int
    ) -> dict[str, npt.NDArray[np.float32]]:
        """
        Build opponent observations, rotated so opponents are in consistent order.

        Opponents are ordered starting from the next player after hero.
        """
        max_opponents = self.config.max_players - 1

        pattern_lines = np.zeros(
            (max_opponents, WALL_SIZE, NUM_COLORS + 1), dtype=np.float32
        )
        walls = np.zeros(
            (max_opponents, WALL_SIZE, WALL_SIZE), dtype=np.float32
        )
        floors = np.zeros((max_opponents, FLOOR_LINE_SIZE), dtype=np.float32)
        scores = np.zeros(max_opponents, dtype=np.float32)
        mask = np.zeros(max_opponents, dtype=np.float32)

        # Get opponent indices in order after hero
        opponent_indices = [
            (hero_player + 1 + i) % state.num_players
            for i in range(state.num_players - 1)
        ]

        for slot_idx, player_idx in enumerate(opponent_indices):
            board = state.player_boards[player_idx]
            pattern_lines[slot_idx] = self._build_pattern_lines(board)
            walls[slot_idx] = self._build_wall(board)
            floors[slot_idx] = self._build_floor(board)
            scores[slot_idx] = self._build_score(board)[0]
            mask[slot_idx] = 1.0

        return {
            "pattern_lines": pattern_lines,
            "walls": walls,
            "floors": floors,
            "scores": scores,
            "mask": mask,
        }

    def _build_bag_state(self, state: "GameState") -> npt.NDArray[np.float32]:
        """
        Build approximate bag state: (5,) remaining tiles per color normalized.

        This includes tiles in bag + discard (since they'll be refilled).
        """
        remaining = np.zeros(NUM_COLORS, dtype=np.float32)

        # Count tiles in bag
        for tile in state.bag.tiles:
            if tile != TileColor.STARTING_PLAYER:
                color_idx = self._color_to_index[tile]
                remaining[color_idx] += 1.0

        # Count tiles in discard (will be refilled)
        for tile in state.discard:
            if tile != TileColor.STARTING_PLAYER:
                color_idx = self._color_to_index[tile]
                remaining[color_idx] += 1.0

        # Normalize by max tiles per color
        return (remaining / TILES_PER_COLOR).astype(np.float32)
