"""Action representation for Azul game."""

from typing import Optional
from azul.game.tile import TileColor


class Action:
    """Represents a player action in Azul."""

    # Source types
    SOURCE_FACTORY = "factory"
    SOURCE_CENTER = "center"

    def __init__(
        self,
        source_type: str,
        source_id: int,
        tile_color: TileColor,
        target_pattern_line: int
    ):
        """
        Initialize an action.

        Args:
            source_type: "factory" or "center"
            source_id: Factory index (0-8) or -1 for center
            tile_color: Color of tiles to take
            target_pattern_line: Pattern line index (0-4) or -1 for floor
        """
        self.source_type = source_type
        self.source_id = source_id
        self.tile_color = tile_color
        self.target_pattern_line = target_pattern_line

    def __eq__(self, other: object) -> bool:
        """Check equality."""
        if not isinstance(other, Action):
            return False
        return (
            self.source_type == other.source_type and
            self.source_id == other.source_id and
            self.tile_color == other.tile_color and
            self.target_pattern_line == other.target_pattern_line
        )

    def __hash__(self) -> int:
        """Hash for use in sets/dicts."""
        return hash((
            self.source_type,
            self.source_id,
            self.tile_color,
            self.target_pattern_line
        ))

    def __str__(self) -> str:
        """Human-readable string representation."""
        source = f"factory {self.source_id}" if self.source_type == self.SOURCE_FACTORY else "center"
        target = f"line {self.target_pattern_line}" if self.target_pattern_line >= 0 else "floor"
        return f"Take {self.tile_color} from {source} to {target}"

    def __repr__(self) -> str:
        """Developer-friendly representation."""
        return (
            f"Action(source_type='{self.source_type}', "
            f"source_id={self.source_id}, "
            f"tile_color={self.tile_color}, "
            f"target_pattern_line={self.target_pattern_line})"
        )

    @classmethod
    def from_factory(cls, factory_id: int, tile_color: TileColor, target_line: int) -> 'Action':
        """
        Create action for taking tiles from factory.

        Args:
            factory_id: Factory index
            tile_color: Color to take
            target_line: Target pattern line (0-4) or -1 for floor

        Returns:
            Action instance
        """
        return cls(cls.SOURCE_FACTORY, factory_id, tile_color, target_line)

    @classmethod
    def from_center(cls, tile_color: TileColor, target_line: int) -> 'Action':
        """
        Create action for taking tiles from center.

        Args:
            tile_color: Color to take
            target_line: Target pattern line (0-4) or -1 for floor

        Returns:
            Action instance
        """
        return cls(cls.SOURCE_CENTER, -1, tile_color, target_line)

    def to_index(self, num_factories: int = 9) -> int:
        """
        Convert action to discrete index for neural network.

        Index calculation:
        - Sources: factories (0 to num_factories-1) + center (num_factories)
        - Colors: 5 regular colors (excluding starting player marker)
        - Targets: 5 pattern lines + 1 floor = 6 options

        Total actions: (num_factories + 1) * 5 * 6

        Args:
            num_factories: Number of factory displays

        Returns:
            Action index
        """
        # Get source index
        if self.source_type == self.SOURCE_FACTORY:
            source_idx = self.source_id
        else:
            source_idx = num_factories  # Center is after all factories

        # Get color index
        color_list = TileColor.get_tile_colors()
        color_idx = color_list.index(self.tile_color)

        # Get target index (0-4 for pattern lines, 5 for floor)
        target_idx = self.target_pattern_line if self.target_pattern_line >= 0 else 5

        # Calculate flat index
        num_sources = num_factories + 1
        num_colors = 5
        num_targets = 6

        index = (source_idx * num_colors * num_targets +
                 color_idx * num_targets +
                 target_idx)

        return index

    @classmethod
    def from_index(cls, index: int, num_factories: int = 9) -> 'Action':
        """
        Convert discrete index to action.

        Args:
            index: Action index
            num_factories: Number of factory displays

        Returns:
            Action instance
        """
        num_colors = 5
        num_targets = 6

        # Decode index
        source_idx = index // (num_colors * num_targets)
        remainder = index % (num_colors * num_targets)
        color_idx = remainder // num_targets
        target_idx = remainder % num_targets

        # Convert to action components
        if source_idx < num_factories:
            source_type = cls.SOURCE_FACTORY
            source_id = source_idx
        else:
            source_type = cls.SOURCE_CENTER
            source_id = -1

        color_list = TileColor.get_tile_colors()
        tile_color = color_list[color_idx]

        target_pattern_line = target_idx if target_idx < 5 else -1

        return cls(source_type, source_id, tile_color, target_pattern_line)

    @staticmethod
    def get_action_space_size(num_factories: int = 9) -> int:
        """
        Get total number of possible actions.

        Args:
            num_factories: Number of factory displays

        Returns:
            Action space size
        """
        return (num_factories + 1) * 5 * 6
