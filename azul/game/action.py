"""Action representation for Azul game."""

from typing import ClassVar
from azul.game.tile import TileColor


class ActionRegistry:
    """Registry for enumerating all possible actions with bidirectional lookup."""

    _cache: dict[int, tuple[list['Action'], dict[int, 'Action'], dict['Action', int]]] = {}

    @classmethod
    def _generate_actions(cls, num_factories: int) -> list['Action']:
        """
        Generate all actions: center first, then factories 0 to num_factories-1.

        Args:
            num_factories: Number of factory displays

        Returns:
            List of all possible actions in order
        """
        actions = []

        # Center first (source_id = -1), then factories (0 to num_factories-1)
        sources = [-1] + list(range(num_factories))

        for source_id in sources:
            for color in TileColor.get_tile_colors():  # 5 colors
                for target_line in list(range(5)) + [-1]:  # 0-4, then floor (-1)
                    # Import Action here to avoid circular dependency
                    actions.append(Action(source_id, color, target_line))

        return actions

    @classmethod
    def _get_or_generate(cls, num_factories: int) -> tuple[list['Action'], dict[int, 'Action'], dict['Action', int]]:
        """
        Get from cache or generate and cache.

        Args:
            num_factories: Number of factory displays

        Returns:
            Tuple of (actions_list, action_dict, reverse_dict)
        """
        if num_factories not in cls._cache:
            actions = cls._generate_actions(num_factories)
            action_dict = {i: action for i, action in enumerate(actions)}
            reverse_dict = {action: i for i, action in enumerate(actions)}
            cls._cache[num_factories] = (actions, action_dict, reverse_dict)
        return cls._cache[num_factories]

    @classmethod
    def get_all_actions(cls, num_factories: int = 9) -> list['Action']:
        """
        Get ordered list of all possible actions (center first).

        Args:
            num_factories: Number of factory displays

        Returns:
            List of all actions in index order
        """
        actions, _, _ = cls._get_or_generate(num_factories)
        return actions

    @classmethod
    def get_action_dict(cls, num_factories: int = 9) -> dict[int, 'Action']:
        """
        Get mapping: ID → Action.

        Args:
            num_factories: Number of factory displays

        Returns:
            Dictionary mapping action index to Action object
        """
        _, action_dict, _ = cls._get_or_generate(num_factories)
        return action_dict

    @classmethod
    def get_reverse_dict(cls, num_factories: int = 9) -> dict['Action', int]:
        """
        Get mapping: Action → ID.

        Args:
            num_factories: Number of factory displays

        Returns:
            Dictionary mapping Action object to action index
        """
        _, _, reverse_dict = cls._get_or_generate(num_factories)
        return reverse_dict


class Action:
    """Represents a player action in Azul."""

    # Source types
    SOURCE_FACTORY: ClassVar[str] = "factory"
    SOURCE_CENTER: ClassVar[str] = "center"

    # Instance fields
    source_id: int
    tile_color: TileColor
    target_pattern_line: int

    def __init__(
        self,
        source_id: int,
        tile_color: TileColor,
        target_pattern_line: int
    ):
        """
        Initialize an action.

        Args:
            source_id: Factory index (0-8) or -1 for center
            tile_color: Color of tiles to take
            target_pattern_line: Pattern line index (0-4) or -1 for floor
        """
        self.source_id = source_id
        self.tile_color = tile_color
        self.target_pattern_line = target_pattern_line

    @property
    def source_type(self) -> str:
        """
        Derive source type from source_id.

        Returns:
            "factory" if source_id >= 0, "center" if source_id == -1
        """
        return self.SOURCE_CENTER if self.source_id == -1 else self.SOURCE_FACTORY

    def __eq__(self, other: object) -> bool:
        """Check equality."""
        if not isinstance(other, Action):
            return False
        return (
            self.source_id == other.source_id and
            self.tile_color == other.tile_color and
            self.target_pattern_line == other.target_pattern_line
        )

    def __hash__(self) -> int:
        """Hash for use in sets/dicts."""
        return hash((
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
        return cls(factory_id, tile_color, target_line)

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
        return cls(-1, tile_color, target_line)

    def to_index(self, num_factories: int = 9) -> int:
        """
        Convert action to discrete index for neural network.

        Index calculation (center-first ordering):
        - Sources: center (-1) first, then factories (0 to num_factories-1)
        - Colors: 5 regular colors (excluding starting player marker)
        - Targets: 5 pattern lines + 1 floor = 6 options

        Total actions: (num_factories + 1) * 5 * 6

        Args:
            num_factories: Number of factory displays

        Returns:
            Action index
        """
        reverse_dict = ActionRegistry.get_reverse_dict(num_factories)
        return reverse_dict[self]

    @classmethod
    def from_index(cls, index: int, num_factories: int = 9) -> 'Action':
        """
        Convert discrete index to action.

        Index calculation (center-first ordering):
        - Sources: center (-1) first, then factories (0 to num_factories-1)

        Args:
            index: Action index
            num_factories: Number of factory displays

        Returns:
            Action instance
        """
        action_dict = ActionRegistry.get_action_dict(num_factories)
        return action_dict[index]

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
