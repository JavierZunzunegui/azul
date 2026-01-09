"""Tile types and utilities for Azul game."""

from enum import Enum, auto


class TileColor(Enum):
    """Tile colors in Azul game."""
    BLUE = auto()
    YELLOW = auto()
    RED = auto()
    BLACK = auto()
    WHITE = auto()
    STARTING_PLAYER = auto()  # Special marker

    def __str__(self) -> str:
        """String representation for display."""
        color_map = {
            TileColor.BLUE: "B",
            TileColor.YELLOW: "Y",
            TileColor.RED: "R",
            TileColor.BLACK: "K",
            TileColor.WHITE: "W",
            TileColor.STARTING_PLAYER: "1",
        }
        return color_map.get(self, "?")

    @classmethod
    def get_tile_colors(cls) -> list['TileColor']:
        """Get all regular tile colors (excluding starting player marker)."""
        return [cls.BLUE, cls.YELLOW, cls.RED, cls.BLACK, cls.WHITE]
