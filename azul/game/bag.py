"""Tile bag implementation for Azul game."""

import random
from typing import List

from azul.game.tile import TileColor
from azul.game.constants import TILES_PER_COLOR


class TileBag:
    """Manages the tile bag and drawing tiles."""

    rng: random.Random
    tiles: List[TileColor]

    def __init__(self, seed: int | None = None):
        """
        Initialize tile bag with all tiles.

        Args:
            seed: Random seed for reproducible games (optional)
        """
        self.rng = random.Random(seed)
        self.tiles: List[TileColor] = []
        self._initialize_tiles()

    def _initialize_tiles(self) -> None:
        """Initialize bag with all tiles (20 of each color)."""
        self.tiles = []
        for color in TileColor.get_tile_colors():
            self.tiles.extend([color] * TILES_PER_COLOR)
        self.rng.shuffle(self.tiles)

    def draw(self, count: int) -> List[TileColor]:
        """
        Draw tiles from the bag.

        Args:
            count: Number of tiles to draw

        Returns:
            List of drawn tiles (may be fewer than requested if bag is empty)
        """
        drawn = []
        for _ in range(count):
            if self.tiles:
                drawn.append(self.tiles.pop())
        return drawn

    def refill_from_discard(self, discard: List[TileColor]) -> None:
        """
        Refill bag from discard pile.

        Args:
            discard: List of tiles from discard pile
        """
        self.tiles.extend(discard)
        self.rng.shuffle(self.tiles)

    def is_empty(self) -> bool:
        """Check if bag is empty."""
        return len(self.tiles) == 0

    def count(self) -> int:
        """Get number of tiles remaining in bag."""
        return len(self.tiles)

    def __len__(self) -> int:
        """Get number of tiles in bag."""
        return len(self.tiles)
