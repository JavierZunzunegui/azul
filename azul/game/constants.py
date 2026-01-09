"""Game constants for Azul."""

from typing import ClassVar
from azul.game.tile import TileColor

# Tile configuration
TILES_PER_COLOR = 20
TOTAL_TILES = 100
FACTORY_TILE_COUNT = 4

# Board configuration
PATTERN_LINE_SIZES = [1, 2, 3, 4, 5]
WALL_SIZE = 5
FLOOR_LINE_SIZE = 7
FLOOR_PENALTIES = [-1, -1, -2, -2, -2, -3, -3]

# Player counts and factories
FACTORIES_BY_PLAYER_COUNT = {
    2: 5,
    3: 7,
    4: 9
}

# Scoring bonuses
HORIZONTAL_LINE_BONUS = 2
VERTICAL_LINE_BONUS = 7
COLOR_SET_BONUS = 10

# Wall pattern (colored side) - fixed color positions
# Each row has the 5 colors in a specific order, rotated per row
WALL_PATTERN = [
    [TileColor.BLUE, TileColor.YELLOW, TileColor.RED, TileColor.BLACK, TileColor.WHITE],
    [TileColor.WHITE, TileColor.BLUE, TileColor.YELLOW, TileColor.RED, TileColor.BLACK],
    [TileColor.BLACK, TileColor.WHITE, TileColor.BLUE, TileColor.YELLOW, TileColor.RED],
    [TileColor.RED, TileColor.BLACK, TileColor.WHITE, TileColor.BLUE, TileColor.YELLOW],
    [TileColor.YELLOW, TileColor.RED, TileColor.BLACK, TileColor.WHITE, TileColor.BLUE],
]

# Game phases
class GamePhase:
    """Game phase constants."""
    FACTORY_OFFER: ClassVar[str] = "FACTORY_OFFER"
    WALL_TILING: ClassVar[str] = "WALL_TILING"
    GAME_OVER: ClassVar[str] = "GAME_OVER"
