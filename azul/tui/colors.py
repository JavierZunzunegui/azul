"""Color mappings for TUI tile display."""

from azul.game.tile import TileColor

# Map TileColor to (background_color, foreground_color, display_char)
TILE_STYLES: dict[TileColor, tuple[str, str, str]] = {
    TileColor.BLUE: ("blue", "white", "B"),
    TileColor.YELLOW: ("yellow", "black", "Y"),
    TileColor.RED: ("red", "white", "R"),
    TileColor.BLACK: ("rgb(60,60,60)", "white", "K"),
    TileColor.WHITE: ("white", "black", "W"),
    TileColor.STARTING_PLAYER: ("magenta", "white", "1"),
}

# Empty slot character
EMPTY_SLOT = "·"

# Wall slot showing expected color (dimmed)
WALL_EMPTY_STYLES: dict[TileColor, tuple[str, str, str]] = {
    TileColor.BLUE: ("rgb(30,30,80)", "rgb(80,80,150)", "b"),
    TileColor.YELLOW: ("rgb(80,80,30)", "rgb(150,150,80)", "y"),
    TileColor.RED: ("rgb(80,30,30)", "rgb(150,80,80)", "r"),
    TileColor.BLACK: ("rgb(30,30,30)", "rgb(80,80,80)", "k"),
    TileColor.WHITE: ("rgb(60,60,60)", "rgb(120,120,120)", "w"),
}


def tile_markup(color: TileColor) -> str:
    """Return Rich markup for a tile."""
    bg, fg, char = TILE_STYLES[color]
    return f"[{fg} on {bg}]{char}[/]"


def empty_slot_markup() -> str:
    """Return markup for an empty pattern line slot."""
    return f"[dim]{EMPTY_SLOT}[/]"


def wall_empty_markup(expected_color: TileColor) -> str:
    """Return markup for an empty wall slot showing expected color."""
    bg, fg, char = WALL_EMPTY_STYLES[expected_color]
    return f"[{fg} on {bg}]{char}[/]"


def wall_filled_markup(color: TileColor) -> str:
    """Return markup for a filled wall slot."""
    return tile_markup(color)
