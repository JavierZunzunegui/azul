"""Tests for TileColor enum."""

import pytest
from azul.game.tile import TileColor


class TestTileColor:
    """Tests for TileColor enum."""

    def test_all_tile_colors_defined(self):
        """Verify all 6 tile colors are defined."""
        assert hasattr(TileColor, 'BLUE')
        assert hasattr(TileColor, 'YELLOW')
        assert hasattr(TileColor, 'RED')
        assert hasattr(TileColor, 'BLACK')
        assert hasattr(TileColor, 'WHITE')
        assert hasattr(TileColor, 'STARTING_PLAYER')

        # Verify they are all TileColor instances
        assert isinstance(TileColor.BLUE, TileColor)
        assert isinstance(TileColor.YELLOW, TileColor)
        assert isinstance(TileColor.RED, TileColor)
        assert isinstance(TileColor.BLACK, TileColor)
        assert isinstance(TileColor.WHITE, TileColor)
        assert isinstance(TileColor.STARTING_PLAYER, TileColor)

    def test_get_tile_colors_count(self):
        """Verify get_tile_colors() returns exactly 5 colors."""
        colors = TileColor.get_tile_colors()
        assert len(colors) == 5

    def test_get_tile_colors_excludes_starting_player(self):
        """Verify STARTING_PLAYER is not included in get_tile_colors()."""
        colors = TileColor.get_tile_colors()
        assert TileColor.STARTING_PLAYER not in colors

    def test_get_tile_colors_order(self):
        """Verify get_tile_colors() returns colors in correct order."""
        colors = TileColor.get_tile_colors()
        expected_order = [
            TileColor.BLUE,
            TileColor.YELLOW,
            TileColor.RED,
            TileColor.BLACK,
            TileColor.WHITE
        ]
        assert colors == expected_order

    def test_get_tile_colors_returns_list(self):
        """Verify get_tile_colors() returns a list."""
        colors = TileColor.get_tile_colors()
        assert isinstance(colors, list)

    @pytest.mark.parametrize("color,expected_str", [
        (TileColor.BLUE, "B"),
        (TileColor.YELLOW, "Y"),
        (TileColor.RED, "R"),
        (TileColor.BLACK, "K"),
        (TileColor.WHITE, "W"),
        (TileColor.STARTING_PLAYER, "1"),
    ])
    def test_string_representation(self, color, expected_str):
        """Test __str__() returns correct string for each color."""
        assert str(color) == expected_str

    def test_enum_equality(self):
        """Test enum equality works correctly."""
        assert TileColor.BLUE == TileColor.BLUE
        assert TileColor.YELLOW == TileColor.YELLOW
        assert TileColor.RED == TileColor.RED
        assert TileColor.BLACK == TileColor.BLACK
        assert TileColor.WHITE == TileColor.WHITE
        assert TileColor.STARTING_PLAYER == TileColor.STARTING_PLAYER

    def test_enum_inequality(self):
        """Test enum inequality works correctly."""
        assert TileColor.BLUE != TileColor.RED
        assert TileColor.BLUE != TileColor.YELLOW
        assert TileColor.RED != TileColor.BLACK
        assert TileColor.WHITE != TileColor.STARTING_PLAYER

    def test_enum_hashable_in_set(self):
        """Test that TileColor enum values can be used in sets."""
        color_set = {TileColor.BLUE, TileColor.RED, TileColor.BLUE}
        # Set should deduplicate the duplicate BLUE
        assert len(color_set) == 2
        assert TileColor.BLUE in color_set
        assert TileColor.RED in color_set

    def test_enum_hashable_as_dict_key(self):
        """Test that TileColor enum values can be used as dict keys."""
        color_dict = {
            TileColor.BLUE: "blue_value",
            TileColor.RED: "red_value",
            TileColor.YELLOW: "yellow_value"
        }
        assert color_dict[TileColor.BLUE] == "blue_value"
        assert color_dict[TileColor.RED] == "red_value"
        assert color_dict[TileColor.YELLOW] == "yellow_value"
        assert len(color_dict) == 3
