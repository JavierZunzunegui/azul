"""Player board implementation for Azul game."""

from typing import List, Tuple
import numpy as np
import numpy.typing as npt

from azul.game.tile import TileColor
from azul.game.constants import (
    PATTERN_LINE_SIZES,
    WALL_SIZE,
    WALL_PATTERN,
    FLOOR_LINE_SIZE,
    FLOOR_PENALTIES,
    HORIZONTAL_LINE_BONUS,
    VERTICAL_LINE_BONUS,
    COLOR_SET_BONUS,
)


class PlayerBoard:
    """Manages a single player's board state."""

    # Board configuration
    use_gray_variant: bool

    # Pattern lines: list of (color, count) for each line
    pattern_lines: List[Tuple[TileColor, int] | None]

    # Wall: 5x5 boolean array indicating placed tiles
    wall: npt.NDArray[np.bool_]

    # Wall colors: track which color is at each position
    wall_colors: npt.NDArray[np.object_]

    # Floor line: list of tiles
    floor_line: List[TileColor]

    # Score
    score: int

    def __init__(self, use_gray_variant: bool = False) -> None:
        """
        Initialize player board.

        Args:
            use_gray_variant: If True, use gray variant rules (flexible wall placement)
        """
        self.use_gray_variant = use_gray_variant

        # Pattern lines: list of (color, count) for each line
        # None if line is empty, otherwise (TileColor, int)
        self.pattern_lines: List[Tuple[TileColor, int] | None] = [None] * 5

        # Wall: 5x5 boolean array indicating placed tiles
        self.wall = np.zeros((WALL_SIZE, WALL_SIZE), dtype=bool)

        # Wall colors: track which color is at each position
        self.wall_colors = np.full((WALL_SIZE, WALL_SIZE), None, dtype=object)

        # Floor line: list of tiles
        self.floor_line: List[TileColor] = []

        # Score
        self.score = 0

    def can_place_in_pattern_line(self, color: TileColor, line_idx: int) -> bool:
        """
        Check if tiles of given color can be placed in pattern line.

        Args:
            color: Tile color to place
            line_idx: Pattern line index (0-4)

        Returns:
            True if placement is valid
        """
        if color == TileColor.STARTING_PLAYER:
            return False  # Starting player marker cannot go in pattern lines

        # Check if line is empty or has same color
        if self.pattern_lines[line_idx] is None:
            # Empty line - check if color already on wall in this row
            wall_position = self.get_wall_position_for_color(line_idx, color)
            if wall_position is None:
                return False  # Invalid color for this row
            row, col = wall_position
            return not self.wall[row, col]  # Can place if not already on wall
        else:
            # Line has tiles - must match color
            pattern_line = self.pattern_lines[line_idx]
            assert pattern_line is not None
            existing_color, _ = pattern_line
            if existing_color != color:
                return False

            # Check if line is already complete
            if self.is_pattern_line_complete(line_idx):
                return False

            return True

    def place_in_pattern_line(self, tiles: List[TileColor], line_idx: int) -> List[TileColor]:
        """
        Place tiles in pattern line.

        Args:
            tiles: List of tiles to place
            line_idx: Pattern line index (0-4)

        Returns:
            Overflow tiles that couldn't fit
        """
        if not tiles:
            return []

        color = tiles[0]
        overflow = []

        # Get current count in line
        current_count = 0
        if self.pattern_lines[line_idx] is not None:
            pattern_line = self.pattern_lines[line_idx]
            assert pattern_line is not None
            _, current_count = pattern_line

        # Calculate how many fit
        line_size = PATTERN_LINE_SIZES[line_idx]
        can_add = line_size - current_count
        tiles_to_add = min(can_add, len(tiles))

        # Update pattern line
        new_count = current_count + tiles_to_add
        self.pattern_lines[line_idx] = (color, new_count)

        # Overflow tiles go to floor
        overflow = tiles[tiles_to_add:]

        return overflow

    def is_pattern_line_complete(self, line_idx: int) -> bool:
        """Check if pattern line is complete."""
        if self.pattern_lines[line_idx] is None:
            return False
        pattern_line = self.pattern_lines[line_idx]
        assert pattern_line is not None
        _, count = pattern_line
        return count == PATTERN_LINE_SIZES[line_idx]

    def get_wall_position_for_color(self, line_idx: int, color: TileColor) -> Tuple[int, int] | None:
        """
        Get wall position (row, col) for a color in given pattern line.

        Args:
            line_idx: Pattern line index (0-4)
            color: Tile color

        Returns:
            (row, col) tuple or None if invalid
        """
        if self.use_gray_variant:
            # Gray variant: can place anywhere in row, but not duplicate color in column
            # For simplicity, we'll find first available column for this color
            # This is a simplified implementation - full variant allows choice
            row = line_idx
            for col in range(WALL_SIZE):
                if not self.wall[row, col]:
                    # Check if this color already exists in this column
                    color_in_col = any(
                        self.wall_colors[r, col] == color for r in range(WALL_SIZE)
                    )
                    if not color_in_col:
                        return (row, col)
            return None
        else:
            # Colored variant: fixed positions from WALL_PATTERN
            row = line_idx
            for col in range(WALL_SIZE):
                if WALL_PATTERN[row][col] == color:
                    return (row, col)
            return None

    def move_to_wall(self, line_idx: int) -> Tuple[int, int, int]:
        """
        Move completed pattern line to wall and score.

        Args:
            line_idx: Pattern line index (0-4)

        Returns:
            (row, col, points_scored) tuple
        """
        if not self.is_pattern_line_complete(line_idx):
            raise ValueError(f"Pattern line {line_idx} is not complete")

        pattern_line = self.pattern_lines[line_idx]
        assert pattern_line is not None
        color, _ = pattern_line
        wall_pos = self.get_wall_position_for_color(line_idx, color)

        if wall_pos is None:
            raise ValueError(f"Cannot find wall position for {color} in line {line_idx}")

        row, col = wall_pos

        # Place tile on wall
        self.wall[row, col] = True
        self.wall_colors[row, col] = color

        # Calculate score
        points = self._score_tile_placement(row, col)

        return row, col, points

    def _score_tile_placement(self, row: int, col: int) -> int:
        """
        Calculate score for placing a tile at (row, col).

        Scoring rules:
        - If tile is isolated (no adjacent tiles): 1 point
        - If tile has adjacent tiles horizontally: count all horizontal tiles
        - If tile has adjacent tiles vertically: count all vertical tiles
        - If both directions: add both scores

        Args:
            row: Wall row
            col: Wall column

        Returns:
            Points scored
        """
        horizontal_tiles = self._count_connected_tiles(row, col, is_horizontal=True)
        vertical_tiles = self._count_connected_tiles(row, col, is_horizontal=False)

        if horizontal_tiles == 1 and vertical_tiles == 1:
            # Isolated tile
            return 1
        elif horizontal_tiles > 1 and vertical_tiles > 1:
            # Both directions
            return horizontal_tiles + vertical_tiles
        else:
            # One direction
            return max(horizontal_tiles, vertical_tiles)

    def _count_connected_tiles(self, row: int, col: int, is_horizontal: bool) -> int:
        """
        Count connected tiles in a direction including the tile at (row, col).

        Args:
            row: Wall row
            col: Wall column
            is_horizontal: True for horizontal, False for vertical

        Returns:
            Number of connected tiles
        """
        count = 1  # Include the tile itself

        if is_horizontal:
            # Count left
            c = col - 1
            while c >= 0 and self.wall[row, c]:
                count += 1
                c -= 1
            # Count right
            c = col + 1
            while c < WALL_SIZE and self.wall[row, c]:
                count += 1
                c += 1
        else:
            # Count up
            r = row - 1
            while r >= 0 and self.wall[r, col]:
                count += 1
                r -= 1
            # Count down
            r = row + 1
            while r < WALL_SIZE and self.wall[r, col]:
                count += 1
                r += 1

        return count

    def clear_pattern_line(self, line_idx: int, was_complete: bool = False) -> List[TileColor]:
        """
        Clear pattern line and return tiles for discard.

        Args:
            line_idx: Pattern line index (0-4)
            was_complete: True if the line was complete (one tile went to wall)

        Returns:
            List of tiles to discard
        """
        if self.pattern_lines[line_idx] is None:
            return []

        pattern_line = self.pattern_lines[line_idx]
        assert pattern_line is not None
        color, count = pattern_line
        self.pattern_lines[line_idx] = None

        # If line was complete, one tile went to wall, so return count-1
        # If incomplete, return all tiles
        return [color] * (count - 1 if was_complete else count)

    def add_to_floor(self, tiles: List[TileColor]) -> List[TileColor]:
        """
        Add tiles to floor line.

        Args:
            tiles: Tiles to add to floor

        Returns:
            Overflow tiles that didn't fit in floor (to be discarded)
        """
        overflow = []
        for tile in tiles:
            if len(self.floor_line) < FLOOR_LINE_SIZE:
                self.floor_line.append(tile)
            else:
                # Tiles beyond floor line capacity overflow to discard
                overflow.append(tile)
        return overflow

    def calculate_floor_penalty(self) -> int:
        """
        Calculate penalty from floor line.

        Returns:
            Penalty value (positive number to subtract from score)
        """
        penalty = 0
        for i in range(len(self.floor_line)):
            if i < len(FLOOR_PENALTIES):
                penalty += abs(FLOOR_PENALTIES[i])
        return penalty

    def clear_floor_line(self) -> Tuple[List[TileColor], bool]:
        """
        Clear floor line and return tiles for discard.

        Returns:
            (tiles_to_discard, has_starting_player_marker) tuple
        """
        has_marker = TileColor.STARTING_PLAYER in self.floor_line
        tiles: List[TileColor] = [t for t in self.floor_line if t != TileColor.STARTING_PLAYER]
        self.floor_line = []
        return tiles, has_marker

    def has_horizontal_line_complete(self) -> bool:
        """
        Check if any horizontal line is complete on the wall.

        Returns:
            True if at least one row is complete
        """
        for row in range(WALL_SIZE):
            if all(self.wall[row, :]):
                return True
        return False

    def calculate_end_game_bonus(self) -> int:
        """
        Calculate end-game bonuses.

        Bonuses:
        - Complete horizontal line (5 tiles in a row): +2 points each
        - Complete vertical line (5 tiles in a column): +7 points each
        - Complete color (all 5 tiles of one color): +10 points each

        Returns:
            Total bonus points
        """
        bonus = 0

        # Horizontal lines
        for row in range(WALL_SIZE):
            if all(self.wall[row, :]):
                bonus += HORIZONTAL_LINE_BONUS

        # Vertical lines
        for col in range(WALL_SIZE):
            if all(self.wall[:, col]):
                bonus += VERTICAL_LINE_BONUS

        # Color sets (all 5 tiles of one color on wall)
        for color in TileColor.get_tile_colors():
            color_count = 0
            for row in range(WALL_SIZE):
                for col in range(WALL_SIZE):
                    if self.wall_colors[row, col] == color:
                        color_count += 1
            if color_count == 5:
                bonus += COLOR_SET_BONUS

        return bonus

    def update_score(self, points: int) -> None:
        """
        Update score by adding points (can be negative for penalties).

        Note: Score can temporarily go negative during a round.
        It will be clamped to 0 at the end of each round per official Azul rules.

        Args:
            points: Points to add (can be negative for penalties)
        """
        self.score += points

    def __str__(self) -> str:
        """String representation of the board for debugging."""
        lines = [f"Score: {self.score}"]
        lines.append("Pattern Lines:")
        for i, line in enumerate(self.pattern_lines):
            if line:
                color, count = line
                lines.append(f"  {i}: {str(color) * count}")
            else:
                lines.append(f"  {i}: empty")
        lines.append("Wall:")
        for row in range(WALL_SIZE):
            row_str = ""
            for col in range(WALL_SIZE):
                if self.wall[row, col]:
                    row_str += str(self.wall_colors[row, col])
                else:
                    row_str += "."
            lines.append(f"  {row_str}")
        lines.append(f"Floor: {[str(t) for t in self.floor_line]}")
        return "\n".join(lines)
