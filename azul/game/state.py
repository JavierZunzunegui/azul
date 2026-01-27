"""Game state implementation for Azul."""

from typing import List
from copy import deepcopy

from azul.game.tile import TileColor
from azul.game.constants import (
    FACTORIES_BY_PLAYER_COUNT,
    FACTORY_TILE_COUNT,
    GamePhase,
)
from azul.game.player_board import PlayerBoard
from azul.game.bag import TileBag
from azul.game.action import Action


class GameState:
    """Complete game state representation."""

    # Game configuration
    num_players: int
    num_factories: int

    # Game components
    player_boards: List[PlayerBoard]
    bag: TileBag
    factories: List[List[TileColor]]
    center: List[TileColor]
    discard: List[TileColor]

    # Game state
    current_player: int
    round_number: int
    phase: str
    starting_player_next_round: int
    starting_player_available: bool

    def __init__(
        self,
        num_players: int,
        seed: int | None = None
    ):
        """
        Initialize game state.

        Args:
            num_players: Number of players (2-4)
            seed: Random seed for reproducible games
        """
        if num_players < 2 or num_players > 4:
            raise ValueError("Number of players must be between 2 and 4")

        self.num_players = num_players
        self.num_factories = FACTORIES_BY_PLAYER_COUNT[num_players]

        # Game components
        self.player_boards = [PlayerBoard() for _ in range(num_players)]
        self.bag = TileBag(seed)
        self.factories: List[List[TileColor]] = [[] for _ in range(self.num_factories)]
        self.center: List[TileColor] = []
        self.discard: List[TileColor] = []

        # Game state
        self.current_player = 0
        self.round_number = 0
        self.phase = GamePhase.FACTORY_OFFER
        self.starting_player_next_round = 0
        self.starting_player_available = True  # Marker available in center

        # Floor lines as they were before wall tiling cleared them (for display)
        self.floor_lines_before_clearing: List[List[TileColor]] = [[] for _ in range(num_players)]

        # Initialize first round
        self._setup_round()

    def _setup_round(self) -> None:
        """Setup factories for a new round."""
        self.round_number += 1
        self.phase = GamePhase.FACTORY_OFFER
        self.starting_player_available = True
        self.center = [TileColor.STARTING_PLAYER]
        self.current_player = self.starting_player_next_round

        # Fill factories
        for factory_idx in range(self.num_factories):
            tiles = self.bag.draw(FACTORY_TILE_COUNT)

            # If bag is empty, refill from discard
            if len(tiles) < FACTORY_TILE_COUNT and self.discard:
                self.bag.refill_from_discard(self.discard)
                self.discard = []
                tiles.extend(self.bag.draw(FACTORY_TILE_COUNT - len(tiles)))

            self.factories[factory_idx] = sorted(tiles, key=lambda t: t.value)

    def get_legal_actions(self, player_idx: int | None = None) -> List[Action]:
        """
        Get legal actions for current player.

        Args:
            player_idx: Player index (defaults to current player)

        Returns:
            List of legal actions
        """
        if player_idx is None:
            player_idx = self.current_player

        if self.phase != GamePhase.FACTORY_OFFER:
            return []

        legal_actions = []
        board = self.player_boards[player_idx]

        # Actions from factories
        for factory_idx, factory in enumerate(self.factories):
            if not factory:
                continue

            # Get unique colors in this factory
            colors_in_factory = set(factory)
            for color in colors_in_factory:
                # Try placing in each pattern line
                for line_idx in range(5):
                    if board.can_place_in_pattern_line(color, line_idx):
                        legal_actions.append(
                            Action.from_factory(factory_idx, color, line_idx)
                        )

                # Can always place in floor
                legal_actions.append(
                    Action.from_factory(factory_idx, color, -1)
                )

        # Actions from center
        if self.center:
            colors_in_center = set(c for c in self.center if c != TileColor.STARTING_PLAYER)
            for color in colors_in_center:
                # Try placing in each pattern line
                for line_idx in range(5):
                    if board.can_place_in_pattern_line(color, line_idx):
                        legal_actions.append(
                            Action.from_center(color, line_idx)
                        )

                # Can always place in floor
                legal_actions.append(
                    Action.from_center(color, -1)
                )

        return legal_actions

    def apply_action(self, action: Action) -> None:
        """
        Apply an action and update game state.

        Args:
            action: Action to apply
        """
        if self.phase != GamePhase.FACTORY_OFFER:
            raise ValueError("Cannot apply action outside FACTORY_OFFER phase")

        board = self.player_boards[self.current_player]

        # Collect tiles
        if action.source_type == Action.SOURCE_FACTORY:
            tiles = self._take_from_factory(action.source_id, action.tile_color)
        else:
            tiles = self._take_from_center(action.tile_color)

        # Place tiles
        if action.target_pattern_line >= 0:
            # Place in pattern line
            overflow = board.place_in_pattern_line(tiles, action.target_pattern_line)
            if overflow:
                floor_overflow = board.add_to_floor(overflow)
                self.discard.extend(floor_overflow)
        else:
            # Place directly in floor
            floor_overflow = board.add_to_floor(tiles)
            self.discard.extend(floor_overflow)

        # Move to next player
        self._next_player()

    def _take_from_factory(self, factory_idx: int, color: TileColor) -> List[TileColor]:
        """
        Take tiles of given color from factory and move rest to center.

        Args:
            factory_idx: Factory index
            color: Color to take

        Returns:
            List of tiles taken
        """
        factory = self.factories[factory_idx]
        taken = [t for t in factory if t == color]
        remaining = [t for t in factory if t != color]

        # Move remaining tiles to center
        self.center.extend(remaining)

        # Clear factory
        self.factories[factory_idx] = []

        return taken

    def _take_from_center(self, color: TileColor) -> List[TileColor]:
        """
        Take tiles of given color from center.

        Args:
            color: Color to take

        Returns:
            List of tiles taken
        """
        taken = [t for t in self.center if t == color]

        # Check if marker is present BEFORE modifying center
        take_marker = self.starting_player_available and TileColor.STARTING_PLAYER in self.center

        # Remove taken tiles from center
        self.center = [t for t in self.center if t != color]

        # If marker was present, take it now
        if take_marker:
            self.center.remove(TileColor.STARTING_PLAYER)
            self.starting_player_available = False
            self.starting_player_next_round = self.current_player

            # Add marker to floor line
            board = self.player_boards[self.current_player]
            floor_overflow = board.add_to_floor([TileColor.STARTING_PLAYER])
            # Marker should always fit in floor (max 7 tiles), but handle overflow anyway
            self.discard.extend(floor_overflow)

        return taken

    def _next_player(self) -> None:
        """Move to next player or next phase."""
        # Check if factory offer phase is complete
        if self._is_factory_offer_complete():
            self.phase = GamePhase.WALL_TILING
            self._execute_wall_tiling_phase()
        else:
            # Move to next player
            self.current_player = (self.current_player + 1) % self.num_players

    def _is_factory_offer_complete(self) -> bool:
        """Check if all factories and center are empty."""
        factories_empty = all(not factory for factory in self.factories)
        center_empty = len(self.center) == 0
        return factories_empty and center_empty

    def _execute_wall_tiling_phase(self) -> None:
        """Execute wall tiling phase for all players."""
        # Snapshot floor lines before clearing (for TUI scoring display)
        self.floor_lines_before_clearing = [
            list(board.floor_line) for board in self.player_boards
        ]
        for player_idx, board in enumerate(self.player_boards):
            # Process pattern lines
            for line_idx in range(5):
                if board.is_pattern_line_complete(line_idx):
                    # Move to wall and score
                    row, col, points = board.move_to_wall(line_idx)
                    board.update_score(points)

                    # Clear pattern line (one tile went to wall, rest to discard)
                    discarded = board.clear_pattern_line(line_idx, was_complete=True)
                    self.discard.extend(discarded)
                # Incomplete lines remain for next round - no action needed

            # Apply floor penalties
            penalty = board.calculate_floor_penalty()
            board.update_score(-penalty)

            # Clear floor line
            floor_tiles, has_marker = board.clear_floor_line()
            self.discard.extend(floor_tiles)

        # Clamp all scores to 0 (official Azul rules: score never negative between rounds)
        for board in self.player_boards:
            if board.score < 0:
                board.score = 0

        # Check game over
        if self.is_terminal():
            self.phase = GamePhase.GAME_OVER
            self._calculate_final_scores()
        else:
            # Setup next round
            self._setup_round()

    def _calculate_final_scores(self) -> None:
        """Calculate end-game bonuses for all players."""
        for board in self.player_boards:
            bonus = board.calculate_end_game_bonus()
            board.update_score(bonus)

    def is_terminal(self) -> bool:
        """
        Check if game is over.

        Game ends when any player has completed a horizontal line.

        Returns:
            True if game is over
        """
        return any(board.has_horizontal_line_complete() for board in self.player_boards)

    def get_winners(self) -> List[int]:
        """
        Get winning player indices.

        Returns:
            List of player indices (can be multiple in case of tie)
        """
        if not self.is_terminal():
            return []

        # Find max score
        max_score = max(board.score for board in self.player_boards)
        winners = [i for i, board in enumerate(self.player_boards) if board.score == max_score]

        # Tiebreaker: most complete horizontal lines
        if len(winners) > 1:
            def count_horizontal_lines(board: PlayerBoard) -> int:
                count = 0
                for row in range(5):
                    if all(board.wall[row, :]):
                        count += 1
                return count

            max_lines = max(count_horizontal_lines(self.player_boards[i]) for i in winners)
            winners = [i for i in winners if count_horizontal_lines(self.player_boards[i]) == max_lines]

        return winners

    def clone(self) -> 'GameState':
        """Create a deep copy of the game state."""
        return deepcopy(self)

    def __str__(self) -> str:
        """String representation for debugging."""
        lines = [f"Round: {self.round_number}, Phase: {self.phase}, Current Player: {self.current_player}"]
        lines.append(f"Factories: {[[str(t) for t in f] for f in self.factories]}")
        lines.append(f"Center: {[str(t) for t in self.center]}")
        lines.append(f"Bag: {self.bag.count()} tiles")
        for i, board in enumerate(self.player_boards):
            lines.append(f"\nPlayer {i}:")
            lines.append(str(board))
        return "\n".join(lines)
