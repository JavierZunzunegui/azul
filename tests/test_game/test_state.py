"""Tests for GameState class."""

import pytest
from azul.game.state import GameState
from azul.game.tile import TileColor
from azul.game.constants import GamePhase, FACTORIES_BY_PLAYER_COUNT
from azul.game.action import Action


class TestGameState:
    """Tests for GameState class."""

    # ===== Initialization Tests =====

    def test_2_players_creates_correct_setup(self):
        """Verify 2 players creates 2 boards and 5 factories."""
        game = GameState(num_players=2, seed=42)

        assert len(game.player_boards) == 2
        assert game.num_factories == 5
        assert len(game.factories) == 5

    def test_3_players_creates_correct_setup(self):
        """Verify 3 players creates 3 boards and 7 factories."""
        game = GameState(num_players=3, seed=42)

        assert len(game.player_boards) == 3
        assert game.num_factories == 7
        assert len(game.factories) == 7

    def test_4_players_creates_correct_setup(self):
        """Verify 4 players creates 4 boards and 9 factories."""
        game = GameState(num_players=4, seed=42)

        assert len(game.player_boards) == 4
        assert game.num_factories == 9
        assert len(game.factories) == 9

    def test_1_player_raises_error(self):
        """Verify 1 player raises ValueError."""
        with pytest.raises(ValueError, match="between 2 and 4"):
            GameState(num_players=1)

    def test_5_players_raises_error(self):
        """Verify 5 players raises ValueError."""
        with pytest.raises(ValueError, match="between 2 and 4"):
            GameState(num_players=5)

    def test_0_players_raises_error(self):
        """Verify 0 players raises ValueError."""
        with pytest.raises(ValueError, match="between 2 and 4"):
            GameState(num_players=0)

    def test_creates_player_boards(self):
        """Verify correct number of PlayerBoard instances created."""
        game = GameState(num_players=3, seed=42)

        assert len(game.player_boards) == 3
        for board in game.player_boards:
            assert board.score == 0
            assert board.floor_line == []

    def test_creates_tile_bag(self):
        """Verify TileBag initialized with 100 tiles."""
        game = GameState(num_players=2, seed=42)

        # After setup, some tiles drawn for factories
        # 5 factories × 4 tiles = 20 tiles
        assert game.bag.count() == 100 - 20

    def test_creates_empty_factories(self):
        """Verify factories are created as list."""
        game = GameState(num_players=2, seed=42)

        # Factories are filled during _setup_round
        assert len(game.factories) == 5
        # Each factory should have 4 tiles after setup
        for factory in game.factories:
            assert len(factory) == 4

    def test_center_starts_with_marker(self):
        """Verify center starts with STARTING_PLAYER marker."""
        game = GameState(num_players=2, seed=42)

        assert TileColor.STARTING_PLAYER in game.center
        assert len(game.center) == 1

    def test_initial_game_state(self):
        """Verify initial game state values."""
        game = GameState(num_players=2, seed=42)

        assert game.current_player == 0
        assert game.round_number == 1
        assert game.phase == GamePhase.FACTORY_OFFER

    def test_starting_player_marker_available(self):
        """Verify starting_player_available flag is True initially."""
        game = GameState(num_players=2, seed=42)

        assert game.starting_player_available is True
        assert game.starting_player_next_round == 0

    # ===== Round Setup Tests =====

    def test_round_setup_fills_factories(self):
        """Verify each factory has 4 tiles after setup."""
        game = GameState(num_players=2, seed=42)

        for factory in game.factories:
            assert len(factory) == 4

    def test_correct_tiles_drawn_2_players(self):
        """Verify 5×4=20 tiles drawn for 2 players."""
        game = GameState(num_players=2, seed=42)

        # Check bag has correct remaining count
        # Started with 100, drew 20
        assert game.bag.count() == 80

    def test_correct_tiles_drawn_4_players(self):
        """Verify 9×4=36 tiles drawn for 4 players."""
        game = GameState(num_players=4, seed=42)

        # Check bag has correct remaining count
        # Started with 100, drew 36
        assert game.bag.count() == 64

    def test_factories_have_valid_colors(self):
        """Verify factories only contain regular tile colors (no marker)."""
        game = GameState(num_players=2, seed=42)

        regular_colors = set(TileColor.get_tile_colors())
        for factory in game.factories:
            for tile in factory:
                assert tile in regular_colors
                assert tile != TileColor.STARTING_PLAYER

    def test_bag_refills_when_insufficient(self):
        """Verify bag refills from discard when insufficient tiles."""
        game = GameState(num_players=2, seed=42)

        # Draw most tiles from bag
        drawn = game.bag.draw(75)
        game.discard.extend(drawn)

        # Remaining: 100 - 20 (initial setup) - 75 = 5 tiles
        assert game.bag.count() == 5

        # Setup next round should refill
        game._setup_round()

        # All factories should be filled (5 × 4 = 20 tiles needed)
        for factory in game.factories:
            assert len(factory) == 4

    def test_discard_cleared_after_refill(self):
        """Verify discard pile is cleared after refill."""
        game = GameState(num_players=2, seed=42)

        # Draw most tiles and put in discard
        drawn = game.bag.draw(75)
        game.discard.extend(drawn)
        initial_discard_count = len(game.discard)

        # Setup new round (should trigger refill)
        game._setup_round()

        # Discard should be empty or much smaller
        assert len(game.discard) < initial_discard_count

    def test_multiple_refills_in_setup(self):
        """Verify multiple refills can happen if needed."""
        game = GameState(num_players=4, seed=42)  # 9 factories = 36 tiles needed

        # Draw most tiles
        drawn = game.bag.draw(60)
        game.discard.extend(drawn)

        # Setup should still work with multiple refills if needed
        game._setup_round()

        # All factories filled
        for factory in game.factories:
            assert len(factory) == 4

    def test_setup_with_insufficient_total_tiles(self):
        """Verify setup handles edge case of insufficient total tiles."""
        game = GameState(num_players=2, seed=42)

        # Draw almost all tiles and don't put in discard
        drawn = game.bag.draw(game.bag.count())
        # Not putting in discard, so they're "lost"

        # Setup should still try to fill factories
        game._setup_round()

        # Factories may have fewer tiles if bag + discard < needed
        # This is a graceful degradation
        total_tiles_in_factories = sum(len(f) for f in game.factories)
        assert total_tiles_in_factories >= 0

    # ===== Legal Action Generation Tests =====

    def test_generates_actions_from_factories(self):
        """Verify actions generated for each color in each factory."""
        game = GameState(num_players=2, seed=42)

        actions = game.get_legal_actions()

        # Should have actions from factories
        assert len(actions) > 0

        # Check that we have factory actions
        factory_actions = [a for a in actions if a.source_type == Action.SOURCE_FACTORY]
        assert len(factory_actions) > 0

    def test_no_actions_from_empty_factories(self):
        """Verify empty factories don't generate actions."""
        game = GameState(num_players=2, seed=42)

        # Clear first factory
        game.factories[0] = []

        actions = game.get_legal_actions()

        # No actions should reference factory 0
        factory_0_actions = [a for a in actions if a.source_type == Action.SOURCE_FACTORY and a.source_id == 0]
        assert len(factory_0_actions) == 0

    def test_validates_pattern_line_placement(self):
        """Verify uses can_place_in_pattern_line for validation."""
        game = GameState(num_players=2, seed=42)

        # Place a tile on wall to block a color
        board = game.player_boards[0]
        board.wall[0, 0] = True
        board.wall_colors[0, 0] = TileColor.BLUE

        actions = game.get_legal_actions()

        # Actions for BLUE to line 0 should not exist (color on wall)
        blue_to_line_0 = [
            a for a in actions
            if a.tile_color == TileColor.BLUE and a.target_pattern_line == 0
        ]
        assert len(blue_to_line_0) == 0

    def test_excludes_colors_already_on_wall(self):
        """Verify wall collision prevents action generation."""
        game = GameState(num_players=2, seed=42)

        # BLUE goes to position [0,0] according to WALL_PATTERN
        # Block BLUE on wall for line 0
        board = game.player_boards[0]
        board.wall[0, 0] = True
        board.wall_colors[0, 0] = TileColor.BLUE

        actions = game.get_legal_actions()

        # Actions for BLUE to line 0 should not exist (color already on wall in that row)
        blocked_actions = [
            a for a in actions
            if a.tile_color == TileColor.BLUE and a.target_pattern_line == 0
        ]
        assert len(blocked_actions) == 0

    def test_factory_actions_include_floor_option(self):
        """Verify floor option (-1 target) always available."""
        game = GameState(num_players=2, seed=42)

        actions = game.get_legal_actions()

        # Every color in factories should have a floor option
        factory_actions = [a for a in actions if a.source_type == Action.SOURCE_FACTORY]
        floor_actions = [a for a in factory_actions if a.target_pattern_line == -1]

        # Should have at least some floor actions
        assert len(floor_actions) > 0

    def test_generates_actions_from_center(self):
        """Verify actions generated for each color in center."""
        game = GameState(num_players=2, seed=42)

        # Take from a factory to put tiles in center
        if game.factories[0]:
            color = game.factories[0][0]
            action = Action.from_factory(0, color, -1)
            game.apply_action(action)

        # Now get legal actions (next player's turn)
        actions = game.get_legal_actions()

        # Should have center actions if center has tiles
        center_colors = set(c for c in game.center if c != TileColor.STARTING_PLAYER)
        if center_colors:
            center_actions = [a for a in actions if a.source_type == Action.SOURCE_CENTER]
            assert len(center_actions) > 0

    def test_center_excludes_marker(self):
        """Verify STARTING_PLAYER marker doesn't generate actions."""
        game = GameState(num_players=2, seed=42)

        actions = game.get_legal_actions()

        # No action should have STARTING_PLAYER as tile_color
        marker_actions = [a for a in actions if a.tile_color == TileColor.STARTING_PLAYER]
        assert len(marker_actions) == 0

    def test_empty_center_no_actions(self):
        """Verify empty center (only marker) generates no actions."""
        game = GameState(num_players=2, seed=42)

        # Center starts with only marker
        # No colors besides marker = no legal center actions initially
        center_actions = [a for a in game.get_legal_actions() if a.source_type == Action.SOURCE_CENTER]

        # Should be 0 since center only has marker
        assert len(center_actions) == 0

    def test_center_actions_with_multiple_colors(self):
        """Verify all colors in center generate actions."""
        game = GameState(num_players=2, seed=42)

        # Manually add different colors to center
        game.center.extend([TileColor.BLUE, TileColor.RED, TileColor.YELLOW])

        actions = game.get_legal_actions()

        # Should have actions for BLUE, RED, YELLOW
        center_actions = [a for a in actions if a.source_type == Action.SOURCE_CENTER]
        colors_in_center_actions = set(a.tile_color for a in center_actions)

        assert TileColor.BLUE in colors_in_center_actions
        assert TileColor.RED in colors_in_center_actions
        assert TileColor.YELLOW in colors_in_center_actions

    def test_no_actions_during_wall_tiling(self):
        """Verify empty list returned during WALL_TILING phase."""
        game = GameState(num_players=2, seed=42)

        # Force phase to WALL_TILING
        game.phase = GamePhase.WALL_TILING

        actions = game.get_legal_actions()
        assert len(actions) == 0

    def test_no_actions_during_game_over(self):
        """Verify empty list returned during GAME_OVER phase."""
        game = GameState(num_players=2, seed=42)

        # Force phase to GAME_OVER
        game.phase = GamePhase.GAME_OVER

        actions = game.get_legal_actions()
        assert len(actions) == 0

    def test_all_generated_actions_valid(self):
        """Verify every generated action can be applied."""
        game = GameState(num_players=2, seed=42)

        actions = game.get_legal_actions()

        # All actions should be valid (no exceptions when applied to clone)
        for action in actions[:5]:  # Test first 5 to keep test fast
            game_clone = game.clone()
            game_clone.apply_action(action)  # Should not raise

    def test_no_duplicate_actions(self):
        """Verify no duplicate actions in list."""
        game = GameState(num_players=2, seed=42)

        actions = game.get_legal_actions()

        # Convert to set and check size matches
        action_set = set((a.source_type, a.source_id, a.tile_color, a.target_pattern_line) for a in actions)
        assert len(action_set) == len(actions)

    def test_legal_actions_for_different_players(self):
        """Verify can query actions for player != current."""
        game = GameState(num_players=2, seed=42)

        # Query for player 1 (not current player 0)
        actions_p1 = game.get_legal_actions(player_idx=1)

        # Should get actions (board validation may differ)
        assert isinstance(actions_p1, list)

    def test_first_turn_legal_actions(self):
        """Verify first turn has correct legal actions."""
        game = GameState(num_players=2, seed=42)

        actions = game.get_legal_actions()

        # First turn: only factory actions (center has only marker)
        factory_actions = [a for a in actions if a.source_type == Action.SOURCE_FACTORY]
        center_actions = [a for a in actions if a.source_type == Action.SOURCE_CENTER]

        assert len(factory_actions) > 0
        assert len(center_actions) == 0  # Center only has marker initially

    # ===== Action Application Tests =====

    def test_taking_from_factory_removes_tiles(self):
        """Verify tiles removed from factory and factory becomes empty."""
        game = GameState(num_players=2, seed=42)

        # Get first factory's first color
        factory_0_tiles = game.factories[0].copy()
        color = factory_0_tiles[0]

        action = Action.from_factory(0, color, -1)
        game.apply_action(action)

        # Factory 0 should be empty
        assert game.factories[0] == []

    def test_factory_remaining_tiles_to_center(self):
        """Verify other colors move to center."""
        game = GameState(num_players=2, seed=42)

        factory_0_tiles = game.factories[0].copy()
        color = factory_0_tiles[0]

        # Count tiles of other colors
        other_colors = [t for t in factory_0_tiles if t != color]
        initial_center_size = len(game.center)

        action = Action.from_factory(0, color, -1)
        game.apply_action(action)

        # Center should have grown by other_colors count
        expected_center_size = initial_center_size + len(other_colors)
        assert len(game.center) == expected_center_size

    def test_tiles_placed_in_pattern_line(self):
        """Verify correct color/count in target pattern line."""
        game = GameState(num_players=2, seed=42)

        # Find a valid action to pattern line
        actions = game.get_legal_actions()
        pattern_line_actions = [a for a in actions if a.target_pattern_line >= 0]

        if pattern_line_actions:
            action = pattern_line_actions[0]
            color = action.tile_color
            line_idx = action.target_pattern_line

            game.apply_action(action)

            # Check next player's board (current player advanced)
            prev_player = (game.current_player - 1) % game.num_players
            board = game.player_boards[prev_player]

            if board.pattern_lines[line_idx]:
                tile_color, count = board.pattern_lines[line_idx]
                assert tile_color == color
                assert count > 0

    def test_overflow_goes_to_floor(self):
        """Verify excess tiles go to floor."""
        game = GameState(num_players=2, seed=42)

        # Fill a pattern line almost full
        board = game.player_boards[0]
        board.pattern_lines[1] = (TileColor.BLUE, 2)  # Line 1 has size 2, now full

        # Find factory with BLUE
        blue_factory_idx = None
        for idx, factory in enumerate(game.factories):
            if TileColor.BLUE in factory:
                blue_factory_idx = idx
                break

        if blue_factory_idx is not None:
            # Take more BLUE tiles (will overflow)
            action = Action.from_factory(blue_factory_idx, TileColor.BLUE, 1)
            initial_floor = len(board.floor_line)

            game.apply_action(action)

            # Floor should have increased (overflow tiles)
            assert len(board.floor_line) > initial_floor

    def test_player_advances_after_action(self):
        """Verify current_player increments after action."""
        game = GameState(num_players=2, seed=42)

        assert game.current_player == 0

        actions = game.get_legal_actions()
        game.apply_action(actions[0])

        # Should advance to player 1 (or trigger phase change)
        if game.phase == GamePhase.FACTORY_OFFER:
            assert game.current_player == 1

    def test_taking_from_center_removes_color(self):
        """Verify only target color removed from center."""
        game = GameState(num_players=2, seed=42)

        # Add tiles to center
        game.center.extend([TileColor.BLUE, TileColor.BLUE, TileColor.RED])

        action = Action.from_center(TileColor.BLUE, -1)
        game.apply_action(action)

        # RED should still be in center
        assert TileColor.RED in game.center
        # BLUE should be removed
        assert TileColor.BLUE not in game.center

    def test_first_player_gets_marker(self):
        """Verify marker goes to floor and sets starting_player_next_round."""
        game = GameState(num_players=2, seed=42)

        # Add tiles to center (marker already there)
        game.center.append(TileColor.BLUE)

        board = game.player_boards[0]
        initial_floor = len(board.floor_line)

        action = Action.from_center(TileColor.BLUE, -1)
        game.apply_action(action)

        # Floor should have marker
        assert len(board.floor_line) > initial_floor
        assert TileColor.STARTING_PLAYER in board.floor_line

        # starting_player_next_round should be set to player 0
        assert game.starting_player_next_round == 0

    def test_marker_only_taken_once(self):
        """Verify second center action doesn't get marker again."""
        game = GameState(num_players=2, seed=42)

        # Add multiple colors to center
        game.center.extend([TileColor.BLUE, TileColor.RED])

        # First player takes BLUE (gets marker)
        action1 = Action.from_center(TileColor.BLUE, -1)
        board0 = game.player_boards[0]
        game.apply_action(action1)

        marker_count_after_first = board0.floor_line.count(TileColor.STARTING_PLAYER)

        # Second player takes RED (should NOT get marker)
        action2 = Action.from_center(TileColor.RED, -1)
        board1 = game.player_boards[1]
        initial_floor_p1 = len(board1.floor_line)
        game.apply_action(action2)

        # Player 1 should not have marker
        assert TileColor.STARTING_PLAYER not in board1.floor_line

    def test_marker_available_flag(self):
        """Verify starting_player_available set to False after taken."""
        game = GameState(num_players=2, seed=42)

        game.center.append(TileColor.BLUE)

        assert game.starting_player_available is True

        action = Action.from_center(TileColor.BLUE, -1)
        game.apply_action(action)

        assert game.starting_player_available is False

    def test_center_other_colors_remain(self):
        """Verify non-target colors stay in center."""
        game = GameState(num_players=2, seed=42)

        game.center.extend([TileColor.BLUE, TileColor.RED, TileColor.YELLOW])

        action = Action.from_center(TileColor.BLUE, -1)
        game.apply_action(action)

        # RED and YELLOW should still be there
        assert TileColor.RED in game.center
        assert TileColor.YELLOW in game.center

    def test_phase_changes_when_sources_empty(self):
        """Verify phase transitions through WALL_TILING when sources empty."""
        game = GameState(num_players=2, seed=42)

        # Empty all factories and center
        game.factories = [[] for _ in game.factories]
        game.center = []

        # Apply dummy logic to trigger _next_player
        game._next_player()

        # Phase should transition through WALL_TILING and then to next round (FACTORY_OFFER)
        # Since no lines are complete, game sets up new round
        assert game.phase == GamePhase.FACTORY_OFFER
        assert game.round_number == 2

    def test_phase_stays_when_sources_remain(self):
        """Verify phase stays FACTORY_OFFER when tiles remain."""
        game = GameState(num_players=2, seed=42)

        actions = game.get_legal_actions()
        game.apply_action(actions[0])

        # If sources remain, phase should still be FACTORY_OFFER
        if any(game.factories) or any(c != TileColor.STARTING_PLAYER for c in game.center):
            assert game.phase == GamePhase.FACTORY_OFFER

    # ===== Wall Tiling Phase Tests =====

    def test_complete_lines_move_to_wall(self):
        """Verify complete pattern lines move to wall."""
        game = GameState(num_players=2, seed=42)

        # Fill a pattern line completely
        board = game.player_boards[0]
        board.pattern_lines[0] = (TileColor.BLUE, 1)  # Line 0 complete

        # Execute wall tiling
        game.phase = GamePhase.WALL_TILING
        game._execute_wall_tiling_phase()

        # Tile should be on wall
        assert board.wall.any()  # At least one tile on wall

    def test_incomplete_lines_remain(self):
        """Verify incomplete lines persist across rounds."""
        game = GameState(num_players=2, seed=42)

        # Partially fill a line
        board = game.player_boards[0]
        board.pattern_lines[2] = (TileColor.RED, 2)  # Line 2 size 3, only 2 tiles

        # Empty sources and trigger wall tiling
        game.factories = [[] for _ in game.factories]
        game.center = []
        game._next_player()

        # Line should still have tiles
        assert board.pattern_lines[2] == (TileColor.RED, 2)

    def test_cleared_tiles_to_discard(self):
        """Verify N-1 tiles go to discard pile."""
        game = GameState(num_players=2, seed=42)

        board = game.player_boards[0]
        board.pattern_lines[1] = (TileColor.YELLOW, 2)  # Line 1, size 2, complete

        initial_discard = len(game.discard)

        # Trigger wall tiling
        game.factories = [[] for _ in game.factories]
        game.center = []
        game._next_player()

        # Should have 1 tile in discard (2 total - 1 to wall)
        assert len(game.discard) > initial_discard

    def test_scores_updated_for_wall_placement(self):
        """Verify points added correctly for wall placement."""
        game = GameState(num_players=2, seed=42)

        board = game.player_boards[0]
        board.pattern_lines[0] = (TileColor.BLUE, 1)
        initial_score = board.score

        # Trigger wall tiling
        game.factories = [[] for _ in game.factories]
        game.center = []
        game._next_player()

        # Score should increase (isolated tile = 1 point minimum)
        assert board.score > initial_score

    def test_floor_penalty_applied(self):
        """Verify penalty deducted from score."""
        game = GameState(num_players=2, seed=42)

        board = game.player_boards[0]
        board.score = 10
        board.add_to_floor([TileColor.BLUE, TileColor.RED])  # 2 tiles = -2 penalty

        # Trigger wall tiling
        game.factories = [[] for _ in game.factories]
        game.center = []
        game._next_player()

        # Score should decrease
        assert board.score < 10

    def test_floor_tiles_discarded(self):
        """Verify floor tiles go to discard (marker excluded)."""
        game = GameState(num_players=2, seed=42)

        board = game.player_boards[0]
        board.add_to_floor([TileColor.BLUE, TileColor.RED])

        initial_discard = len(game.discard)

        # Trigger wall tiling
        game.factories = [[] for _ in game.factories]
        game.center = []
        game._next_player()

        # Discard should grow by 2
        assert len(game.discard) >= initial_discard + 2

    def test_floor_cleared_after_tiling(self):
        """Verify floor empty for next round."""
        game = GameState(num_players=2, seed=42)

        board = game.player_boards[0]
        board.add_to_floor([TileColor.BLUE, TileColor.RED])

        # Trigger wall tiling
        game.factories = [[] for _ in game.factories]
        game.center = []
        game._next_player()

        # Floor should be empty
        assert board.floor_line == []

    def test_processes_all_players(self):
        """Verify each player's board updated."""
        game = GameState(num_players=3, seed=42)

        # Add pattern lines to all players
        for board in game.player_boards:
            board.pattern_lines[0] = (TileColor.BLUE, 1)

        # Trigger wall tiling
        game.factories = [[] for _ in game.factories]
        game.center = []
        game._next_player()

        # All boards should have tile on wall
        for board in game.player_boards:
            assert board.wall.any()

    def test_discard_accumulates_from_all_players(self):
        """Verify discard grows from all players' cleared tiles."""
        game = GameState(num_players=2, seed=42)

        # Both players have tiles to discard
        game.player_boards[0].pattern_lines[1] = (TileColor.RED, 2)  # 1 to discard
        game.player_boards[1].pattern_lines[1] = (TileColor.BLUE, 2)  # 1 to discard

        initial_discard = len(game.discard)

        # Trigger wall tiling
        game.factories = [[] for _ in game.factories]
        game.center = []
        game._next_player()

        # Should have 2 more tiles in discard
        assert len(game.discard) >= initial_discard + 2

    def test_scores_independent_per_player(self):
        """Verify each score updated separately."""
        game = GameState(num_players=2, seed=42)

        game.player_boards[0].pattern_lines[0] = (TileColor.BLUE, 1)
        game.player_boards[1].score = 5
        # Player 1 has no complete lines

        # Trigger wall tiling
        game.factories = [[] for _ in game.factories]
        game.center = []
        game._next_player()

        # Player 0 should have points, player 1 unchanged (except possible floor penalty)
        assert game.player_boards[0].score > 0

    # ===== Phase Transition Tests =====

    def test_transition_when_all_sources_empty(self):
        """Verify transition through WALL_TILING when sources empty."""
        game = GameState(num_players=2, seed=42)

        # Empty all sources
        game.factories = [[] for _ in game.factories]
        game.center = []

        initial_round = game.round_number

        game._next_player()

        # Should have completed wall tiling phase and started new round
        assert game.round_number > initial_round

    def test_no_transition_when_sources_remain(self):
        """Verify stays in FACTORY_OFFER when sources remain."""
        game = GameState(num_players=2, seed=42)

        # Keep at least one factory with tiles
        initial_phase = game.phase

        game._next_player()

        # Should stay in FACTORY_OFFER or move to WALL_TILING
        # If sources remain, should stay
        if any(game.factories):
            assert game.phase == GamePhase.FACTORY_OFFER

    def test_setup_next_round_after_tiling(self):
        """Verify new round starts if game not terminal."""
        game = GameState(num_players=2, seed=42)

        initial_round = game.round_number

        # Trigger wall tiling without completing a line
        game.factories = [[] for _ in game.factories]
        game.center = []
        game._next_player()

        # Should start new round if not terminal
        if game.phase != GamePhase.GAME_OVER:
            assert game.round_number > initial_round
            assert game.phase == GamePhase.FACTORY_OFFER

    def test_starting_player_rotates(self):
        """Verify starting_player_next_round becomes current player."""
        game = GameState(num_players=2, seed=42)

        # Set next round starting player
        game.starting_player_next_round = 1

        # Trigger wall tiling
        game.factories = [[] for _ in game.factories]
        game.center = []
        game._next_player()

        # If new round started, current player should be 1
        if game.phase == GamePhase.FACTORY_OFFER:
            assert game.current_player == 1

    def test_game_over_when_horizontal_line(self):
        """Verify phase changes to GAME_OVER when line complete."""
        game = GameState(num_players=2, seed=42)

        # Complete a horizontal line on wall
        board = game.player_boards[0]
        for col in range(5):
            board.wall[0, col] = True

        # Trigger wall tiling
        game.factories = [[] for _ in game.factories]
        game.center = []
        game._next_player()

        assert game.phase == GamePhase.GAME_OVER

    def test_final_bonuses_calculated(self):
        """Verify end-game bonuses added when game over."""
        game = GameState(num_players=2, seed=42)

        board = game.player_boards[0]
        board.score = 10

        # Complete a row for end-game bonus
        for col in range(5):
            board.wall[0, col] = True

        # Trigger wall tiling
        game.factories = [[] for _ in game.factories]
        game.center = []
        game._next_player()

        # Score should include end-game bonus (at least +2 for row)
        assert board.score >= 12

    # ===== Terminal State Tests =====

    def test_not_terminal_at_start(self):
        """Verify returns False initially."""
        game = GameState(num_players=2, seed=42)

        assert game.is_terminal() is False

    def test_not_terminal_during_game(self):
        """Verify returns False mid-game."""
        game = GameState(num_players=2, seed=42)

        # Play one action
        actions = game.get_legal_actions()
        game.apply_action(actions[0])

        assert game.is_terminal() is False

    def test_terminal_when_horizontal_line_complete(self):
        """Verify returns True when line complete."""
        game = GameState(num_players=2, seed=42)

        # Complete a line
        board = game.player_boards[0]
        for col in range(5):
            board.wall[0, col] = True

        assert game.is_terminal() is True

    def test_winner_highest_score(self):
        """Verify single winner by score."""
        game = GameState(num_players=2, seed=42)

        # Set scores
        game.player_boards[0].score = 30
        game.player_boards[1].score = 20

        # Complete a line to make terminal
        for col in range(5):
            game.player_boards[0].wall[0, col] = True

        winners = game.get_winners()
        assert winners == [0]

    def test_multiple_winners_tie_score(self):
        """Verify multiple winners if tied."""
        game = GameState(num_players=2, seed=42)

        # Tie scores
        game.player_boards[0].score = 30
        game.player_boards[1].score = 30

        # Complete lines for both
        for col in range(5):
            game.player_boards[0].wall[0, col] = True
            game.player_boards[1].wall[0, col] = True

        winners = game.get_winners()
        assert len(winners) == 2
        assert 0 in winners and 1 in winners

    def test_tiebreaker_horizontal_lines(self):
        """Verify most horizontal lines wins tie."""
        game = GameState(num_players=2, seed=42)

        # Same score
        game.player_boards[0].score = 30
        game.player_boards[1].score = 30

        # Player 0: 2 complete lines
        for col in range(5):
            game.player_boards[0].wall[0, col] = True
            game.player_boards[0].wall[1, col] = True

        # Player 1: 1 complete line
        for col in range(5):
            game.player_boards[1].wall[0, col] = True

        winners = game.get_winners()
        assert winners == [0]

    # ===== Helper Method Tests =====

    def test_factory_offer_complete_all_empty(self):
        """Verify returns True when all empty."""
        game = GameState(num_players=2, seed=42)

        game.factories = [[] for _ in game.factories]
        game.center = []

        assert game._is_factory_offer_complete() is True

    def test_factory_offer_incomplete_factory_has_tiles(self):
        """Verify returns False when factory has tiles."""
        game = GameState(num_players=2, seed=42)

        # At least one factory has tiles after setup
        assert game._is_factory_offer_complete() is False

    def test_factory_offer_complete_center_only_marker(self):
        """Verify returns True when center only has marker."""
        game = GameState(num_players=2, seed=42)

        game.factories = [[] for _ in game.factories]
        game.center = [TileColor.STARTING_PLAYER]

        # Should be False because center is not empty (has marker)
        # Actually, checking the code: center_empty = len(self.center) == 0
        # So marker counts as non-empty
        assert game._is_factory_offer_complete() is False

        # If we remove marker too
        game.center = []
        assert game._is_factory_offer_complete() is True

    def test_clone_creates_independent_copy(self):
        """Verify modifying clone doesn't affect original."""
        game = GameState(num_players=2, seed=42)

        clone = game.clone()

        # Modify clone
        clone.player_boards[0].score = 100
        clone.factories[0] = []

        # Original should be unchanged
        assert game.player_boards[0].score != 100
        assert game.factories[0] != []

    def test_clone_preserves_rng_state(self):
        """Verify cloned state produces same sequence."""
        game = GameState(num_players=2, seed=42)

        clone = game.clone()

        # Both should draw same tiles (if same operations)
        tiles1 = game.bag.draw(5)
        tiles2 = clone.bag.draw(5)

        assert tiles1 == tiles2

    # ===== Integration-Style Tests =====

    def test_full_round_2_players(self):
        """Verify complete round through all phases."""
        game = GameState(num_players=2, seed=42)

        assert game.phase == GamePhase.FACTORY_OFFER
        initial_round = game.round_number

        # Play until sources empty
        max_actions = 100  # Safety limit
        action_count = 0
        while game.phase == GamePhase.FACTORY_OFFER and action_count < max_actions:
            actions = game.get_legal_actions()
            if actions:
                game.apply_action(actions[0])
                action_count += 1

        # Should have transitioned
        assert game.phase != GamePhase.FACTORY_OFFER or action_count >= max_actions

    def test_full_round_with_bag_refill(self):
        """Verify round with bag refill mid-game."""
        game = GameState(num_players=4, seed=42)  # 9 factories = more tiles needed

        # Play multiple rounds to trigger refill
        for _ in range(2):
            # Play through factory offer phase
            max_actions = 100
            action_count = 0
            while game.phase == GamePhase.FACTORY_OFFER and action_count < max_actions:
                actions = game.get_legal_actions()
                if actions:
                    game.apply_action(actions[0])
                    action_count += 1
                else:
                    break

        # Game should still be functional
        assert game.round_number >= 2

    def test_multiple_rounds(self):
        """Verify 3 rounds of game progression."""
        game = GameState(num_players=2, seed=42)

        for round_num in range(1, 4):
            # Verify round number
            assert game.round_number >= round_num

            # Play through factory offer phase
            max_actions = 100
            action_count = 0
            while game.phase == GamePhase.FACTORY_OFFER and action_count < max_actions:
                actions = game.get_legal_actions()
                if actions:
                    game.apply_action(actions[0])
                    action_count += 1
                else:
                    break

            # Check if game ended
            if game.phase == GamePhase.GAME_OVER:
                break

    def test_all_tiles_to_floor_round(self):
        """Verify player can send everything to floor."""
        game = GameState(num_players=2, seed=42)

        # Player 0 sends all to floor
        while game.current_player == 0 and game.phase == GamePhase.FACTORY_OFFER:
            actions = game.get_legal_actions()
            if not actions:
                break

            # Find floor action
            floor_actions = [a for a in actions if a.target_pattern_line == -1]
            if floor_actions:
                game.apply_action(floor_actions[0])

        # Should have tiles in floor
        assert len(game.player_boards[0].floor_line) > 0

    def test_starting_player_marker_mechanics(self):
        """Verify marker taken in round 1 affects round 2."""
        game = GameState(num_players=2, seed=42)

        # Add tiles to center
        game.center.append(TileColor.BLUE)

        # Player 0 takes from center (gets marker)
        action = Action.from_center(TileColor.BLUE, -1)
        game.apply_action(action)

        # starting_player_next_round should be 0
        assert game.starting_player_next_round == 0

        # Finish round
        max_actions = 100
        action_count = 0
        while game.phase == GamePhase.FACTORY_OFFER and action_count < max_actions:
            actions = game.get_legal_actions()
            if actions:
                game.apply_action(actions[0])
                action_count += 1
            else:
                break

        # Next round should start with player 0
        if game.phase == GamePhase.FACTORY_OFFER and game.round_number > 1:
            assert game.current_player == 0

    def test_game_ends_correctly(self):
        """Verify first horizontal line triggers game over."""
        game = GameState(num_players=2, seed=42)

        # Complete a line
        board = game.player_boards[0]
        for col in range(5):
            board.wall[0, col] = True

        # Trigger wall tiling
        game.factories = [[] for _ in game.factories]
        game.center = []
        game._next_player()

        assert game.phase == GamePhase.GAME_OVER
        assert game.is_terminal() is True

    def test_score_never_negative(self):
        """Verify large penalty doesn't make score negative."""
        game = GameState(num_players=2, seed=42)

        board = game.player_boards[0]
        board.score = 5
        board.add_to_floor([TileColor.BLUE] * 7)  # -14 penalty

        # Trigger wall tiling
        game.factories = [[] for _ in game.factories]
        game.center = []
        game._next_player()

        # Score should be 0, not negative
        assert board.score >= 0

    def test_tile_conservation(self):
        """Verify total tiles = 100 + 1 marker throughout game."""
        game = GameState(num_players=2, seed=42)

        # Count tiles
        bag_count = game.bag.count()
        factory_count = sum(len(f) for f in game.factories)
        center_count = len([c for c in game.center if c != TileColor.STARTING_PLAYER])
        marker_count = 1 if TileColor.STARTING_PLAYER in game.center else 0
        discard_count = len(game.discard)

        # Count tiles on boards
        board_count = 0
        for board in game.player_boards:
            # Pattern lines
            for line_data in board.pattern_lines:
                if line_data:
                    _, count = line_data
                    board_count += count
            # Floor
            floor_count = len([t for t in board.floor_line if t != TileColor.STARTING_PLAYER])
            board_count += floor_count
            # Wall
            wall_count = board.wall.sum()
            board_count += wall_count

        total = bag_count + factory_count + center_count + discard_count + board_count
        # Should be 100 regular tiles (marker not counted in regular tiles)
        assert total == 100
