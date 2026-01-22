"""Tests for Action class."""

import pytest
from azul.game.action import Action, ActionRegistry
from azul.game.tile import TileColor


class TestAction:
    """Tests for Action class."""

    # ===== Action Creation Tests =====

    def test_from_factory_creates_correct_action(self):
        """Verify factory action is created correctly via from_factory()."""
        action = Action.from_factory(factory_id=3, tile_color=TileColor.BLUE, target_line=2)

        assert action.source_type == Action.SOURCE_FACTORY
        assert action.source_id == 3
        assert action.tile_color == TileColor.BLUE
        assert action.target_pattern_line == 2

    def test_from_center_creates_correct_action(self):
        """Verify center action is created correctly via from_center()."""
        action = Action.from_center(tile_color=TileColor.RED, target_line=4)

        assert action.source_type == Action.SOURCE_CENTER
        assert action.source_id == -1
        assert action.tile_color == TileColor.RED
        assert action.target_pattern_line == 4

    def test_direct_constructor_works(self):
        """Verify direct constructor instantiation works correctly."""
        action = Action(
            source_id=5,
            tile_color=TileColor.YELLOW,
            target_pattern_line=1
        )

        assert action.source_type == Action.SOURCE_FACTORY
        assert action.source_id == 5
        assert action.tile_color == TileColor.YELLOW
        assert action.target_pattern_line == 1

    def test_source_type_derived_from_source_id(self):
        """Verify source_type is correctly derived from source_id."""
        # Factory actions (source_id >= 0)
        for factory_id in [0, 1, 5, 8]:
            action = Action(factory_id, TileColor.BLUE, 0)
            assert action.source_type == Action.SOURCE_FACTORY

        # Center action (source_id == -1)
        action = Action(-1, TileColor.BLUE, 0)
        assert action.source_type == Action.SOURCE_CENTER

    def test_floor_target_action(self):
        """Verify action with floor target (-1) is created correctly."""
        action = Action.from_factory(factory_id=0, tile_color=TileColor.BLACK, target_line=-1)

        assert action.source_type == Action.SOURCE_FACTORY
        assert action.source_id == 0
        assert action.tile_color == TileColor.BLACK
        assert action.target_pattern_line == -1

    # ===== Equality and Hashing Tests =====

    def test_identical_actions_are_equal(self):
        """Verify two identical actions are equal."""
        action1 = Action.from_factory(factory_id=2, tile_color=TileColor.BLUE, target_line=3)
        action2 = Action.from_factory(factory_id=2, tile_color=TileColor.BLUE, target_line=3)

        assert action1 == action2

    def test_different_actions_not_equal(self):
        """Verify different actions are not equal."""
        action1 = Action.from_factory(factory_id=2, tile_color=TileColor.BLUE, target_line=3)
        action2 = Action.from_factory(factory_id=3, tile_color=TileColor.BLUE, target_line=3)
        action3 = Action.from_factory(factory_id=2, tile_color=TileColor.RED, target_line=3)
        action4 = Action.from_factory(factory_id=2, tile_color=TileColor.BLUE, target_line=2)
        action5 = Action.from_center(tile_color=TileColor.BLUE, target_line=3)

        assert action1 != action2  # Different factory
        assert action1 != action3  # Different color
        assert action1 != action4  # Different target line
        assert action1 != action5  # Different source type

    def test_action_not_equal_to_non_action(self):
        """Verify Action is not equal to non-Action objects."""
        action = Action.from_factory(factory_id=0, tile_color=TileColor.BLUE, target_line=0)

        assert action != "string"
        assert action != 42
        assert action is not None
        assert action != {"dict": "value"}

    def test_actions_usable_in_sets(self):
        """Verify actions can be used in sets (hashing works)."""
        action1 = Action.from_factory(factory_id=1, tile_color=TileColor.BLUE, target_line=2)
        action2 = Action.from_factory(factory_id=2, tile_color=TileColor.RED, target_line=3)
        action3 = Action.from_factory(factory_id=1, tile_color=TileColor.BLUE, target_line=2)  # Duplicate of action1

        action_set = {action1, action2, action3}

        # Set should deduplicate action1 and action3
        assert len(action_set) == 2
        assert action1 in action_set
        assert action2 in action_set
        assert action3 in action_set

    def test_actions_usable_as_dict_keys(self):
        """Verify actions can be used as dict keys."""
        action1 = Action.from_factory(factory_id=0, tile_color=TileColor.BLUE, target_line=0)
        action2 = Action.from_center(tile_color=TileColor.RED, target_line=4)
        action3 = Action.from_factory(factory_id=3, tile_color=TileColor.YELLOW, target_line=-1)

        action_dict = {
            action1: "first_action",
            action2: "second_action",
            action3: "third_action"
        }

        assert action_dict[action1] == "first_action"
        assert action_dict[action2] == "second_action"
        assert action_dict[action3] == "third_action"
        assert len(action_dict) == 3

    # ===== String Representation Tests =====

    def test_str_factory_action_to_pattern_line(self):
        """Test __str__() for factory action to pattern line."""
        action = Action.from_factory(factory_id=3, tile_color=TileColor.BLUE, target_line=2)
        result = str(action)

        assert "Take" in result
        assert "B" in result or "BLUE" in result.upper()
        assert "factory 3" in result
        assert "line 2" in result

    def test_str_center_action_to_pattern_line(self):
        """Test __str__() for center action to pattern line."""
        action = Action.from_center(tile_color=TileColor.RED, target_line=4)
        result = str(action)

        assert "Take" in result
        assert "R" in result or "RED" in result.upper()
        assert "center" in result
        assert "line 4" in result

    def test_str_factory_action_to_floor(self):
        """Test __str__() for factory action to floor."""
        action = Action.from_factory(factory_id=1, tile_color=TileColor.YELLOW, target_line=-1)
        result = str(action)

        assert "Take" in result
        assert "Y" in result or "YELLOW" in result.upper()
        assert "factory 1" in result
        assert "floor" in result

    def test_str_center_action_to_floor(self):
        """Test __str__() for center action to floor."""
        action = Action.from_center(tile_color=TileColor.BLACK, target_line=-1)
        result = str(action)

        assert "Take" in result
        assert "K" in result or "BLACK" in result.upper()
        assert "center" in result
        assert "floor" in result

    @pytest.mark.parametrize("factory_id,tile_color,target_line", [
        (0, TileColor.BLUE, 0),
        (8, TileColor.RED, 4),
        (4, TileColor.YELLOW, 2),
        (2, TileColor.WHITE, -1),
    ])
    def test_str_various_factory_actions(self, factory_id, tile_color, target_line):
        """Test __str__() for various factory actions."""
        action = Action.from_factory(factory_id=factory_id, tile_color=tile_color, target_line=target_line)
        result = str(action)

        assert "Take" in result
        assert f"factory {factory_id}" in result
        if target_line >= 0:
            assert f"line {target_line}" in result
        else:
            assert "floor" in result

    def test_repr_format(self):
        """Test __repr__() produces developer-friendly output."""
        action = Action.from_factory(factory_id=5, tile_color=TileColor.RED, target_line=3)
        result = repr(action)

        assert "Action(" in result
        assert "source_type=" in result
        assert "'factory'" in result
        assert "source_id=" in result
        assert "5" in result
        assert "tile_color=" in result
        assert "target_pattern_line=" in result
        assert "3" in result

    # ===== Index Encoding/Decoding Tests =====

    def test_to_index_produces_unique_indices(self):
        """Verify different actions produce different indices."""
        action1 = Action.from_factory(factory_id=0, tile_color=TileColor.BLUE, target_line=0)
        action2 = Action.from_factory(factory_id=1, tile_color=TileColor.BLUE, target_line=0)
        action3 = Action.from_factory(factory_id=0, tile_color=TileColor.RED, target_line=0)
        action4 = Action.from_factory(factory_id=0, tile_color=TileColor.BLUE, target_line=1)
        action5 = Action.from_center(tile_color=TileColor.BLUE, target_line=0)

        indices = [
            action1.to_index(9),
            action2.to_index(9),
            action3.to_index(9),
            action4.to_index(9),
            action5.to_index(9)
        ]

        # All indices should be unique
        assert len(set(indices)) == 5

    def test_from_index_reconstructs_action(self):
        """Verify from_index correctly reconstructs specific action."""
        # Index 0 should be: center, first color (BLUE), pattern line 0
        action = Action.from_index(0, num_factories=9)

        assert action.source_type == Action.SOURCE_CENTER
        assert action.source_id == -1
        assert action.tile_color == TileColor.BLUE
        assert action.target_pattern_line == 0

    @pytest.mark.parametrize("factory_id,tile_color,target_line,num_factories", [
        (0, TileColor.BLUE, 0, 5),
        (4, TileColor.RED, 3, 5),
        (2, TileColor.YELLOW, -1, 7),
        (6, TileColor.BLACK, 4, 7),
        (8, TileColor.WHITE, 2, 9),
        (3, TileColor.BLUE, -1, 9),
    ])
    def test_round_trip_conversion(self, factory_id, tile_color, target_line, num_factories):
        """Verify round-trip conversion (to_index → from_index) preserves action."""
        original = Action.from_factory(factory_id=factory_id, tile_color=tile_color, target_line=target_line)
        index = original.to_index(num_factories)
        reconstructed = Action.from_index(index, num_factories)

        assert reconstructed == original
        assert reconstructed.source_type == original.source_type
        assert reconstructed.source_id == original.source_id
        assert reconstructed.tile_color == original.tile_color
        assert reconstructed.target_pattern_line == original.target_pattern_line

    def test_center_action_round_trip(self):
        """Verify center actions preserve through round-trip conversion."""
        original = Action.from_center(tile_color=TileColor.YELLOW, target_line=2)
        index = original.to_index(num_factories=9)
        reconstructed = Action.from_index(index, num_factories=9)

        assert reconstructed == original
        assert reconstructed.source_type == Action.SOURCE_CENTER
        assert reconstructed.source_id == -1
        assert reconstructed.tile_color == TileColor.YELLOW
        assert reconstructed.target_pattern_line == 2

    def test_action_space_size_2_players(self):
        """Verify action space size for 2 players (5 factories)."""
        # 2 players: 5 factories
        # (5 factories + 1 center) * 5 colors * 6 targets = 180
        size = Action.get_action_space_size(num_factories=5)
        assert size == 180

    def test_action_space_size_3_players(self):
        """Verify action space size for 3 players (7 factories)."""
        # 3 players: 7 factories
        # (7 factories + 1 center) * 5 colors * 6 targets = 240
        size = Action.get_action_space_size(num_factories=7)
        assert size == 240

    def test_action_space_size_4_players(self):
        """Verify action space size for 4 players (9 factories)."""
        # 4 players: 9 factories
        # (9 factories + 1 center) * 5 colors * 6 targets = 300
        size = Action.get_action_space_size(num_factories=9)
        assert size == 300

    def test_no_index_collisions_5_factories(self):
        """Verify no index collisions with 5 factories (2 players)."""
        num_factories = 5
        indices_seen = set()

        # Generate all possible actions
        for source_id in range(num_factories):
            for color in TileColor.get_tile_colors():
                for target_line in list(range(5)) + [-1]:
                    action = Action.from_factory(factory_id=source_id, tile_color=color, target_line=target_line)
                    index = action.to_index(num_factories)

                    # Check for collision
                    assert index not in indices_seen, f"Index collision at {index}"
                    indices_seen.add(index)

        # Check center actions
        for color in TileColor.get_tile_colors():
            for target_line in list(range(5)) + [-1]:
                action = Action.from_center(tile_color=color, target_line=target_line)
                index = action.to_index(num_factories)

                assert index not in indices_seen, f"Index collision at {index}"
                indices_seen.add(index)

        # Total unique indices should equal action space size
        assert len(indices_seen) == Action.get_action_space_size(num_factories)

    def test_no_index_collisions_9_factories(self):
        """Verify no index collisions with 9 factories (4 players)."""
        num_factories = 9
        indices_seen = set()

        # Generate all possible actions
        for source_id in range(num_factories):
            for color in TileColor.get_tile_colors():
                for target_line in list(range(5)) + [-1]:
                    action = Action.from_factory(factory_id=source_id, tile_color=color, target_line=target_line)
                    index = action.to_index(num_factories)

                    assert index not in indices_seen, f"Index collision at {index}"
                    indices_seen.add(index)

        # Check center actions
        for color in TileColor.get_tile_colors():
            for target_line in list(range(5)) + [-1]:
                action = Action.from_center(tile_color=color, target_line=target_line)
                index = action.to_index(num_factories)

                assert index not in indices_seen, f"Index collision at {index}"
                indices_seen.add(index)

        assert len(indices_seen) == Action.get_action_space_size(num_factories)

    # ===== Edge Cases =====

    def test_floor_target_encoding(self):
        """Verify target_line=-1 (floor) encodes to target_idx=5."""
        action = Action.from_factory(factory_id=0, tile_color=TileColor.BLUE, target_line=-1)
        index = action.to_index(num_factories=9)

        # Decode and verify
        reconstructed = Action.from_index(index, num_factories=9)
        assert reconstructed.target_pattern_line == -1

    @pytest.mark.parametrize("tile_color", [
        TileColor.BLUE,
        TileColor.YELLOW,
        TileColor.RED,
        TileColor.BLACK,
        TileColor.WHITE,
    ])
    def test_all_colors_encode_correctly(self, tile_color):
        """Verify all 5 colors encode and decode correctly."""
        action = Action.from_factory(factory_id=0, tile_color=tile_color, target_line=0)
        index = action.to_index(num_factories=9)
        reconstructed = Action.from_index(index, num_factories=9)

        assert reconstructed.tile_color == tile_color

    def test_factory_zero_encoding(self):
        """Verify factory 0 encodes and decodes correctly."""
        action = Action.from_factory(factory_id=0, tile_color=TileColor.BLUE, target_line=0)
        index = action.to_index(num_factories=9)
        reconstructed = Action.from_index(index, num_factories=9)

        assert reconstructed.source_type == Action.SOURCE_FACTORY
        assert reconstructed.source_id == 0

    def test_last_factory_encoding(self):
        """Verify last factory (8 for 4-player) encodes correctly."""
        action = Action.from_factory(factory_id=8, tile_color=TileColor.WHITE, target_line=4)
        index = action.to_index(num_factories=9)
        reconstructed = Action.from_index(index, num_factories=9)

        assert reconstructed.source_type == Action.SOURCE_FACTORY
        assert reconstructed.source_id == 8

    def test_center_source_encoding(self):
        """Verify center source encodes correctly (center-first ordering)."""
        num_factories = 9
        action = Action.from_center(tile_color=TileColor.RED, target_line=3)
        index = action.to_index(num_factories)

        # Center actions should be in indices 0-29
        assert 0 <= index < 30

        # Verify by reconstruction
        reconstructed = Action.from_index(index, num_factories)

        assert reconstructed.source_type == Action.SOURCE_CENTER
        assert reconstructed.source_id == -1

    @pytest.mark.parametrize("target_line", [0, 1, 2, 3, 4])
    def test_all_pattern_lines_encode_decode(self, target_line):
        """Verify all pattern lines (0-4) encode and decode correctly."""
        action = Action.from_factory(factory_id=0, tile_color=TileColor.BLUE, target_line=target_line)
        index = action.to_index(num_factories=9)
        reconstructed = Action.from_index(index, num_factories=9)

        assert reconstructed.target_pattern_line == target_line

    def test_comprehensive_action_coverage(self):
        """Systematically verify all possible indices decode to valid actions."""
        num_factories = 7

        for index in range(Action.get_action_space_size(num_factories)):
            action = Action.from_index(index, num_factories)

            # Verify action is valid
            assert action.source_type in [Action.SOURCE_FACTORY, Action.SOURCE_CENTER]

            if action.source_type == Action.SOURCE_FACTORY:
                assert 0 <= action.source_id < num_factories
            else:
                assert action.source_id == -1

            assert action.tile_color in TileColor.get_tile_colors()
            assert action.target_pattern_line in list(range(5)) + [-1]

            # Verify round-trip
            reconstructed_index = action.to_index(num_factories)
            assert reconstructed_index == index

    def test_indices_within_bounds(self):
        """Verify all generated indices are within action space bounds."""
        num_factories = 9
        action_space_size = Action.get_action_space_size(num_factories)

        # Test factory actions
        for factory_id in range(num_factories):
            for color in TileColor.get_tile_colors():
                for target_line in list(range(5)) + [-1]:
                    action = Action.from_factory(factory_id=factory_id, tile_color=color, target_line=target_line)
                    index = action.to_index(num_factories)

                    assert 0 <= index < action_space_size

        # Test center actions
        for color in TileColor.get_tile_colors():
            for target_line in list(range(5)) + [-1]:
                action = Action.from_center(tile_color=color, target_line=target_line)
                index = action.to_index(num_factories)

                assert 0 <= index < action_space_size


class TestActionRegistry:
    """Tests for ActionRegistry class."""

    # ===== Action Count Tests =====

    def test_registry_generates_correct_count_5_factories(self):
        """Verify ActionRegistry generates 180 actions for 5 factories (2 players)."""
        actions = ActionRegistry.get_all_actions(5)
        assert len(actions) == 180  # (5 + 1) * 5 * 6

    def test_registry_generates_correct_count_7_factories(self):
        """Verify ActionRegistry generates 240 actions for 7 factories (3 players)."""
        actions = ActionRegistry.get_all_actions(7)
        assert len(actions) == 240  # (7 + 1) * 5 * 6

    def test_registry_generates_correct_count_9_factories(self):
        """Verify ActionRegistry generates 300 actions for 9 factories (4 players)."""
        actions = ActionRegistry.get_all_actions(9)
        assert len(actions) == 300  # (9 + 1) * 5 * 6

    # ===== Center-First Ordering Tests =====

    def test_registry_center_first_ordering(self):
        """Verify IDs 0-29 are all center actions, then factory actions follow."""
        actions = ActionRegistry.get_all_actions(9)

        # First 30 actions (IDs 0-29) should all be center (source_id=-1)
        for i in range(30):
            assert actions[i].source_id == -1, f"Action at index {i} should be center"

        # Next 30 actions (IDs 30-59) should all be factory 0
        for i in range(30, 60):
            assert actions[i].source_id == 0, f"Action at index {i} should be factory 0"

        # Next 30 actions (IDs 60-89) should all be factory 1
        for i in range(60, 90):
            assert actions[i].source_id == 1, f"Action at index {i} should be factory 1"

    def test_registry_center_actions_first(self):
        """Verify center actions come before any factory actions."""
        actions = ActionRegistry.get_all_actions(9)

        # Find first center and first factory action indices
        first_center_idx = None
        first_factory_idx = None

        for i, action in enumerate(actions):
            if action.source_id == -1 and first_center_idx is None:
                first_center_idx = i
            if action.source_id >= 0 and first_factory_idx is None:
                first_factory_idx = i
            if first_center_idx is not None and first_factory_idx is not None:
                break

        assert first_center_idx is not None, "No center actions found"
        assert first_factory_idx is not None, "No factory actions found"
        assert first_center_idx < first_factory_idx, "Center actions should come before factory actions"

    # ===== No Duplicates Tests =====

    def test_registry_no_duplicate_actions(self):
        """Verify each (source_id, color, target_line) appears exactly once."""
        actions = ActionRegistry.get_all_actions(9)

        # Use set to detect duplicates
        action_set = set(actions)

        assert len(action_set) == len(actions), "Found duplicate actions in registry"
        assert len(action_set) == 300, "Should have exactly 300 unique actions"

    def test_registry_all_actions_unique(self):
        """Verify all generated actions are unique across different num_factories."""
        for num_factories in [5, 7, 9]:
            actions = ActionRegistry.get_all_actions(num_factories)
            action_set = set(actions)

            expected_count = (num_factories + 1) * 5 * 6
            assert len(action_set) == expected_count
            assert len(actions) == len(action_set)

    # ===== Bidirectional Lookup Tests =====

    def test_registry_bidirectional_lookup(self):
        """Verify action → ID → action round-trip works."""
        actions = ActionRegistry.get_all_actions(9)

        for expected_id, action in enumerate(actions):
            # Get ID from action
            action_id = ActionRegistry.get_reverse_dict(9)[action]
            assert action_id == expected_id

            # Get action from ID
            retrieved_action = ActionRegistry.get_action_dict(9)[action_id]
            assert retrieved_action == action

    def test_action_dict_contains_all_indices(self):
        """Verify action_dict has entries for all valid indices."""
        num_factories = 9
        action_dict = ActionRegistry.get_action_dict(num_factories)

        expected_size = Action.get_action_space_size(num_factories)
        assert len(action_dict) == expected_size

        # Check all indices from 0 to size-1 are present
        for i in range(expected_size):
            assert i in action_dict

    def test_reverse_dict_contains_all_actions(self):
        """Verify reverse_dict has entries for all actions."""
        num_factories = 9
        reverse_dict = ActionRegistry.get_reverse_dict(num_factories)

        expected_size = Action.get_action_space_size(num_factories)
        assert len(reverse_dict) == expected_size

    # ===== Caching Tests =====

    def test_registry_caching(self):
        """Verify multiple calls return same cached objects."""
        # First call
        actions1 = ActionRegistry.get_all_actions(9)
        action_dict1 = ActionRegistry.get_action_dict(9)
        reverse_dict1 = ActionRegistry.get_reverse_dict(9)

        # Second call
        actions2 = ActionRegistry.get_all_actions(9)
        action_dict2 = ActionRegistry.get_action_dict(9)
        reverse_dict2 = ActionRegistry.get_reverse_dict(9)

        # Should return same cached objects
        assert actions1 is actions2
        assert action_dict1 is action_dict2
        assert reverse_dict1 is reverse_dict2

    def test_registry_caches_per_num_factories(self):
        """Verify separate caches for different num_factories values."""
        actions_5 = ActionRegistry.get_all_actions(5)
        actions_7 = ActionRegistry.get_all_actions(7)
        actions_9 = ActionRegistry.get_all_actions(9)

        # Different num_factories should have different caches
        assert actions_5 is not actions_7
        assert actions_7 is not actions_9
        assert actions_5 is not actions_9

        # But same num_factories should return cached
        assert actions_9 is ActionRegistry.get_all_actions(9)

    # ===== Integration with Action Methods Tests =====

    def test_to_index_uses_registry(self):
        """Verify Action.to_index() correctly uses ActionRegistry."""
        action = Action.from_center(TileColor.BLUE, 0)
        index = action.to_index(9)

        # Center actions should have indices 0-29
        assert 0 <= index < 30

    def test_from_index_uses_registry(self):
        """Verify Action.from_index() correctly uses ActionRegistry."""
        # Index 0 should be first center action
        action = Action.from_index(0, 9)

        assert action.source_id == -1
        assert action.tile_color == TileColor.BLUE
        assert action.target_pattern_line == 0

    def test_registry_matches_to_index_from_index(self):
        """Verify registry ordering matches to_index/from_index behavior."""
        actions = ActionRegistry.get_all_actions(9)

        for expected_id, action in enumerate(actions):
            # to_index should return the same ID
            actual_id = action.to_index(9)
            assert actual_id == expected_id

            # from_index should return the same action
            retrieved_action = Action.from_index(expected_id, 9)
            assert retrieved_action == action

    # ===== Complete Coverage Tests =====

    def test_registry_covers_all_sources(self):
        """Verify registry includes actions from all sources."""
        num_factories = 9
        actions = ActionRegistry.get_all_actions(num_factories)

        # Extract unique source_ids
        source_ids = {action.source_id for action in actions}

        # Should have center (-1) and all factories (0 to 8)
        expected_sources = {-1} | set(range(num_factories))
        assert source_ids == expected_sources

    def test_registry_covers_all_colors(self):
        """Verify registry includes actions for all tile colors."""
        actions = ActionRegistry.get_all_actions(9)

        # Extract unique colors
        colors = {action.tile_color for action in actions}

        # Should have all 5 tile colors
        expected_colors = set(TileColor.get_tile_colors())
        assert colors == expected_colors

    def test_registry_covers_all_targets(self):
        """Verify registry includes actions for all target lines."""
        actions = ActionRegistry.get_all_actions(9)

        # Extract unique target_pattern_lines
        targets = {action.target_pattern_line for action in actions}

        # Should have pattern lines 0-4 and floor (-1)
        expected_targets = {0, 1, 2, 3, 4, -1}
        assert targets == expected_targets

    def test_registry_specific_action_lookup(self):
        """Verify specific actions can be looked up correctly."""
        # Create a specific action
        action = Action.from_factory(3, TileColor.RED, 2)

        # Get its ID
        reverse_dict = ActionRegistry.get_reverse_dict(9)
        action_id = reverse_dict[action]

        # Look it back up
        action_dict = ActionRegistry.get_action_dict(9)
        retrieved_action = action_dict[action_id]

        assert retrieved_action == action
        assert retrieved_action.source_id == 3
        assert retrieved_action.tile_color == TileColor.RED
        assert retrieved_action.target_pattern_line == 2
