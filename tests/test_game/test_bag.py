"""Tests for TileBag tile management."""

import pytest
from collections import Counter
from azul.game.bag import TileBag
from azul.game.tile import TileColor
from azul.game.constants import TILES_PER_COLOR


class TestTileBag:
    """Tests for TileBag tile management."""

    # ===== Initialization Tests =====

    def test_new_bag_contains_100_tiles(self):
        """Verify new bag contains exactly 100 tiles."""
        bag = TileBag()
        assert len(bag) == 100
        assert bag.count() == 100

    def test_new_bag_has_20_tiles_per_color(self):
        """Verify new bag has 20 tiles of each of the 5 colors."""
        bag = TileBag()
        color_counts = Counter(bag.tiles)

        # Check each regular color has exactly 20 tiles
        for color in TileColor.get_tile_colors():
            assert color_counts[color] == TILES_PER_COLOR, f"{color} should have {TILES_PER_COLOR} tiles"

        # Verify STARTING_PLAYER marker is not in bag
        assert TileColor.STARTING_PLAYER not in color_counts

    def test_seeded_bag_reproducible_order(self):
        """Verify same seed produces same tile order."""
        bag1 = TileBag(seed=42)
        bag2 = TileBag(seed=42)

        # Same seed should produce identical tile order
        assert bag1.tiles == bag2.tiles

    def test_different_seeds_different_orders(self):
        """Verify different seeds produce different tile orders."""
        bag1 = TileBag(seed=42)
        bag2 = TileBag(seed=123)

        # Different seeds should produce different orders
        # (extremely unlikely to be same with 100 tiles)
        assert bag1.tiles != bag2.tiles

    # ===== Drawing Tiles Tests =====

    def test_draw_exact_count_when_available(self):
        """Verify draw returns exactly n tiles when n tiles available."""
        bag = TileBag()
        drawn = bag.draw(10)

        assert len(drawn) == 10
        assert bag.count() == 90

        # All drawn tiles should be valid colors
        for tile in drawn:
            assert tile in TileColor.get_tile_colors()

    def test_draw_fewer_than_available(self):
        """Verify draw returns all remaining tiles when requesting more than available."""
        bag = TileBag()
        drawn = bag.draw(110)

        # Should return all 100 tiles, not 110
        assert len(drawn) == 100
        assert bag.is_empty()
        assert bag.count() == 0

    def test_draw_from_empty_bag(self):
        """Verify draw from empty bag returns empty list."""
        bag = TileBag()
        bag.draw(100)  # Empty the bag

        assert bag.is_empty()

        # Drawing from empty bag should return empty list
        drawn = bag.draw(5)
        assert drawn == []
        assert len(drawn) == 0

    def test_multiple_draws_empty_bag(self):
        """Verify multiple progressive draws eventually empty the bag."""
        bag = TileBag()

        # Draw in chunks
        drawn1 = bag.draw(30)
        assert len(drawn1) == 30
        assert bag.count() == 70

        drawn2 = bag.draw(30)
        assert len(drawn2) == 30
        assert bag.count() == 40

        drawn3 = bag.draw(30)
        assert len(drawn3) == 30
        assert bag.count() == 10

        drawn4 = bag.draw(20)
        # Only 10 tiles left, so should return 10 not 20
        assert len(drawn4) == 10
        assert bag.is_empty()
        assert bag.count() == 0

    def test_draw_all_100_tiles_empties_bag(self):
        """Verify drawing all 100 tiles results in empty bag."""
        bag = TileBag()
        drawn = bag.draw(100)

        assert len(drawn) == 100
        assert bag.is_empty()
        assert bag.count() == 0
        assert len(bag) == 0

    # ===== Refilling from Discard Tests =====

    def test_refill_adds_all_discard_tiles(self):
        """Verify refill adds all discard tiles to bag."""
        bag = TileBag()

        # Draw some tiles to create a discard pile
        discard = bag.draw(30)
        assert bag.count() == 70

        # Refill from discard
        bag.refill_from_discard(discard)
        assert bag.count() == 100

    def test_refill_shuffles_bag(self):
        """Verify bag is shuffled after refill."""
        # Use seeded bag for reproducibility
        bag = TileBag(seed=42)
        original_order = bag.tiles.copy()

        # Draw some tiles
        discard = bag.draw(30)
        remaining_before_refill = bag.tiles.copy()

        # Refill should shuffle
        bag.refill_from_discard(discard)

        # Order should change after refill (extremely unlikely to be same)
        assert bag.tiles != original_order
        # But all tiles should be present (just reordered)
        assert Counter(bag.tiles) == Counter(original_order)

    def test_refill_empty_bag(self):
        """Verify refill works when bag is completely empty."""
        bag = TileBag()

        # Empty the bag
        discard = bag.draw(100)
        assert bag.is_empty()

        # Refill empty bag
        bag.refill_from_discard(discard)
        assert bag.count() == 100
        assert not bag.is_empty()

    def test_refill_partial_bag(self):
        """Verify refill works when bag has tiles remaining."""
        bag = TileBag()

        # Draw only some tiles
        discard = bag.draw(40)
        assert bag.count() == 60

        # Refill partial bag
        bag.refill_from_discard(discard)
        assert bag.count() == 100

    def test_refill_with_empty_discard(self):
        """Verify refill with empty discard list works correctly."""
        bag = TileBag(seed=42)
        original_count = bag.count()

        # Refill with empty list
        bag.refill_from_discard([])

        # Count should be unchanged
        assert bag.count() == original_count

    def test_refill_maintains_reproducibility(self):
        """Verify refill maintains reproducibility with seeded RNG."""
        # Create two bags with same seed
        bag1 = TileBag(seed=42)
        bag2 = TileBag(seed=42)

        # Perform identical operations on both
        discard1 = bag1.draw(30)
        discard2 = bag2.draw(30)

        bag1.refill_from_discard(discard1)
        bag2.refill_from_discard(discard2)

        # Should have same tile order after refill
        assert bag1.tiles == bag2.tiles

    # ===== State Query Tests =====

    def test_is_empty_returns_true_when_empty(self):
        """Verify is_empty returns True when bag has 0 tiles."""
        bag = TileBag()
        bag.draw(100)  # Empty the bag

        assert bag.is_empty()
        assert bag.count() == 0

    def test_is_empty_returns_false_when_has_tiles(self):
        """Verify is_empty returns False when bag has tiles."""
        bag = TileBag()

        assert not bag.is_empty()
        assert bag.count() > 0

        # Still not empty after partial draw
        bag.draw(50)
        assert not bag.is_empty()
        assert bag.count() == 50

    def test_count_returns_correct_number(self):
        """Verify count returns correct number of remaining tiles."""
        bag = TileBag()

        # Initial count
        assert bag.count() == 100

        # After various draws
        bag.draw(10)
        assert bag.count() == 90

        bag.draw(25)
        assert bag.count() == 65

        bag.draw(65)
        assert bag.count() == 0

    def test_len_equals_count(self):
        """Verify len(bag) returns same value as bag.count()."""
        bag = TileBag()

        # Initial state
        assert len(bag) == bag.count()
        assert len(bag) == 100

        # After draws
        bag.draw(37)
        assert len(bag) == bag.count()
        assert len(bag) == 63

        # After emptying
        bag.draw(63)
        assert len(bag) == bag.count()
        assert len(bag) == 0
