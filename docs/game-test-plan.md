# Comprehensive Unit Test Plan for Azul Game Logic

## Overview

This document identifies all test conditions that should be covered for the Azul game implementation in `/home/javier/repos/azul/azul/game/`.

**Current Status**: No unit tests exist despite ~1,000 lines of game logic code.

**Estimated Test Cases**: 200-250 individual tests across 7 major areas.

**Target Coverage**: 95%+ for critical game logic.

---

## 1. TileColor Tests (`tile.py`)
**Location**: `/home/javier/repos/azul/azul/game/tile.py` (30 lines)

### Basic Enum Functionality
- All 6 tile colors are defined (BLUE, YELLOW, RED, BLACK, WHITE, STARTING_PLAYER)
- `get_tile_colors()` returns exactly 5 regular colors (excluding STARTING_PLAYER)
- `get_tile_colors()` returns list in correct order
- String representation of each color is correct
- Enum equality and hashing work correctly

---

## 2. TileBag Tests (`bag.py`)
**Location**: `/home/javier/repos/azul/azul/game/bag.py` (67 lines)

### Initialization
- New bag contains exactly 100 tiles (20 of each of 5 colors)
- Bag is properly shuffled after initialization
- Seeded bag produces reproducible tile order
- Different seeds produce different tile orders

### Drawing Tiles
- `draw(n)` returns exactly n tiles when n tiles available
- `draw(n)` returns fewer than n tiles when bag has fewer than n
- `draw(n)` returns empty list when bag is empty
- Multiple draws progressively empty the bag
- Drawing all 100 tiles empties the bag completely

### Refilling from Discard
- `refill_from_discard()` adds all discard tiles to bag
- Bag is shuffled after refill
- Refill works when bag is empty
- Refill works when bag has some tiles remaining
- Refill with empty discard list works correctly
- Refill maintains reproducibility with seeded RNG

### State Queries
- `is_empty()` returns True when bag has 0 tiles
- `is_empty()` returns False when bag has tiles
- `count()` returns correct number of remaining tiles
- `len()` returns same value as `count()`

---

## 3. Action Tests (`action.py`)
**Location**: `/home/javier/repos/azul/azul/game/action.py` (187 lines)

### Action Creation
- Factory actions created correctly via `from_factory()`
- Center actions created correctly via `from_center()`
- Direct constructor works correctly
- Invalid source types are handled appropriately

### Action Equality and Hashing
- Two identical actions are equal
- Different actions are not equal
- Actions can be used in sets (hashing works)
- Actions can be used as dict keys

### String Representations
- `__str__()` produces human-readable output
- `__repr__()` produces developer-friendly output
- Factory actions display factory number correctly
- Center actions display "center" as source
- Pattern line targets display line number (0-4)
- Floor targets display "floor"

### Index Encoding/Decoding (for Neural Networks)
- `to_index()` produces unique index for each unique action
- `from_index()` correctly reconstructs action from index
- Round-trip conversion preserves action (to_index → from_index)
- All possible actions map to valid indices
- Action space size calculation is correct for different factory counts
  - 2 players: 5 factories → 180 possible actions
  - 3 players: 7 factories → 240 possible actions
  - 4 players: 9 factories → 300 possible actions
- No index collisions (different actions don't map to same index)

### Edge Cases
- Target line -1 (floor) encodes/decodes correctly
- All 5 tile colors encode/decode correctly
- Factory 0 and last factory encode/decode correctly
- Center source encodes/decodes correctly

---

## 4. PlayerBoard Tests (`player_board.py`)
**Location**: `/home/javier/repos/azul/azul/game/player_board.py` (394 lines)

This is the most complex component requiring extensive testing.

### Initialization
- Board initializes with 5 empty pattern lines
- Wall initializes as 5x5 grid of all False
- Wall colors initializes as 5x5 grid of all None
- Floor line initializes empty
- Score initializes to 0
- Gray variant flag is stored correctly

### Pattern Line Placement Validation (`can_place_in_pattern_line`)

#### Empty Pattern Line Cases
- Can place any valid color in empty pattern line when wall position empty
- Cannot place color in empty pattern line when that color already on wall in that row
- Cannot place STARTING_PLAYER marker in any pattern line
- Can place in line 0 (size 1) when valid
- Can place in line 4 (size 5) when valid

#### Non-Empty Pattern Line Cases
- Can place matching color in partially filled pattern line
- Cannot place different color in partially filled pattern line
- Can place in pattern line with 1 tile already present
- Can place in pattern line with max-1 tiles already present
- Cannot place when pattern line is complete (full)

#### Wall Validation
- Validates against standard wall pattern correctly
- Validates against gray variant wall rules correctly
- Cannot place color that's already in that row on wall
- Can place all 5 colors in their respective valid positions

### Pattern Line Placement Execution (`place_in_pattern_line`)

#### Normal Placement
- Places tiles in empty pattern line
- Adds tiles to existing pattern line
- Updates count correctly
- Stores correct color

#### Overflow Handling
- Returns overflow tiles when adding more than capacity
- Fills pattern line to capacity before overflow
- Handles overflow on line 0 (size 1) - placing 2+ tiles
- Handles overflow on line 1 (size 2) - placing 3+ tiles
- Handles overflow on line 4 (size 5) - placing 6+ tiles
- Handles overflow with existing tiles in line
- Example: line 2 (size 3) has 2 tiles, adding 3 more → 2 overflow

#### Edge Cases
- Placing 0 tiles does nothing
- Placing exactly capacity fills line with no overflow
- Placing 1 tile at a time works correctly
- Placing many tiles at once works correctly

### Pattern Line Queries
- `is_pattern_line_complete()` returns False for empty line
- `is_pattern_line_complete()` returns False for partially filled line
- `is_pattern_line_complete()` returns True when count equals capacity
- Checks all 5 lines correctly (sizes 1, 2, 3, 4, 5)

### Wall Position Finding (`get_wall_position_for_color`)

#### Standard Variant
- Finds correct position for each color in each row
- Returns None for invalid color-row combinations
- Respects WALL_PATTERN configuration
- Each row has exactly 5 valid colors (one per column)

#### Gray Variant
- Finds first available column in row
- Avoids columns where color already exists
- Returns None when no valid position available
- Handles partially filled walls correctly
- Prioritizes leftmost available position

### Wall Tiling (`move_to_wall`)

#### Basic Functionality
- Moves completed pattern line tile to wall
- Sets wall position to True
- Records correct color in wall_colors array
- Returns correct (row, col) position
- Clears pattern line after move
- Raises error if pattern line not complete

#### Scoring During Wall Tiling
- Isolated tile (no adjacent tiles) scores 1 point
- Horizontal run of 2 tiles scores 2 points
- Horizontal run of 3 tiles scores 3 points
- Horizontal run of 4 tiles scores 4 points
- Horizontal run of 5 tiles scores 5 points
- Vertical run of 2 tiles scores 2 points
- Vertical run of 3 tiles scores 3 points
- Vertical run of 4 tiles scores 4 points
- Vertical run of 5 tiles scores 5 points
- Both horizontal and vertical run adds both counts
  - Example: 2 horizontal + 3 vertical = 5 points
  - Example: 4 horizontal + 2 vertical = 6 points
- Tile in corner of L-shape scores correctly (both directions)
- Tile completing a cross shape scores correctly

#### Scoring Edge Cases
- Placing first tile on wall scores 1 point
- Placing second tile adjacent to first scores correctly
- Placing tile that completes full row scores 5 points
- Placing tile that completes full column scores 5 points
- Multiple separate runs don't affect each other

### Pattern Line Clearing (`clear_pattern_line`)
- Clearing empty line returns empty list
- Clearing complete line (after wall move) returns N-1 tiles
  - Line 0: returns 0 tiles (1 total, 1 to wall)
  - Line 1: returns 1 tile (2 total, 1 to wall)
  - Line 4: returns 4 tiles (5 total, 1 to wall)
- Clearing incomplete line returns all N tiles
- Cleared line becomes None
- Returns tiles of correct color

### Floor Line Management (`add_to_floor`)
- Adds single tile to empty floor
- Adds multiple tiles to floor
- Respects floor capacity of 7 tiles
- Tiles beyond capacity are silently discarded (not added)
- Adding 10 tiles only keeps first 7
- Maintains order of tiles added
- Handles STARTING_PLAYER marker correctly

### Floor Penalty Calculation (`calculate_floor_penalty`)
- Empty floor has 0 penalty
- Floor penalties follow pattern: [-1, -1, -2, -2, -2, -3, -3]
  - 1 tile: 1 point penalty
  - 2 tiles: 2 points penalty
  - 3 tiles: 4 points penalty
  - 4 tiles: 6 points penalty
  - 5 tiles: 8 points penalty
  - 6 tiles: 11 points penalty
  - 7 tiles: 14 points penalty
- Penalty is absolute value (positive number to subtract)
- STARTING_PLAYER marker counts toward penalty position

### Floor Line Clearing (`clear_floor_line`)
- Clears all tiles from floor
- Returns correct list of tiles
- Detects STARTING_PLAYER marker presence
- Excludes STARTING_PLAYER marker from returned tiles
- Returns empty list when floor is empty
- Floor is empty after clearing

### Horizontal Line Detection (`has_horizontal_line_complete`)
- Returns False when no rows complete
- Returns True when any row is complete
- Returns True when multiple rows complete
- Checks all 5 rows correctly
- Handles partially complete rows (4/5 tiles)

### End Game Bonuses (`calculate_end_game_bonus`)

#### Horizontal Line Bonuses
- 0 complete rows: 0 bonus
- 1 complete row: +2 points
- 2 complete rows: +4 points
- 3 complete rows: +6 points
- 4 complete rows: +8 points
- 5 complete rows: +10 points

#### Vertical Line Bonuses
- 0 complete columns: 0 bonus
- 1 complete column: +7 points
- 2 complete columns: +14 points
- 3 complete columns: +21 points
- 4 complete columns: +28 points
- 5 complete columns: +35 points

#### Color Set Bonuses
- 0 complete colors: 0 bonus
- 1 complete color (all 5 of one color): +10 points
- 2 complete colors: +20 points
- 3 complete colors: +30 points
- 4 complete colors: +40 points
- 5 complete colors: +50 points
- Partial color sets (4/5 tiles) don't count

#### Combined Bonuses
- Multiple bonus types stack correctly
- Full wall (all rows, columns, colors) = 2×5 + 7×5 + 10×5 = 95 points
- Mix of different bonus types calculates correctly

### Score Management (`update_score`)
- Adding positive points increases score
- Adding negative points (penalties) decreases score
- Score never goes below 0 (floor constraint)
- Score of 5, penalty of 10 → score becomes 0 (not -5)
- Score updates are cumulative

### Gray Variant Specific Tests
- Gray variant wall allows flexible tile placement
- Gray variant respects column color uniqueness
- Gray variant handles full rows correctly
- Standard variant uses fixed WALL_PATTERN

---

## 5. GameState Tests (`state.py`)
**Location**: `/home/javier/repos/azul/azul/game/state.py` (323 lines)

This is the game orchestrator and requires comprehensive testing.

### Initialization

#### Player Count Validation
- 2 players: creates 2 boards, 5 factories
- 3 players: creates 3 boards, 7 factories
- 4 players: creates 4 boards, 9 factories
- 1 player: raises ValueError
- 5 players: raises ValueError
- 0 players: raises ValueError

#### Initial State
- Creates correct number of player boards
- Creates tile bag with 100 tiles
- Creates correct number of empty factories
- Center starts with STARTING_PLAYER marker only
- Discard pile starts empty
- Current player is 0
- Round number is 1 (after setup)
- Phase is FACTORY_OFFER
- Starting player for next round is 0
- Starting player marker is available

#### Round Setup
- All factories are filled with 4 tiles each
- Uses correct number of tiles from bag
  - 2 players: 5 factories × 4 = 20 tiles
  - 3 players: 7 factories × 4 = 28 tiles
  - 4 players: 9 factories × 4 = 36 tiles
- Center contains STARTING_PLAYER marker
- Round number increments
- Phase is FACTORY_OFFER

### Bag Refill During Setup
- If bag has insufficient tiles, refills from discard
- Refill happens mid-factory-setup
- Discard pile is cleared after refill
- Bag is shuffled after refill
- Multiple refills in same setup work correctly
- Setup continues until all factories filled
- Handles edge case where bag + discard insufficient for full setup

### Legal Action Generation (`get_legal_actions`)

#### Factory Actions
- Generates actions for each color in each non-empty factory
- Generates action to each valid pattern line for that color
- Generates action to floor for each color
- Doesn't generate actions for empty factories
- Doesn't generate actions for colors not in factory
- Validates pattern line placement rules
- Doesn't allow placement in pattern line if color already on wall

#### Center Actions
- Generates actions for each color in center (excluding marker)
- Generates action to each valid pattern line for that color
- Generates action to floor for each color
- Handles empty center (only marker) - no legal actions
- Doesn't generate action for STARTING_PLAYER marker itself

#### Edge Cases
- Returns empty list when phase is not FACTORY_OFFER
- Returns empty list during WALL_TILING phase
- Returns empty list during GAME_OVER phase
- All generated actions are valid (can be applied)
- No duplicate actions in list
- Works for all 4 players
- Works when some pattern lines are partially filled
- Works when some wall positions are occupied
- First turn of game has correct legal actions
- Last turn of round (only center tiles) has correct actions

#### Comprehensive Action Coverage
- From 5 factories with different color distributions
- From center with 1 color
- From center with all 5 colors
- When player has no valid pattern line placements (all must go to floor)
- When player has some completed pattern lines
- When player has some invalid lines (color on wall)

### Action Application (`apply_action`)

#### Factory Actions
- Taking tiles removes them from factory
- Remaining tiles move to center
- Correct number of tiles taken
- Correct color tiles taken
- Factory becomes empty after action
- Center grows with remaining tiles
- Player board receives tiles
- Tiles placed in target pattern line
- Overflow tiles go to floor

#### Center Actions
- Taking tiles removes them from center
- Correct number of tiles taken
- Other colors remain in center
- First player to take from center gets STARTING_PLAYER marker
- Marker goes to floor line
- Marker sets starting_player_next_round
- Marker sets starting_player_available to False
- Second player taking from center doesn't get marker again

#### Game Flow After Action
- Current player advances to next player
- Wraps around after last player
- If all sources empty, phase changes to WALL_TILING
- If sources remain, phase stays FACTORY_OFFER
- Next player gets correct turn

#### Error Handling
- Cannot apply action during WALL_TILING
- Cannot apply action during GAME_OVER
- Invalid actions raise appropriate errors

### Phase Transitions

#### Factory Offer → Wall Tiling
- Triggers when all factories empty AND center empty
- Processes all players' boards
- Moves completed pattern lines to walls
- Scores wall placements
- Applies floor penalties
- Clears floor lines
- Discards cleared tiles
- Detects game end condition

#### Wall Tiling → Next Round
- Sets up new round if game not over
- Refills factories from bag
- Clears center (new STARTING_PLAYER marker)
- Sets current player to starting player of round
- Phase returns to FACTORY_OFFER
- Round number increments

#### Wall Tiling → Game Over
- Triggers when any player completes horizontal line
- Calculates final bonuses for all players
- Phase changes to GAME_OVER
- No more rounds are set up

### Wall Tiling Phase Execution (`_execute_wall_tiling_phase`)

#### Pattern Line Processing
- Processes all 5 pattern lines for each player
- Only processes complete pattern lines
- Incomplete lines remain untouched for next round
- Tiles from completed lines move to wall
- Remaining tiles from completed lines go to discard
- Scores are updated correctly for each player

#### Floor Processing
- Floor penalty applied to each player
- Floor tiles discarded (excluding marker)
- Floor line cleared for each player
- Marker status tracked correctly

#### Multi-Player Processing
- Processes all players in correct order
- Each player's board updated independently
- Discard pile accumulates tiles from all players
- Scores updated independently for each player

### Terminal State Detection (`is_terminal`)
- Returns False at game start
- Returns False during middle of game
- Returns True when any player completes horizontal line
- Returns True immediately after line is completed
- Returns False on round where line will be completed (before tiling)
- Checks all players correctly

### Winner Determination (`get_winners`)
- Returns empty list if game not terminal
- Returns player with highest score
- Returns multiple players if tied on score
- Tiebreaker: most complete horizontal lines
  - Player A: 50 pts, 2 lines; Player B: 50 pts, 1 line → A wins
  - Player A: 50 pts, 2 lines; Player B: 50 pts, 2 lines → both win
- Works correctly with 2, 3, and 4 players
- Winner determined after final bonuses applied

### Factory Offer Completion Check (`_is_factory_offer_complete`)
- Returns False when any factory has tiles
- Returns False when center has tiles (excluding marker)
- Returns False when center has only marker but factories have tiles
- Returns True when all factories empty and center empty
- Returns True when all factories empty and center has only marker

### Clone Functionality (`clone`)
- Creates independent copy of game state
- Modifying clone doesn't affect original
- Modifying original doesn't affect clone
- All nested structures are deep copied
- Player boards are independent
- Tile bag is independent
- RNG state is preserved
- Works at any game phase

### String Representation
- `__str__()` produces readable debug output
- Shows round number, phase, current player
- Shows factory contents
- Shows center contents
- Shows bag count
- Shows all player boards

---

## 6. Integration Tests

These tests verify that multiple components work together correctly across full game scenarios.

### Complete Game Scenarios

#### 2-Player Game
- Full game from start to finish runs without errors
- Game ends correctly when player completes horizontal line
- Winner is determined correctly
- Scores are calculated correctly throughout
- All tiles are accounted for (bag + factories + center + boards + discard = 100)

#### 3-Player Game
- Same as 2-player but with 3 players and 7 factories
- Turn order cycles correctly through 3 players

#### 4-Player Game
- Same as 2-player but with 4 players and 9 factories
- Turn order cycles correctly through 4 players

### Multi-Round Scenarios
- Game lasting 5+ rounds completes correctly
- Bag refills from discard multiple times
- Pattern lines persist across rounds when incomplete
- Starting player rotates correctly based on marker

### Edge Case Scenarios

#### All Players Use Floor
- Round where all players place all tiles in floor
- Penalties applied correctly
- Scores can reach 0 but not negative
- Game continues correctly

#### Bag Runs Out
- Bag empties during factory setup
- Refill from discard happens correctly
- Game continues without issues
- Multiple refills in one game work correctly

#### Simultaneous Line Completion
- Multiple players complete horizontal lines same round
- Game ends correctly
- All bonuses calculated
- Winner determined with tiebreaker

#### Perfect Game
- Player completes entire wall
- All bonuses applied (max 95 bonus points)
- Score calculated correctly
- Game ends appropriately

#### Minimum Score Game
- Player repeatedly overfills floor line
- Score stays at 0 (doesn't go negative)
- Game continues despite repeated 0 score

### Tile Conservation
- Total tiles in system always equals 100 regular tiles + 1 marker
- Tiles never duplicated
- Tiles never lost
- Track tiles through: bag → factories → center → boards → discard → bag

### Reproducibility
- Same seed produces same game sequence
- Game outcomes deterministic with seed
- Multiple runs with same seed and actions produce identical results

### Random Agent Games
- 100+ games with random agents complete without errors
- No infinite loops
- No crashes
- All games terminate
- Winners always determined correctly

---

## 7. Test Organization Recommendations

### Proposed Test File Structure
```
tests/
  test_game/
    test_tile.py              # TileColor tests (~5-10 tests)
    test_bag.py               # TileBag tests (~15-20 tests)
    test_action.py            # Action tests (~15-20 tests)
    test_player_board.py      # PlayerBoard tests (~60-80 tests)
    test_game_state.py        # GameState tests (~50-70 tests)
    test_integration.py       # Integration tests (~20-30 tests)
```

### Testing Tools Needed
- pytest (already in dev dependencies)
- pytest-cov for coverage reports
- fixtures for common test scenarios (standard boards, partial games, etc.)
- parameterized tests for repetitive scenarios

### Priority Order
1. **Critical Path (High Priority)**
   - PlayerBoard: pattern line placement, wall tiling, scoring
   - GameState: legal actions, action application, phase transitions
   - Integration: full game scenarios

2. **Important (Medium Priority)**
   - TileBag: refill mechanics
   - Action: index encoding/decoding
   - GameState: terminal detection, winner determination

3. **Good to Have (Lower Priority)**
   - TileColor: basic enum tests
   - Edge cases: extreme scenarios
   - Performance tests: large numbers of games

---

## Summary Statistics

- **Total test categories**: 7 major areas
- **Estimated total test cases**: 200-250 individual tests
- **Most complex areas**: PlayerBoard (scoring logic), GameState (orchestration)
- **Current coverage**: 0% (no tests exist)
- **Target coverage**: 95%+ (critical game logic should be thoroughly tested)

**Key gaps identified**:
- No validation of scoring edge cases (multiple adjacencies)
- No validation of bag refill during round setup
- No validation of gray variant wall placement
- No stress testing with many games
- No validation of tile conservation throughout game

**Recommended next step**: Begin with PlayerBoard and GameState tests as these contain the most complex logic and are most prone to bugs.
