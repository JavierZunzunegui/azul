# Azul Developer Guide

This guide provides step-by-step instructions for setting up and using the Azul implementation.

## Setup

### Virtual Environment (Recommended)

It's recommended to use a virtual environment to isolate project dependencies:

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
source venv/bin/activate  # On Linux/Mac
# venv\Scripts\activate   # On Windows

# Install dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt

# When done working, deactivate
deactivate
```

## Quick Start

```bash
# Install dependencies (if not using venv setup above)
pip install -e .

# Play a single game
python scripts/play_game.py

# Play with options
python scripts/play_game.py --players 2 --seed 42

# Play as a human player (player 0)
python scripts/play_game.py --human 0

# Play multiple games for statistics
python scripts/play_game.py --games 100 --quiet
```

## Development

```bash
# Install development dependencies
pip install -e ".[dev]"

# Run tests (once implemented)
python -m pytest

# Run type checkers
python -m mypy azul/
pyright ./

# Run linter and code formatter
python -m ruff check .
```

## Game Recording & Database

The project includes a SQLite-based game recording system for collecting training data and analyzing gameplay.

### Recording Games

Use the `--record` flag to save games to the database:

```bash
# Record a single game
python scripts/play_game.py --record

# Record with specific seed for reproducibility
python scripts/play_game.py --record --seed 42

# Record multiple games for training data
python scripts/play_game.py --record --games 100 --quiet

# Record with 3 players
python scripts/play_game.py --record --players 3 --games 50 --quiet
```

The database is automatically created at `data/games.db` (gitignored).

### Database Structure

**Tables:**

- `games`: Game metadata (num_players, seed, winners, final_scores, timestamps)
- `turns`: Turn-by-turn data (state, action_index, legal_mask, player_id, agent_type)

**Recorded Data Per Turn:**

- Action taken (as discrete index)
- Legal action mask (binary array of valid actions)
- Player ID and agent type
- Round and turn numbers
- Optional state snapshot (for debugging)

### Querying the Database

#### Quick Statistics

```bash
sqlite3 data/games.db

# Get counts
SELECT COUNT(*) as total_games FROM games;
SELECT COUNT(*) as total_turns FROM turns;

# Get recent games
SELECT game_id, num_players, num_turns, final_scores, created_at
FROM games
ORDER BY created_at DESC
LIMIT 10;

# Exit sqlite
.quit
```

#### Retrieve Complete Game

```python
from azul.utils import GameRecorder

recorder = GameRecorder()

# Get a specific game with all turns
game = recorder.get_game(game_id=1)

print(f"Game {game['game_id']}:")
print(f"  Players: {game['num_players']}")
print(f"  Seed: {game['seed']}")
print(f"  Rounds: {game['num_rounds']}")
print(f"  Turns: {game['num_turns']}")
print(f"  Winners: {game['winners']}")
print(f"  Final Scores: {game['final_scores']}")
print(f"  Created: {game['created_at']}")

# Access turn data
for turn in game['turns']:
    print(f"Turn {turn['turn_number']}: "
          f"Player {turn['player_id']} ({turn['agent_type']}) "
          f"action_index={turn['action_index']}")

    # Legal action mask is a list of 0s and 1s
    legal_count = sum(turn['legal_mask'])
    print(f"  Legal actions available: {legal_count}")

recorder.close()
```

#### Context Manager Usage

```python
from azul.utils import GameRecorder

# Automatically closes connection
with GameRecorder() as recorder:
    games = recorder.get_recent_games(5)
    for game in games:
        print(f"Game {game['game_id']}: {game['final_scores']}")
```

#### Direct SQLite Queries

```python
import sqlite3

conn = sqlite3.connect('data/games.db')
cursor = conn.cursor()

# Get average game length
cursor.execute("""
    SELECT AVG(num_turns), AVG(num_rounds)
    FROM games
""")
avg_turns, avg_rounds = cursor.fetchone()
print(f"Average: {avg_turns:.1f} turns, {avg_rounds:.1f} rounds")

# Get win rates by player position
cursor.execute("""
    SELECT
        json_extract(winners, '$[0]') as winner_pos,
        COUNT(*) as wins
    FROM games
    WHERE json_array_length(winners) = 1
    GROUP BY winner_pos
    ORDER BY winner_pos
""")
for row in cursor.fetchall():
    print(f"Player {row[0]}: {row[1]} wins")

# Get agent performance
cursor.execute("""
    SELECT agent_type, COUNT(*) as turn_count
    FROM turns
    GROUP BY agent_type
""")
for row in cursor.fetchall():
    print(f"{row[0]}: {row[1]} turns played")

conn.close()
```

### Training Data Usage

The recorded games are designed for RL training:

```python
from azul.utils import GameRecorder
from azul.game.action import Action

# Load games for training
recorder = GameRecorder()

# Get multiple games
for game_id in range(1, 101):  # First 100 games
    game = recorder.get_game(game_id)
    if game is None:
        break

    num_factories = 5 + (game['num_players'] - 2) * 2

    for turn in game['turns']:
        # Extract training data
        action_index = turn['action_index']
        legal_mask = turn['legal_mask']
        player_id = turn['player_id']

        # Convert action index back to Action object if needed
        action = Action.from_index(action_index, num_factories)

        # Use for training...
        # (observation, action, legal_mask, reward, next_observation)

recorder.close()
```

### Replaying Games

Replay recorded games to validate consistency and verify the game engine determinism:

```bash
# Replay a specific game with detailed output
python scripts/replay_game.py --game-id 1 --verbose

# Replay with minimal output (only errors and result)
python scripts/replay_game.py --game-id 1 --quiet

# Use a different database
python scripts/replay_game.py --game-id 1 --db path/to/games.db
```

**Exit codes:**

- `0`: Success (all validations passed)
- `1`: Validation failed (inconsistencies found)
- `2`: Game not found
- `3`: Database error

**What gets validated:**

- Factory tiles match recorded setup at each round start
- Legal actions match recorded mask at each turn
- Final scores and winners match recorded values

#### Programmatic Usage

```python
from azul.utils import GameReplayer

with GameReplayer() as replayer:
    result = replayer.replay_game(game_id=1, verbose=False)

    if result.success:
        print(f"Game {result.game_id} replayed successfully")
        print(f"  Turns: {result.turns_replayed}")
        print(f"  Rounds: {result.rounds_replayed}")
    else:
        for error in result.errors:
            print(f"Error at turn {error.turn_number}: {error.message}")
```

### Database Management

```bash
# View database file size
ls -lh data/games.db

# Backup database
cp data/games.db data/games_backup.db

# Clear database (start fresh)
rm data/games.db
# Will be recreated automatically on next recording
```

### Performance Notes

- Database writes are synchronous (committed immediately)
- Each turn records: action index, legal mask (~300 bytes), metadata
- 1000 games (~70k turns) ≈ 25-35 MB database size
- No indexes on turn data (optimized for sequential writes)
- Use `--quiet` flag when recording many games for faster execution

## Training

### Local Training

Train a neural network agent using PPO with self-play:

```bash
# Quick test (5 iterations, ~1 minute)
python scripts/train_local.py --iterations 5

# Full training run (1000 iterations, ~3 hours on CPU)
python scripts/train_local.py --iterations 1000

# See all options
python scripts/train_local.py --help
```

**Key options:**

- `--iterations N`: Number of training iterations
- `--lr RATE`: Learning rate (default: 0.0003)
- `--batch-size N`: Batch size (default: 256)
- `--checkpoint-dir DIR`: Where to save checkpoints (default: `checkpoints/`)
- `--log-dir DIR`: TensorBoard log directory (default: `runs/`)
- `--resume PATH`: Resume from a checkpoint

**Checkpoints:**

- Saved every 100 iterations to `checkpoints/checkpoint_NNNNNN.pt`
- Last 5 checkpoints are kept (older ones auto-deleted)
- Ctrl+C saves a checkpoint before exiting

### Monitoring with TensorBoard

Training metrics are logged to TensorBoard for visualization:

```bash
# Start TensorBoard (in a separate terminal)
tensorboard --logdir runs/

# Then open http://localhost:6006 in your browser

# Or analyze metrics from command line
python scripts/inspect_tensorboard.py
```

**Logged metrics:**

| Category | Metric | Description |
|----------|--------|-------------|
| Collection | `collect/win_rate` | Win rate during self-play |
| Collection | `collect/mean_episode_reward` | Average reward per episode |
| Collection | `collect/mean_episode_length` | Average turns per game |
| Training | `train/policy_loss` | Actor loss |
| Training | `train/value_loss` | Critic loss |
| Training | `train/entropy` | Policy entropy (exploration) |
| Training | `train/kl_divergence` | Policy update stability |
| Training | `train/explained_variance` | Value function quality |
| Training | `train/grad_norm` | Gradient magnitude |
| Evaluation | `eval/win_rate_vs_random` | Win rate against random agent |
| Evaluation | `eval/win_rate_vs_self` | Win rate in self-play eval |

**Diagnostic tips:**

- `explained_variance` should increase toward 1.0 as training progresses
- `kl_divergence` spikes indicate unstable updates (consider lowering learning rate)
- `entropy` dropping too fast suggests premature convergence

### Playing Against Trained AI

Use `--checkpoint` to play against a trained neural network:

```bash
# Play as human against the AI
python scripts/play_game.py --human 0 --checkpoint checkpoints/checkpoint_000100.pt

# Watch AI vs AI
python scripts/play_game.py --checkpoint checkpoints/checkpoint_000100.pt

# Run multiple games for statistics
python scripts/play_game.py --checkpoint checkpoints/checkpoint_000100.pt --games 100 --quiet

# Use deterministic action selection (always pick best action)
python scripts/play_game.py --checkpoint checkpoints/checkpoint_000100.pt --temperature 0

# Use higher temperature for more random play
python scripts/play_game.py --checkpoint checkpoints/checkpoint_000100.pt --temperature 2.0
```

The AI uses temperature-controlled action selection:

- `--temperature 0` = deterministic (argmax, always picks highest probability action)
- `--temperature 1.0` = standard stochastic sampling (default)
- `--temperature >1` = more random/exploratory play
