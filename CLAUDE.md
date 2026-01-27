# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Implementation of the Azul board game in Python with reinforcement learning AI capabilities. The project includes a complete game engine, agent framework, and SQLite-based game recording system for collecting training data.

## Essential Commands

```bash
# Setup
pip install -e ".[dev]"

# Run tests
python -m pytest
python -m pytest tests/test_game/test_state.py::TestGameState::test_2_players_creates_correct_setup

# Type checking
python -m mypy azul/

# Play game
python scripts/play_game.py
python scripts/play_game.py --human 0 --players 3

# Record games to database
python scripts/play_game.py --record --games 100 --quiet
```

## Documentation

- **[how-to.md](how-to.md)** - Complete setup instructions, usage examples, game recording, and database operations
- **[docs/game-test-plan.md](docs/game-test-plan.md)** - Testing strategy
- **[rules/EN-Azul-Rules.md](rules/EN-Azul-Rules.md)** - Official game rules

## Key Architecture Concepts

**Action System:** Actions are enumerated as discrete indices via `ActionRegistry` for RL compatibility. Format: `(source_id, color, target_line)`. Use `Action.from_index()` and `Action.to_index()` for conversions.

**Game Flow:** State machine with phases: `FACTORY_OFFER` (player turns) → `WALL_TILING` (scoring) → repeat until `GAME_OVER`.

**Wall Pattern:** Fixed 5×5 Latin square pattern in `constants.WALL_PATTERN`. Each color appears exactly once per row/column.

**Recording:** `GameRecorder` saves games to SQLite (`data/games.db`) with turn-by-turn action indices and legal action masks for RL training.

## Module Structure

- `azul/game/` - Core game logic (state, actions, player boards, bag, tiles, scoring, constants)
- `azul/agents/` - Agent implementations (BaseAgent, RandomAgent, HumanAgent, NeuralAgent)
- `azul/env/` - Gymnasium environment (AzulEnv, observation encoding, reward shaping, opponent pool, vectorized env)
- `azul/models/` - Neural network architectures (SharedNetwork for policy+value)
- `azul/training/` - RL training pipeline (Trainer, ExperienceBuffer, Evaluator, checkpoints)
- `azul/tui/` - Terminal UI for interactive play (Textual app, widgets, colors)
- `azul/utils/` - Utilities (GameRecorder, GameReplayer)
- `scripts/` - CLI entry points (play_game, play_tui, replay_game, train_local, compare_checkpoints, inspect_tensorboard, visualize_network)
- `tests/` - Test suite organized by module
