# Azul

Implementation of the Azul board game in Python with reinforcement learning AI.

## Project Status

**Phase 1: Core Game Engine** ✅ **COMPLETE**

The core game logic is implemented and functional:
- Full Azul game rules implementation
- Pattern lines, wall placement, floor penalties, and scoring
- Factory offer and wall-tiling phases
- 2-4 player support
- Random agent baseline

You can now play games between random agents!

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

# Play multiple games for statistics
python scripts/play_game.py --games 100 --quiet
```

## Project Structure

See `docs/plan.md` for the complete implementation plan.

```
azul/
├── game/          # Core game logic
│   ├── constants.py
│   ├── tile.py
│   ├── player_board.py
│   ├── bag.py
│   ├── state.py
│   └── action.py
├── agents/        # AI agents
│   ├── base_agent.py
│   └── random_agent.py
└── ...
```

## Next Steps

According to the plan in `docs/plan.md`:

### Phase 2: RL Environment
- Implement Gym-style environment wrapper
- Create observation builder
- Design reward shaping
- Create HumanAgent for testing

### Phase 3: Neural Network & Training
- Implement actor-critic neural network
- Create self-play engine
- Implement basic training loop
- Test local training

### Phase 4: Google Colab Integration
- Upgrade to PPO algorithm
- Create Colab training notebook
- Add evaluation metrics
- Run full training on free TPU/GPU

### Phase 5: Polish
- Implement heuristic agent baseline
- Add comprehensive testing
- Documentation and examples
- Hyperparameter tuning

## Game Rules

The game follows standard Azul rules. See `rules/EN-Azul-Rules.md` for complete documentation.

## Development

```bash
# Install development dependencies
pip install -e ".[dev]"

# Run tests (once implemented)
pytest

# Run type checker
mypy azul/

# Run with different player counts
python scripts/play_game.py --players 3
python scripts/play_game.py --players 4
```

## License

This project is for educational and research purposes.
