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
pytest

# Run type checker
mypy azul/

# Run with different player counts
python scripts/play_game.py --players 3
python scripts/play_game.py --players 4
```
