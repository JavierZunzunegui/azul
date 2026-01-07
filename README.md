# Azul

Implementation of the Azul board game in Python with reinforcement learning AI.

## Quick Links

- **[Developer Guide](how-to.md)** - Setup instructions and usage examples
- **[Project Progress](progress.md)** - Current status and remaining tasks
- **[Implementation Plan](docs/plan.md)** - Complete development roadmap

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

## Game Rules

The game follows standard Azul rules. See `rules/EN-Azul-Rules.md` for complete documentation.

## License

This project is for educational and research purposes.
