# Azul

Implementation of the Azul board game in Python, with training of an AI for the 2-player game.

## Why?

This is purely a personal learning project for me.
The motivation is to gain experience on:

1) Vibe-coding the project without any manual coding
2) Hands on experience training a small NN with self-play RL

The choice of Azul in particular is quite arbitrary, though some requirements were:

- simple game with limited range of choices (azul has max 300)
- relatively short game (azul averages ~28 turns per player in the 2-player game)
- has a random component, but limited (azul has ~5 random events per game, when the factories are reset)

## Results

1) The game is fully vibe-coded with Claude Code:
    - `Co-authored-by: Claude <noreply@anthropic.com>` added to almost every commit, produced by Claude Code
    - much of the code (particularly `/tests` and auxiliary `/scripts` has not even been read, it was just ran and it seemed to be OK)
    - playable with `scripts/play_tui.md`
2) The AI for the 2-player game:
    - trained via `scripts/train_local.py`:
      - Self-play PPO, ~1.6M parameter network across 22 linear layers
      - **[Training history](training_history.md)** contains details
      - trained on CPU only
    - AI is decent, not excellent:
      - I have a ~80% win rate in 2-player mode
      - Overall, player 0 appears to have a small advantage over player 1 (~52% win rate of model vs itself)
      - The network is small, forward propagation during game time is near instantaneous

*NOTE: the model is in `checkpoints/checkpoint_000800.pt`.
It is several MB.
My history of games against it is also saved in `data/games.db` (sqlite).*

## Play it

`python scripts/play_tui.py --human 0 --players 2 --checkpoint checkpoints/checkpoint_000800.pt`

<!-- GitHub embeds the video player for a bare URL -->
<!-- rumdl-disable-next-line MD034 -->
https://github.com/user-attachments/assets/aa2f3589-0f25-40fe-81e5-a3400d436afc

## Quick Links

- **[Developer Guide](how-to.md)** - Setup instructions and usage examples
- **[NN implementation](docs/training.md)** - The techniques and implementation of the NN.
  Slightly outdated

## Project Structure

```text
- `azul/game/` - Core game logic (state, actions, player boards, bag, tiles, scoring, constants)
- `azul/agents/` - Agent implementations (BaseAgent, RandomAgent, HumanAgent, NeuralAgent)
- `azul/env/` - Gymnasium environment (AzulEnv, observation encoding, reward shaping, opponent pool, vectorized env)
- `azul/models/` - Neural network architectures (SharedNetwork for policy+value)
- `azul/training/` - RL training pipeline (Trainer, ExperienceBuffer, Evaluator, checkpoints)
- `azul/tui/` - Terminal UI for interactive play (Textual app, widgets, colors)
- `azul/utils/` - Utilities (GameRecorder, GameReplayer)
- `scripts/` - CLI entry points (play_game, play_tui, replay_game, train_local, compare_checkpoints, inspect_tensorboard, visualize_network)
- `tests/` - Test suite organized by module
```

## Game Rules

The game follows standard Azul rules.
See [rules markdown](rules/EN-Azul-Rules.md) for complete documentation.

## License

This project is for educational and research purposes.
