# azul/ Package

Core implementation of the Azul board game and RL infrastructure.

## Directories

- **game/** - Game engine: state machine, actions, player boards, tiles, bag, scoring, constants (wall pattern)
- **agents/** - Agent implementations: `BaseAgent` (abstract), `RandomAgent`, `HumanAgent`, `NeuralAgent`
- **env/** - Gymnasium environment: `AzulEnv`, observation encoding, reward shaping, opponent wrappers, vectorized env
- **models/** - Neural network architectures: shared backbone for policy/value heads
- **training/** - RL training loop: `Trainer`, experience buffer, checkpointing, evaluation
- **utils/** - SQLite game recording (`GameRecorder`) and replay utilities
- **tui/** - Textual-based terminal UI for interactive play
