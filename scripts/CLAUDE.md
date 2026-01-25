# scripts/

Scripts for playing, training, and analyzing Azul games.

## Scripts

### play_game.py

Play Azul games with configurable agents (random, human, or neural network). Supports `--help`.

### play_tui.py

Terminal UI for playing Azul interactively. Supports `--help`.

### replay_game.py

Replay and validate a recorded game from the database. Supports `--help`.

Required: `--game-id`

### train_local.py

Train the Azul RL agent using PPO with self-play. Supports `--help`.

### compare_checkpoints.py

Compare neural network checkpoints through round-robin tournament play. Supports `--help`.

Required: `--checkpoints`, `--episodes`

### inspect_tensorboard.py

Inspect TensorBoard metrics from training runs.

```bash
python scripts/inspect_tensorboard.py [EVENT_FILE_PATH]
```

If no path is provided, searches for the latest event file in `runs/`.

### visualize_network.py

Generate a visual diagram of the AzulNetwork architecture using torchview.

```bash
python scripts/visualize_network.py
```

Outputs `azul_network_architecture.gv.png` in the current directory.

### human_vs_ai_stats.sh

Show human vs AI win statistics grouped by AI checkpoint.

```bash
./scripts/human_vs_ai_stats.sh [DB_PATH]
```

Default DB path: `data/games.db`
