# Azul Game Implementation with Reinforcement Learning Training

## Overview

Implement the Azul board game in Python and train an AI agent to play via self-play reinforcement learning using PyTorch. The system will support both local development (CPU) and Google Colab training (TPU/GPU within free quota).

## Project Structure

```
/home/javier/repos/azul/
├── requirements.txt              # Core dependencies (numpy, pytorch)
├── requirements-dev.txt          # Dev dependencies (pytest, jupyter)
├── setup.py                      # Package installation
├── data/                         # Game data (gitignored)
│   └── games.db                  # SQLite database of recorded games
├── azul/                         # Main package
│   ├── game/                     # Core game logic (AI-independent)
│   │   ├── constants.py          # Tile colors, counts, board dimensions
│   │   ├── tile.py               # Tile enum and utilities
│   │   ├── player_board.py       # Pattern lines, wall, floor, scoring
│   │   ├── bag.py                # Tile bag with draw/refill
│   │   ├── factory.py            # Factory display management
│   │   ├── state.py              # Complete game state
│   │   ├── action.py             # Action representation
│   │   ├── rules.py              # Action validation, legal moves
│   │   ├── scoring.py            # All scoring calculations
│   │   └── game.py               # Game orchestrator (main loop)
│   ├── env/                      # RL environment wrapper
│   │   ├── azul_env.py           # Gym-style environment
│   │   ├── observation.py        # State → observation conversion
│   │   └── reward.py             # Reward shaping
│   ├── agents/                   # AI agents
│   │   ├── base_agent.py         # Abstract agent interface
│   │   ├── random_agent.py       # Random baseline
│   │   ├── human_agent.py        # CLI human player
│   │   ├── neural_agent.py       # NN-based agent
│   │   └── heuristic_agent.py    # Rule-based baseline
│   ├── models/                   # Neural networks
│   │   └── shared_network.py     # Actor-critic architecture
│   ├── training/                 # RL training infrastructure
│   │   ├── experience_buffer.py  # Replay buffer
│   │   ├── trainer.py            # Training orchestrator
│   │   ├── evaluator.py          # Model evaluation
│   │   └── checkpoints.py        # Save/load models
│   └── utils/                    # Shared utilities
│       ├── logger.py             # Logging
│       ├── device.py             # CPU/GPU/TPU management
│       ├── visualization.py      # ASCII game rendering
│       └── game_recorder.py      # Game recording to SQLite
├── scripts/                      # Executable scripts
│   ├── play_game.py              # Play games (human/AI)
│   ├── train_local.py            # Local training
│   └── evaluate.py               # Model evaluation
├── notebooks/                    # Jupyter notebooks
│   └── colab_train.ipynb         # Colab training notebook
├── tests/                        # Unit tests
│   ├── test_game/                # Game logic tests
│   └── test_env/                 # Environment tests
├── configs/                      # Config files
│   └── training_config.yaml      # Training hyperparameters
└── checkpoints/                  # Saved models (gitignored)
```

## Critical Components

### 1. Game Implementation

**PlayerBoard** (`azul/game/player_board.py`)
- 5 pattern lines (sizes 1-5, hold single color)
- 5x5 wall with fixed color positions
- 7-space floor line with penalties [-1,-1,-2,-2,-2,-3,-3]
- Scoring logic: tile adjacency (horizontal + vertical)
- End-game bonuses: horizontal lines (+2), vertical lines (+7), color sets (+10)

**GameState** (`azul/game/state.py`)
- Track: factories (5/7/9 based on player count), center area, tile bag, discard pile
- Player boards (2-4 players)
- Current phase: FACTORY_OFFER | WALL_TILING | GAME_OVER
- Methods: `get_legal_actions()`, `apply_action()`, `is_terminal()`, `clone()`

**Action** (`azul/game/action.py`)
- Source: factory index (0-8) or center (-1)
- Tile color to pick (BLUE, YELLOW, RED, BLACK, WHITE)
- Target pattern line (0-4) or floor (-1)
- Convert to/from discrete index for neural network

**Rules Engine** (`azul/game/rules.py`)
- Generate legal actions from current state
- Validate pattern line placement (color matching, wall constraints)
- Handle starting player marker pickup from center

**Scoring** (`azul/game/scoring.py`)
- Tile placement: count adjacent tiles (horizontal + vertical)
- Floor penalties based on position
- End-game bonuses for complete lines and color sets

### 2. RL Environment

**AzulEnv** (`azul/env/azul_env.py`)
- Gym-style interface: `reset()`, `step(action)`, `get_legal_actions()`
- **Observation Space**: Multi-part structure
  - Factories: (num_factories, 5) one-hot per color
  - Center: (max_size, 5) one-hot per color
  - Player boards: pattern lines, wall, floor, score (repeated for all players)
  - Bag state: approximate tile counts
- **Action Space**: Discrete(~300) with legal action masking
  - (num_sources) × (5 colors) × (6 targets)
- **Reward**: Score differential + shaped rewards for line completion, floor avoidance

### 3. Game Recording

**GameRecorder** (`azul/utils/game_recorder.py`)
- Record complete games from any agent type (human, random, heuristic, neural)
- Store: (state, action, legal_mask, player_id, agent_type) for each turn
- **Storage**: SQLite database at `data/games.db` (gitignored)
- Integration with `scripts/play_game.py` via `--record` flag
- Useful for: replay analysis, training data generation, debugging

### 4. Neural Network

**AzulNetwork** (`azul/models/shared_network.py`)
- **Architecture**: Shared encoder + dual heads (actor-critic)
- **Encoder**: Process observation components
  - Factories/center: MLP or Conv1D
  - Wall: CNN for spatial relationships
  - Combine features via concatenation or attention
- **Policy Head**: Output action logits (masked by legal actions)
- **Value Head**: Output scalar state value
- **Size**: ~500K-2M parameters (modest for fast training)

### 5. Training Infrastructure

**Trainer** (`azul/training/trainer.py`)
- Loads recorded games from `data/games.db` via GameRecorder
- **Algorithm**: Start with PPO (Proximal Policy Optimization)
  - Clipped objective for stable updates
  - GAE (Generalized Advantage Estimation)
  - Multiple epochs per batch
- **Training Loop**:
  1. Load N games from GameRecorder (~500/iteration)
  2. Compute returns and advantages
  3. Update model for K epochs
  4. Evaluate vs baselines periodically
  5. Save checkpoints
- **Metrics**: Win rate, average score, loss curves

**Checkpointing** (`azul/training/checkpoints.py`)
- Save: model weights, optimizer state, iteration, metrics, config
- Local: `/home/javier/repos/azul/checkpoints/`
- Colab: Google Drive mounted (`/content/drive/MyDrive/azul_checkpoints/`)
- Resume training from checkpoint

### 6. Colab Integration

**Device Management** (`azul/utils/device.py`)
```python
def get_device(prefer_gpu=True, prefer_tpu=False):
    # Auto-detect: TPU → GPU → CPU
    # Works seamlessly in both environments
```

**Colab Notebook** (`notebooks/colab_train.ipynb`)
- Setup: Clone repo, install package, mount Drive
- Configure TPU/GPU
- Load checkpoint (if resuming)
- Train with progress bars
- Auto-save every 15-30 min (session timeout protection)
- Export final model

**Resource Management** (Free Colab Constraints)
- Session timeout: Save frequently
- RAM limits: Clear buffer periodically, batch size 32-64
- Training: ~30-80 hours for 10K iterations across multiple sessions

## Implementation Phases

### Phase 1: Core Game Engine
**Goal**: Playable game with random agents

1. Setup project (directory structure, requirements, setup.py)
2. Implement constants, tile enum
3. **Implement PlayerBoard** (pattern lines, wall, floor, scoring)
4. Implement TileBag (draw, refill from discard)
5. **Implement GameState** (factories, center, state transitions)
6. **Implement Action and Rules** (validation, legal moves)
7. Implement Game orchestrator (factory offer → wall tiling → prepare round)
8. Create RandomAgent
9. Create play_game.py script with ASCII visualization
10. Implement GameRecorder (SQLite-based game recording)
11. Add `--record` flag to play_game.py script
12. Add `data/` to .gitignore
13. **Write unit tests** (PlayerBoard, GameState, Rules, Scoring)

**Milestone**: Run complete games with 2 random agents via `python scripts/play_game.py --record`

### Phase 2: RL Environment
**Goal**: Training-ready environment

1. Design observation representation (ObservationBuilder)
2. **Implement AzulEnv** (Gym interface, observation, reward, action masking)
3. Test environment with random agent
4. Create HumanAgent for manual testing
5. Test by playing human vs random

**Milestone**: Collect experiences from random agents

### Phase 3: Neural Network & Basic Training
**Goal**: First trained model

1. **Implement AzulNetwork** (encoder + policy/value heads)
2. Implement NeuralAgent (action selection from logits)
3. Implement ExperienceBuffer (uses GameRecorder for data)
4. **Implement basic Trainer** (policy gradient)
5. Create train_local.py script
6. Run short training test (100-1000 iterations locally)

**Milestone**: Trained model improves over random baseline

### Phase 4: PPO & Colab Integration
**Goal**: Production training pipeline

1. Upgrade Trainer to PPO (clipped objective, GAE)
2. **Create Colab notebook** (setup, TPU config, Drive mounting)
3. Add Evaluator (win rate vs baselines)
4. Optimize training (batching, checkpointing)
5. **Run full training on Colab** (5K-10K iterations)

**Milestone**: Model beats random >80% win rate

### Phase 5: Polish & Evaluation
**Goal**: Production-ready system

1. Implement HeuristicAgent (rule-based strategy)
2. Improve visualization
3. Documentation (README, training guide)
4. Hyperparameter tuning
5. Final evaluation (vs heuristic, multi-player)

**Milestone**: Deliverable AI that plays competently

## Key Design Decisions

1. **Modular Game Logic**: Game code independent of AI (easier testing, reusable)
2. **Action Masking**: Use legal action masks (more efficient than penalties)
3. **Structured Observations**: Preserve spatial structure for CNNs
4. **Self-Play**: Train via self-play (no labeled data needed)
5. **PPO Algorithm**: Stable, sample-efficient, well-proven
6. **Dual Environment**: Works locally (dev/test) and Colab (training)

## Critical Files (Priority Order)

1. `/home/javier/repos/azul/azul/game/state.py` - Core game state
2. `/home/javier/repos/azul/azul/game/player_board.py` - Player board logic & scoring
3. `/home/javier/repos/azul/azul/game/rules.py` - Action validation
4. `/home/javier/repos/azul/azul/env/azul_env.py` - RL environment
5. `/home/javier/repos/azul/azul/models/shared_network.py` - Neural network

## Testing Strategy

**High Priority Unit Tests**:
- PlayerBoard: Pattern line placement, wall placement, scoring, bonuses
- GameState: State transitions, legal actions, cloning
- Rules: All validation logic, edge cases
- Scoring: All scenarios from rules document
- Bag/Factory: Tile drawing, refill

**Coverage Target**: >80% on game/ module

## Expected Outcomes

With ~10K training iterations on free Colab:
- Win rate vs random: >90%
- Decent strategic play (complete lines, avoid floor penalties)
- May not discover advanced strategies (perfect tile counting)
- Good enough for enjoyable games

## Training Estimates

- Games/iteration: 500
- Time/iteration: ~10-30 seconds (Colab GPU)
- 10K iterations: ~30-80 hours (split across sessions)
- Strategy: Multiple 2-3 hour sessions with checkpoint resuming
