# Azul Game Implementation with Reinforcement Learning Training

## Overview

Implement the Azul board game in Python and train an AI agent to play via self-play reinforcement learning using PyTorch. The system will support both local development (CPU) and Google Colab training (TPU/GPU within free quota).

## Project Structure

Legend: ✅ = implemented, ❌ = not yet implemented

```
/home/javier/repos/azul/
├── requirements.txt              # ✅ Core dependencies (numpy, pytorch)
├── requirements-dev.txt          # ✅ Dev dependencies (pytest, jupyter)
├── pyproject.toml                # ✅ Package configuration (replaced setup.py)
├── data/                         # ✅ Game data (gitignored)
│   └── games.db                  # ✅ SQLite database of recorded games
├── azul/                         # Main package
│   ├── game/                     # ✅ Core game logic (AI-independent)
│   │   ├── constants.py          # ✅ Tile colors, counts, board dimensions, GamePhase
│   │   ├── tile.py               # ✅ Tile enum and utilities
│   │   ├── player_board.py       # ✅ Pattern lines, wall, floor, scoring (includes all scoring logic)
│   │   ├── bag.py                # ✅ Tile bag with draw/refill
│   │   ├── state.py              # ✅ Complete game state (includes rules/validation logic)
│   │   └── action.py             # ✅ Action representation + ActionRegistry for RL
│   ├── env/                      # ✅ RL environment wrapper
│   │   ├── azul_env.py           # ✅ Gymnasium-style environment
│   │   ├── observation.py        # ✅ State → observation conversion
│   │   ├── reward.py             # ✅ Reward shaping
│   │   └── opponents.py          # ✅ Opponent policies for self-play
│   ├── agents/                   # AI agents
│   │   ├── base_agent.py         # ✅ Abstract agent interface
│   │   ├── random_agent.py       # ✅ Random baseline
│   │   ├── human_agent.py        # ✅ CLI human player
│   │   ├── neural_agent.py       # ✅ NN-based agent
│   │   └── heuristic_agent.py    # ❌ Rule-based baseline
│   ├── models/                   # ✅ Neural networks
│   │   └── shared_network.py     # ✅ Actor-critic architecture
│   ├── training/                 # ✅ RL training infrastructure (PPO)
│   │   ├── experience_buffer.py  # ✅ Experience buffer with GAE
│   │   ├── trainer.py            # ✅ PPO training orchestrator
│   │   ├── evaluator.py          # ✅ Model evaluation vs baselines
│   │   └── checkpoints.py        # ✅ Save/load checkpoints
│   └── utils/                    # Shared utilities
│       ├── game_recorder.py      # ✅ Game recording to SQLite
│       ├── game_replayer.py      # ✅ Deterministic game replay and validation
│       ├── schema.sql            # ✅ Database schema (games, turns, round_setups)
│       ├── logger.py             # ❌ Logging
│       ├── device.py             # ❌ CPU/GPU/TPU management
│       └── visualization.py      # ❌ ASCII game rendering (embedded in play_game.py)
├── scripts/                      # Executable scripts
│   ├── play_game.py              # ✅ Play games (human/AI) with ASCII visualization
│   ├── replay_game.py            # ✅ Replay recorded games with validation
│   ├── train_local.py            # ✅ Local PPO training with self-play
│   └── evaluate.py               # ❌ Model evaluation
├── notebooks/                    # ❌ Jupyter notebooks (empty)
│   └── colab_train.ipynb         # ❌ Colab training notebook
├── tests/                        # ✅ Unit tests (431 tests passing)
│   ├── test_game/                # ✅ Game logic tests (comprehensive)
│   ├── test_utils/               # ✅ GameRecorder/Replayer tests
│   ├── test_env/                 # ✅ Environment tests (90 tests)
│   └── test_agents/              # ❌ Agent tests (placeholder)
├── configs/                      # ❌ Config files (empty)
│   └── training_config.yaml      # ❌ Training hyperparameters
└── checkpoints/                  # ✅ Saved models (gitignored)
```

**Implementation Notes:**
- `rules.py` was not created as a separate file; validation logic is in `state.py`
- `scoring.py` was not created as a separate file; scoring logic is in `player_board.py`
- `factory.py` was not created; factories are `List[List[TileColor]]` in `state.py`
- `game.py` orchestrator was not created; game loop is in `scripts/play_game.py`
- `game_replayer.py` was added (not in original plan) for replay validation
- Training uses on-policy PPO with self-play (not offline learning from GameRecorder data)

## Critical Components

### 1. Game Implementation ✅ COMPLETE

**PlayerBoard** (`azul/game/player_board.py`) ✅
- 5 pattern lines (sizes 1-5, hold single color)
- 5x5 wall with fixed color positions
- 7-space floor line with penalties [-1,-1,-2,-2,-2,-3,-3]
- Scoring logic: tile adjacency (horizontal + vertical)
- End-game bonuses: horizontal lines (+2), vertical lines (+7), color sets (+10)

**GameState** (`azul/game/state.py`) ✅
- Track: factories (5/7/9 based on player count), center area, tile bag, discard pile
- Player boards (2-4 players)
- Current phase: FACTORY_OFFER | WALL_TILING | GAME_OVER
- Methods: `get_legal_actions()`, `apply_action()`, `is_terminal()`, `clone()`
- Includes all rules validation logic (no separate rules.py)

**Action** (`azul/game/action.py`) ✅
- Source: factory index (0-8) or center (-1)
- Tile color to pick (BLUE, YELLOW, RED, BLACK, WHITE)
- Target pattern line (0-4) or floor (-1)
- `ActionRegistry` class for discrete index conversion (RL-ready)
- Bidirectional conversion: `Action.from_index()` and `Action.to_index()`

**Rules Engine** (embedded in `azul/game/state.py`) ✅
- Generate legal actions from current state via `get_legal_actions()`
- Validate pattern line placement (color matching, wall constraints)
- Handle starting player marker pickup from center

**Scoring** (embedded in `azul/game/player_board.py`) ✅
- Tile placement: count adjacent tiles (horizontal + vertical)
- Floor penalties based on position
- End-game bonuses for complete lines and color sets

### 2. Game Recording ✅ COMPLETE

**GameRecorder** (`azul/utils/game_recorder.py`) ✅
- Record complete games from any agent type (human, random, heuristic, neural)
- Store per turn: (action_index, legal_mask, player_id, agent_type)
- Store per game: (num_players, seed, winners, final_scores)
- Store per round: factory tile distributions for deterministic replay
- **Storage**: SQLite database at `data/games.db` (gitignored)
- Integration with `scripts/play_game.py` via `--record` flag
- Database schema in `azul/utils/schema.sql` (3 tables: games, turns, round_setups)

**GameReplayer** (`azul/utils/game_replayer.py`) ✅
- Deterministic replay of recorded games
- Validates legal action masks match during replay
- Validates factory distributions at round starts
- Validates final scores and winners
- Detailed error reporting for debugging
- Useful for: replay analysis, training data validation, debugging

### 3. RL Environment ✅ COMPLETE

**AzulEnv** (`azul/env/azul_env.py`) ✅
- Gymnasium-style interface: `reset()`, `step(action)`, `get_legal_action_mask()`
- Configurable number of players (2-4), hero player, opponent policy
- Multi-player handling with automatic opponent turns

**ObservationBuilder** (`azul/env/observation.py`) ✅
- **Observation Space**: Dict space with ~476 float32 values
  - Factories: (9, 5) tile counts per factory (padded for variable player counts)
  - Center: (5,) tile counts per color
  - Hero board: pattern lines (5, 6), wall (5, 5), floor (7,), score (1,)
  - Opponent boards: pattern lines, walls, floors, scores (padded to 3 opponents)
  - Bag remaining: (5,) normalized tile counts
- Supports both Dict space and flattened Box space

**RewardCalculator** (`azul/env/reward.py`) ✅
- Terminal rewards: win (+1), loss (-1), tie (0)
- Per-turn score differential with configurable weight
- Fully configurable via RewardConfig dataclass

**OpponentPolicy** (`azul/env/opponents.py`) ✅
- RandomOpponent: uniform random action selection
- AgentOpponent: wrapper for BaseAgent implementations
- SelfPlayOpponent: uses policy function for self-play training

**Action Space**: Discrete(180-300) with legal action masking
- (num_factories + 1) × 5 colors × 6 targets

### 4. Neural Network ✅ COMPLETE

**AzulNetwork** (`azul/models/shared_network.py`) ✅
- **Architecture**: Modular encoder design with dual heads (actor-critic)
- **Encoders**: Separate MLPs for each observation component
  - Factories encoder: (9, 5) → 64 dims
  - Center encoder: (5) + starting_player(1) → 32 dims
  - Hero board encoder: pattern_lines + wall + floor + score → 128 dims
  - Opponents encoder: shared encoder per opponent with masked pooling → 96 dims
  - Metadata encoder: round + num_players → 16 dims
- **Shared Trunk**: Concat(336) → 256 → 256 (2 layers with ReLU)
- **Policy Head**: 256 → 300 action logits
- **Value Head**: 256 → 128 → 1 scalar state value
- **Size**: 320,845 parameters (within target, efficient for Colab)
- **Features**: Handles 2-4 player games, legal action masking, CPU/GPU support

**NeuralAgent** (`azul/agents/neural_agent.py`) ✅
- Extends BaseAgent interface
- Observation → tensor conversion with batch handling
- Legal action masking (always 300 logits, masks by game state)
- Temperature-controlled action selection (0=deterministic argmax, >0=stochastic sampling)
- Training interface: `select_action_with_values()` returns (action, logits, value)
- Gradient tracking enabled for PPO/A3C training

### 5. Training Infrastructure ✅ COMPLETE

**PPOTrainer** (`azul/training/trainer.py`) ✅
- **Algorithm**: PPO (Proximal Policy Optimization) with self-play
  - Clipped objective for stable updates (clip_epsilon=0.2)
  - GAE (Generalized Advantage Estimation) with lambda=0.95
  - Multiple epochs per batch (4 epochs, batch_size=256)
  - Gradient clipping (max_norm=0.5)
- **Training Loop**:
  1. Collect trajectories using current policy (2048 steps/iteration)
  2. Compute GAE advantages and returns
  3. Train for K epochs on collected data
  4. Update opponent network every 100 iterations
  5. Evaluate vs baselines every 50 iterations
  6. Save checkpoints every 100 iterations
- **Self-Play**: Opponent network is lagged copy, updated periodically
- **Metrics**: Win rate, episode length, policy/value losses, entropy, clip fraction

**ExperienceBuffer** (`azul/training/experience_buffer.py`) ✅
- Stores trajectory data for one PPO iteration
- Implements GAE (Generalized Advantage Estimation)
- Advantage normalization for stability
- Efficient numpy storage, converts to tensors on-demand
- Yields minibatches with observations, actions, log_probs, advantages, returns

**Evaluator** (`azul/training/evaluator.py`) ✅
- Temperature-controlled evaluation (0=deterministic, >0=stochastic)
- Evaluates vs RandomOpponent (baseline competence test)
- Evaluates vs self-play (all players use same network)
- Metrics: win_rate, mean_reward, mean_score, episode_length

**CheckpointManager** (`azul/training/checkpoints.py`) ✅
- Saves: network, optimizer, opponent network, config, metrics, iteration
- Auto-cleanup (keeps max 5 checkpoints)
- Atomic writes to prevent corruption
- Local: `/home/javier/repos/azul/checkpoints/`
- Resume training from checkpoint with full state restoration

**Training Script** (`scripts/train_local.py`) ✅
- CLI with comprehensive argument parsing
- Auto-detects CUDA availability (CPU/GPU)
- Resume support: `--resume checkpoints/checkpoint_NNNNNN.pt`
- Graceful KeyboardInterrupt handling (saves checkpoint before exit)
- Configurable hyperparameters: lr, gamma, clip_epsilon, batch_size, etc.

### 6. Colab Integration ❌ NOT STARTED

**Device Management** (`azul/utils/device.py`) - TO BE IMPLEMENTED
```python
def get_device(prefer_gpu=True, prefer_tpu=False):
    # Auto-detect: TPU → GPU → CPU
    # Works seamlessly in both environments
```

**Colab Notebook** (`notebooks/colab_train.ipynb`) - TO BE IMPLEMENTED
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

### Phase 1: Core Game Engine ✅ COMPLETE
**Goal**: Playable game with random agents

1. ✅ Setup project (directory structure, requirements, pyproject.toml)
2. ✅ Implement constants, tile enum
3. ✅ **Implement PlayerBoard** (pattern lines, wall, floor, scoring)
4. ✅ Implement TileBag (draw, refill from discard)
5. ✅ **Implement GameState** (factories, center, state transitions)
6. ✅ **Implement Action and Rules** (validation, legal moves via ActionRegistry)
7. ✅ Implement Game orchestrator (in play_game.py)
8. ✅ Create RandomAgent
9. ✅ Create play_game.py script with ASCII visualization
10. ✅ Implement GameRecorder (SQLite-based game recording)
11. ✅ Add `--record` flag to play_game.py script
12. ✅ Add `data/` to .gitignore
13. ✅ **Write unit tests** (PlayerBoard, GameState, Action, Bag - 341 tests passing)
14. ✅ Create HumanAgent (moved from Phase 2)
15. ✅ Implement GameReplayer for replay validation (bonus)
16. ✅ Create replay_game.py script (bonus)

**Milestone**: ✅ ACHIEVED - Run complete games with 2-4 players via `python scripts/play_game.py --record`

### Phase 2: RL Environment ✅ COMPLETE
**Goal**: Training-ready environment

1. ✅ Design observation representation (ObservationBuilder)
2. ✅ **Implement AzulEnv** (Gymnasium interface, observation, reward, action masking)
3. ✅ Test environment with random agent (90 tests passing in test_env/)
4. ✅ ~~Create HumanAgent for manual testing~~ (completed in Phase 1)
5. ✅ ~~Test by playing human vs random~~ (working via `--human` flag)
6. ✅ Implement opponent policies (RandomOpponent, AgentOpponent, SelfPlayOpponent)

**Milestone**: ✅ ACHIEVED - Gymnasium-compatible environment ready for RL training

### Phase 3: Neural Network & Training Infrastructure ✅ COMPLETE
**Goal**: First trained model

1. ✅ **Implement AzulNetwork** (encoder + policy/value heads - 320K params)
2. ✅ Implement NeuralAgent (action selection from logits)
3. ✅ Implement ExperienceBuffer (GAE computation, trajectory storage)
4. ✅ **Implement PPOTrainer** (PPO with self-play)
5. ✅ Create train_local.py script (CLI with resume support)
6. ✅ Run training tests (smoke test passes, ready for full training)

**Milestone**: ✅ ACHIEVED - Training infrastructure complete, smoke test successful
**Results**: Win rate vs random: 95-100% after just 10 iterations

### Phase 4: Full Training & Colab Integration 🚧 IN PROGRESS
**Goal**: Production training pipeline

1. ✅ Upgrade Trainer to PPO (clipped objective, GAE)
2. ❌ **Create Colab notebook** (setup, TPU/GPU config, Drive mounting)
3. ✅ Add Evaluator (win rate vs baselines)
4. ✅ Optimize training (batching, checkpointing)
5. ❌ **Run full training** (5K-10K iterations locally or Colab)

**Milestone**: Model beats random >80% win rate
**Status**: Training infrastructure ready, need to run full training or create Colab notebook

### Phase 5: Polish & Evaluation ❌ NOT STARTED
**Goal**: Production-ready system

1. ❌ Implement HeuristicAgent (rule-based strategy)
2. ❌ Improve visualization
3. ❌ Documentation (README, training guide)
4. ❌ Hyperparameter tuning
5. ❌ Final evaluation (vs heuristic, multi-player)

**Milestone**: Deliverable AI that plays competently

## Key Design Decisions

1. **Modular Game Logic**: Game code independent of AI (easier testing, reusable)
2. **Action Masking**: Use legal action masks (more efficient than penalties)
3. **Structured Observations**: Preserve spatial structure for CNNs
4. **Self-Play**: Train via self-play (no labeled data needed)
5. **PPO Algorithm**: Stable, sample-efficient, well-proven
6. **Dual Environment**: Works locally (dev/test) and Colab (training)

## Critical Files (Priority Order)

**Implemented:**
1. `azul/game/state.py` - Core game state + rules validation (348 lines) ✅
2. `azul/game/player_board.py` - Player board logic & scoring (398 lines) ✅
3. `azul/game/action.py` - Action representation & ActionRegistry (248 lines) ✅
4. `azul/utils/game_recorder.py` - Game recording to SQLite (343 lines) ✅
5. `azul/utils/game_replayer.py` - Deterministic replay validation (303 lines) ✅
6. `azul/env/azul_env.py` - Gymnasium RL environment (250 lines) ✅
7. `azul/env/observation.py` - Observation builder (265 lines) ✅
8. `azul/env/reward.py` - Reward calculator (90 lines) ✅
9. `azul/env/opponents.py` - Opponent policies (115 lines) ✅
10. `azul/models/shared_network.py` - Actor-critic neural network (360 lines) ✅
11. `azul/agents/neural_agent.py` - NN-based agent with training interface (240 lines) ✅

**Implemented (Training):**
12. `azul/training/trainer.py` - PPO training orchestrator (520 lines) ✅
13. `azul/training/experience_buffer.py` - Experience buffer with GAE (210 lines) ✅
14. `azul/training/checkpoints.py` - Checkpoint manager (135 lines) ✅
15. `azul/training/evaluator.py` - Agent evaluator (270 lines) ✅
16. `scripts/train_local.py` - Training CLI script (180 lines) ✅

## Testing Strategy

**High Priority Unit Tests** ✅ IMPLEMENTED (431 tests passing):
- ✅ PlayerBoard: Pattern line placement, wall placement, scoring, bonuses (50+ tests)
- ✅ GameState: State transitions, legal actions, cloning (50+ tests)
- ✅ Action: ActionRegistry encoding/decoding, bidirectional conversion (30+ tests)
- ✅ Bag: Tile drawing, refill from discard (20+ tests)
- ✅ Integration: Full game scenarios (20+ tests)
- ✅ Environment: AzulEnv, observation, reward, opponents (90 tests)
- ✅ GameReplayer: Replay validation (10+ tests)

**Test Files:**
- `tests/test_game/test_player_board.py` (1,167 lines)
- `tests/test_game/test_state.py` (1,182 lines)
- `tests/test_game/test_action.py` (681 lines)
- `tests/test_game/test_bag.py` (257 lines)
- `tests/test_game/test_integration.py` (603 lines)
- `tests/test_utils/test_replayer.py` (200+ lines)
- `tests/test_env/test_azul_env.py` (430+ lines)
- `tests/test_env/test_observation.py` (260+ lines)
- `tests/test_env/test_reward.py` (150+ lines)
- `tests/test_env/test_opponents.py` (120+ lines)

**Coverage Status**: >80% on game/ and env/ modules ✅ (achieved)

## Expected Outcomes

With ~10K training iterations on free Colab:
- Win rate vs random: >90%
- Decent strategic play (complete lines, avoid floor penalties)
- May not discover advanced strategies (perfect tile counting)
- Good enough for enjoyable games

**Preliminary Results** (after smoke test):
- Win rate vs random: 95-100% after just 10 iterations (very promising!)
- Training infrastructure validated and working correctly
- Ready for full-scale training runs

## Training Estimates

- Games/iteration: 500
- Time/iteration: ~10-30 seconds (Colab GPU)
- 10K iterations: ~30-80 hours (split across sessions)
- Strategy: Multiple 2-3 hour sessions with checkpoint resuming
