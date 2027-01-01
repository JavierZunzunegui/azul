# PPO Training Infrastructure for Azul RL Agent

## Overview

Implement the complete training infrastructure (Section 5 from docs/plan.md) using PPO (Proximal Policy Optimization) algorithm with self-play opponents.
This will enable training the existing AzulNetwork (320K params, actor-critic architecture) to play Azul competitively.

**Network Architecture**: Run [`scripts/visualize_network.py`](../scripts/visualize_network.py) to generate a visual diagram of the AzulNetwork structure showing all encoder branches, the shared trunk, and policy/value heads.

## User Requirements (Confirmed)

- **Algorithm**: PPO (Proximal Policy Optimization) - stable, sample-efficient, industry standard
- **Data Collection**: On-policy - generate fresh game trajectories each iteration using current policy
- **Opponents**: Self-play from the start - network plays against itself (lagged copy)
- **Checkpointing**: Every 100 iterations
- **Evaluation**: Every 50 iterations against random baseline

## Architecture

The training system consists of 5 components:

```text
PPOTrainer (main orchestrator)
├── ExperienceBuffer (stores trajectories, computes GAE)
├── CheckpointManager (save/load checkpoints)
├── Evaluator (evaluate vs baselines)
└── AzulEnv (with SelfPlayOpponent)
```

## Components to Implement

### 1. ExperienceBuffer (`azul/training/experience_buffer.py`)

**Purpose**: Store trajectory data for one PPO iteration and compute advantages.

**Key Classes**:

- `Experience`: Dataclass storing (obs, action, log_prob, value, reward, done, legal_mask)
- `ExperienceBuffer`: Stores experiences, computes GAE, yields batches

**Key Methods**:

- `add(exp)`: Add single experience
- `compute_returns_and_advantages(last_value, gamma=0.99, gae_lambda=0.95)`: Compute GAE
  - Implements: δ_t = r_t + γ*V(s_{t+1}) - V(s_t), A_t = Σ(γλ)^l * δ_{t+l}
- `get_batches(batch_size, shuffle=True)`: Yield minibatches with keys:
  - 'observations': Dict of tensors (batch, ...)
  - 'actions', 'old_log_probs', 'advantages', 'returns', 'legal_masks'
- `clear()`: Clear for next iteration

**Design Notes**:

- Store numpy arrays, convert to tensors on-demand
- Dict observations preserved until batch time
- ~2048 steps × 2KB = 4MB per iteration (minimal memory)

### 2. PPOTrainer (`azul/training/trainer.py`)

**Purpose**: Main PPO training loop with self-play.

**Key Classes**:

- `PPOConfig`: Dataclass with all hyperparameters (learning_rate, gamma, clip_epsilon, etc.)
- `PPOTrainer`: Orchestrates training

**Key Methods**:

- `__init__`: Initialize network, optimizer, env with SelfPlayOpponent, opponent_network (clone)
- `train()`: Main loop - collect → compute advantages → train → evaluate → checkpoint
- `_collect_trajectories()`: Play games using current policy, store in buffer
  - Returns metrics: mean_episode_reward, win_rate, episode_length
- `_train_epochs()`: Train for K epochs (default 4) on collected data
  - PPO loss: `policy_loss + value_loss_coef * value_loss + entropy_coef * entropy_loss`
  - Policy loss: `-min(ratio * adv, clip(ratio, 1±ε) * adv)`
  - Value loss: MSE(values, returns)
  - Gradient clipping: max_grad_norm=0.5
  - Returns metrics: policy_loss, value_loss, entropy, clip_fraction
- `_update_opponent()`: Copy current network to opponent (every 100 iterations)
- `_create_env()`: Create AzulEnv with SelfPlayOpponent using opponent_network

**Self-Play Implementation**:

```python
def policy_fn(state, legal_mask):
    obs = obs_builder.build(state, hero_player)
    obs_tensors = dict_to_tensors(obs)
    with torch.no_grad():
        logits, _ = opponent_network(obs_tensors)
        logits[~legal_mask] = -inf
        probs = softmax(logits)
        action_idx = sample(probs)
    return action_idx

opponent = SelfPlayOpponent(policy_fn, num_factories)
env = AzulEnv(..., opponent_policy=opponent)
```

**Default Hyperparameters**:

```python
learning_rate = 3e-4
gamma = 0.99                    # Discount factor
gae_lambda = 0.95               # GAE parameter
clip_epsilon = 0.2              # PPO clipping range
value_loss_coef = 0.5           # Value loss weight
entropy_coef = 0.01             # Entropy bonus
max_grad_norm = 0.5             # Gradient clipping
steps_per_iteration = 2048      # ~1-2 games
num_epochs = 4                  # Training epochs per iteration
batch_size = 256                # Minibatch size
opponent_update_freq = 100      # Update opponent every N iters
```

### 3. CheckpointManager (`azul/training/checkpoints.py`)

**Purpose**: Save/load training checkpoints with auto-cleanup.

**Key Methods**:

- `save_checkpoint(iteration, network, optimizer, config, metrics)`:
  - Save to `checkpoints/checkpoint_{iteration:06d}.pt`
  - Checkpoint dict: network_state_dict, optimizer_state_dict, config, metrics, timestamp
  - Auto-cleanup old checkpoints (keep max 5)
- `load_checkpoint(path, network, optimizer)`: Load checkpoint, return (iteration, config, metrics)
- `get_latest_checkpoint()`: Find most recent checkpoint

### 4. Evaluator (`azul/training/evaluator.py`)

**Purpose**: Evaluate agent performance vs baselines.

**Key Methods**:

- `evaluate(network, num_episodes=20)`: Run evaluation, return metrics
  - Evaluates vs RandomOpponent
  - Evaluates vs self (all players use same network)
  - Temperature-controlled action selection (default: deterministic)
- `_evaluate_vs_opponent(network, opponent, num_episodes, name)`:
  - Returns: win_rate, mean_reward, mean_score
  - Metrics keys: `eval/win_rate_vs_{name}`, `eval/mean_reward_vs_{name}`, etc.

### 5. Training Script (`scripts/train_local.py`)

**Purpose**: CLI entry point for training.

**Key Features**:

- Comprehensive CLI arguments (--iterations, --lr, --batch-size, --players, --resume, etc.)
- Auto-detect CUDA: `device = "cuda" if torch.cuda.is_available() else "cpu"`
- Create components: network, config, trainer, checkpoint_manager, evaluator
- Resume support: `--resume checkpoints/checkpoint_000500.pt`
- Graceful interrupt handling: catch KeyboardInterrupt, save checkpoint before exit
- Print training summary before starting

**Example Usage**:

```bash
# Start training
python scripts/train_local.py --players 2 --iterations 10000

# Resume from checkpoint
python scripts/train_local.py --resume checkpoints/checkpoint_001000.pt

# Custom hyperparameters
python scripts/train_local.py --lr 1e-4 --batch-size 512 --clip-epsilon 0.15
```

## Implementation Order

1. **ExperienceBuffer**
   - Implement Experience dataclass
   - Implement buffer with add/clear methods
   - Implement GAE computation (critical algorithm)
   - Implement batch generator
   - Write unit tests

2. **CheckpointManager**
   - Implement save/load functionality
   - Implement auto-cleanup
   - Test save/restore cycle

3. **Evaluator**
   - Implement evaluation vs RandomOpponent
   - Implement self-play evaluation
   - Temperature-controlled action selection (0=deterministic, >0=stochastic)
   - Test evaluation metrics

4. **PPOTrainer**
   - Implement PPOConfig dataclass
   - Implement `__init__` and component creation
   - Implement _create_env with SelfPlayOpponent
   - Implement _collect_trajectories
   - Implement _train_epochs with PPO loss
   - Implement _update_opponent
   - Implement metrics logging
   - Main train() loop

5. **Training Script**
   - CLI argument parsing
   - Component initialization
   - Training loop with progress bars
   - Interrupt handling
   - Resume support

6. **Testing & Validation**
   - Unit tests for ExperienceBuffer
   - Integration test: 10 iteration training run
   - Verify checkpoint save/load works
   - Verify metrics are logged correctly
   - Memory profiling

## Critical Files

**New Files to Create**:

1. `azul/training/__init__.py` - Package init (exports)
2. `azul/training/experience_buffer.py` - Experience storage and GAE
3. `azul/training/trainer.py` - PPO trainer
4. `azul/training/checkpoints.py` - Checkpoint manager
5. `azul/training/evaluator.py` - Agent evaluator
6. `scripts/train_local.py` - Training entry point

**Existing Files Referenced** (no changes needed):

- `azul/models/shared_network.py` - AzulNetwork (actor-critic, 320K params)
- `azul/agents/neural_agent.py` - NeuralAgent with select_action_with_values()
- `azul/env/azul_env.py` - Gymnasium environment
- `azul/env/observation.py` - ObservationBuilder
- `azul/env/reward.py` - RewardCalculator
- `azul/env/opponents.py` - SelfPlayOpponent, RandomOpponent
- `azul/game/constants.py` - FACTORIES_BY_PLAYER_COUNT

## Key Integration Points

### 1. Network Interface

- Use `network(obs_dict)` → returns (logits, value)
- Input: Dict of tensors with batch dimension
- Output: logits (batch, 300), value (batch, 1)

### 2. NeuralAgent for Training

- Use `select_action_with_values()` → returns (action, masked_logits, value)
- Keeps gradients enabled (not used in trainer, but available)
- For training, manually forward through network instead

### 3. SelfPlayOpponent

- Takes `policy_fn: Callable[[GameState, np.ndarray], int]`
- Policy function uses opponent_network (lagged copy)
- Update opponent every 100 iterations via `load_state_dict()`

### 4. ObservationBuilder

- Use `obs_builder.build(state, player_id)` → dict of numpy arrays
- Convert to tensors: `{k: torch.from_numpy(v).unsqueeze(0).to(device) for k, v in obs.items()}`

### 5. AzulEnv

- `env.reset()` → (obs, info) where info['legal_actions'] is boolean mask
- `env.step(action_idx)` → (obs, reward, terminated, truncated, info)
- Automatically handles opponent turns
- info['hero_won'] indicates if hero won

## Metrics Tracked

**Collection Metrics** (every iteration):

- `collect/mean_episode_reward`: Average episode reward
- `collect/mean_episode_length`: Average turns per game
- `collect/win_rate`: Win rate during training (vs lagged self)
- `collect/episodes`: Number of episodes completed

**Training Metrics** (every iteration):

- `train/policy_loss`: PPO policy loss
- `train/value_loss`: Value function loss
- `train/entropy`: Policy entropy (exploration measure)
- `train/clip_fraction`: Fraction of updates clipped (diagnostic)
- `train/learning_rate`: Current LR

**Evaluation Metrics** (every 50 iterations):

- `eval/win_rate_vs_random`: Win rate vs random opponent
- `eval/mean_reward_vs_random`: Average reward vs random
- `eval/mean_score_vs_random`: Average final score vs random
- `eval/win_rate_vs_self`: Win rate in self-play (should be ~0.5)
- `eval/mean_reward_vs_self`: Average reward in self-play
- `eval/mean_score_vs_self`: Average score in self-play

**Progress Metrics**:

- `iteration`: Current iteration number
- `total_steps`: Total environment steps taken

## Verification Plan

After implementation, verify end-to-end:

1. **Smoke Test** (10 iterations):

   ```bash
   python scripts/train_local.py --iterations 10 --steps-per-iter 512 --batch-size 64
   ```

   - Should complete without errors
   - Should print metrics each iteration
   - Should create checkpoints/

2. **Checkpoint Resume Test**:

   ```bash
   # Train for 5 iterations
   python scripts/train_local.py --iterations 5

   # Resume and train 5 more
   python scripts/train_local.py --iterations 10 --resume checkpoints/checkpoint_000005.pt
   ```

   - Should load checkpoint and continue from iteration 5
   - Should reach iteration 10

3. **Evaluation Test**:
   - Check that `eval/win_rate_vs_random` appears at iterations 50, 100, etc.
   - Initial win rate should be ~0.5 (random network)
   - Win rate should improve over time

4. **Memory Test**:
   - Monitor memory usage during training
   - Should stay stable (no memory leaks)
   - Peak memory: ~500MB for network + buffer

5. **Longer Training** (100 iterations):

   ```bash
   python scripts/train_local.py --iterations 100 --players 2
   ```

   - Should see policy/value losses decrease
   - Should see win rate vs random increase above 0.5

## Expected Behavior

**Initial Training (iterations 0-100)**:

- Win rate vs random: ~0.5 → 0.6-0.7
- Policy loss: decreases from ~1.0 to ~0.3-0.5
- Value loss: decreases from high variance to stable
- Entropy: gradually decreases (more deterministic policy)

**Mid Training (iterations 100-1000)**:

- Win rate vs random: 0.7 → 0.8-0.9
- Policy should learn basic strategies (avoid floor, complete lines)

**Full Training (iterations 1000-10000)**:

- Win rate vs random: 0.9+
- Policy should show strategic tile selection
- May plateau around 90-95% (random occasionally gets lucky)

## Notes

- Training generates fresh games each iteration (on-policy), so no need to load pre-recorded games from database
- Opponent network is updated every 100 iterations to prevent learning from stale policy
- Self-play creates curriculum: as agent improves, opponent improves too
- PPO's clipped objective prevents destructively large policy updates
- GAE reduces variance in advantage estimates for stable learning
- All components are modular and testable independently
