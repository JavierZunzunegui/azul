---
allowed-tools: Bash(ls:*), Bash(python scripts/inspect_tensorboard.py:*)
description: Analyze metrics from recent training runs
---

# Analyze Training

## Context

Available training runs:

!`ls -al runs/`

## Your task

Analyze the TensorBoard metrics from the two most recent training runs.

1. Identify the two most recent event files from the runs/ directory listing above
2. Run `python scripts/inspect_tensorboard.py <event_file>` for each of the two most recent runs
3. Compare the metrics between runs and report:

### Metrics Assessment

For each metric, classify as:

- **Healthy**: Improving or stable in expected range
- **Warning**: Trending in concerning direction
- **Critical**: Requires immediate attention

Key metrics to evaluate:

- `collect/win_rate`: Should be ~50% or above in self-play
- `collect/mean_episode_reward`: Should be positive/improving
- `train/entropy`: Should be stable (0.8-1.5 range typical)
- `train/kl_divergence`: Should be < 0.03
- `train/clip_fraction`: Should be < 0.25
- `train/explained_variance`: Should be > 0.3 and stable/improving
- `train/value_loss`: Should be stable or decreasing
- `eval/win_rate_vs_random`: Should be 100% for a trained agent
- `eval/win_rate_vs_self`: Indicates improvement vs past self

### Report Format

Provide:

1. **Summary table** comparing key metrics between the two runs
2. **Healthy signs**: List metrics showing good learning
3. **Concerns**: List metrics showing warning signs
4. **Trend analysis**: Overall learning trajectory
5. **Hyperparameter recommendations**: Suggest next training command with specific values for:
   - `--lr` (learning rate)
   - `--entropy-coef`
   - `--value-loss-coef` (if value function is struggling)
   - Any other relevant flags

Example recommendation format:

```bash
python scripts/train_local.py --iterations XXXX --resume checkpoints/checkpoint_XXXXXX.pt --lr X.Xe-X --entropy-coef X.XXX
```
