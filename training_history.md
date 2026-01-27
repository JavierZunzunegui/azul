# Training History (Iterations 1–800)

## Constant Parameters

| Parameter | Value |
|-----------|-------|
| batch_size | 256 |
| clip_epsilon | 0.2 |
| gamma | 0.99 |
| gae_lambda | 0.95 |
| max_grad_norm | 0.5 |
| value_loss_coef | 0.5 |
| num_envs | 8 |
| num_epochs | 4 |
| num_players | 2 |
| steps_per_iteration | 8192 |
| eval_episodes | 100 |
| eval_frequency | 50 |

## Variable Parameters

| Range | learning_rate | entropy_coef | opponent_update_freq | score_diff_weight | terminal_score_diff_weight |
|-------|--------------|-------------|---------------------|-------------------|--------------------------|
| 1–200 | 1e-05 | 0.030 | 50 | 0.010 | 0.50 |
| 201–400 | 2e-06 | 0.035 | 50 | 0.010 | 0.50 |
| 401–500 | 8e-07 | 0.030 | 25 | 0.005 | 0.40 |
| 501–600 | 5e-07 | 0.025 | 20 | 0.005 | 0.30 |
| 601–700 | 7e-07 | 0.015 | 50 | 0.002 | 0.20 |
| 701–800 | 2e-07 | 0.015 | 50 | 0.002 | 0.15 |

## Key Trends

- **Learning rate** was steadily decayed from 1e-5 down to 2e-7 (50x reduction).
- **Entropy coefficient** decreased from 0.03 to 0.015, reducing exploration over time.
- **Terminal score diff weight** was halved progressively from 0.5 to 0.15, shifting reward away from score margin toward win/loss signal.
- **Score differential weight** also decreased (0.01 → 0.002).
- **Opponent update frequency** was temporarily lowered to 20–25 in the 401–600 range (more frequent opponent updates), then returned to 50.
