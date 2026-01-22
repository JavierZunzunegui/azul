#!/usr/bin/env python3
"""Train Azul RL agent using PPO with self-play."""

import argparse
import sys
from pathlib import Path

import torch

from azul.models.shared_network import AzulNetwork
from azul.training.checkpoints import CheckpointManager
from azul.training.evaluator import Evaluator
from azul.training.trainer import PPOConfig, PPOTrainer


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Train Azul RL agent with PPO")

    # Training
    parser.add_argument(
        "--iterations", type=int, default=1000, help="Number of training iterations"
    )
    parser.add_argument(
        "--steps-per-iter", type=int, default=2048, help="Steps per iteration"
    )
    parser.add_argument(
        "--num-epochs", type=int, default=4, help="Training epochs per iteration"
    )
    parser.add_argument("--batch-size", type=int, default=256, help="Minibatch size")
    parser.add_argument(
        "--num-envs", type=int, default=8, help="Parallel environments for collection"
    )

    # PPO hyperparameters
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda")
    parser.add_argument(
        "--clip-epsilon", type=float, default=0.2, help="PPO clip epsilon"
    )
    parser.add_argument(
        "--value-loss-coef", type=float, default=0.5, help="Value loss coefficient"
    )
    parser.add_argument(
        "--entropy-coef", type=float, default=0.01, help="Entropy coefficient"
    )
    parser.add_argument(
        "--score-differential-weight",
        type=float,
        default=0.01,
        help="Per-turn score differential reward weight",
    )
    parser.add_argument(
        "--terminal-score-diff-weight",
        type=float,
        default=0.0,
        help="Terminal score differential weight (win/lose margin scaling)",
    )

    # Environment
    parser.add_argument(
        "--players", type=int, default=2, choices=[2, 3, 4], help="Number of players"
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed (default: random)")

    # Self-play
    parser.add_argument(
        "--opponent-update-freq",
        type=int,
        default=100,
        help="Update opponent every N iterations",
    )

    # Evaluation
    parser.add_argument(
        "--eval-frequency",
        type=int,
        default=50,
        help="Evaluate every N iterations",
    )
    parser.add_argument(
        "--eval-episodes", type=int, default=20, help="Episodes per evaluation"
    )

    # Checkpointing
    parser.add_argument(
        "--checkpoint-dir", type=str, default="checkpoints", help="Checkpoint directory"
    )
    parser.add_argument(
        "--resume", type=str, default=None, help="Resume from checkpoint path"
    )

    # Logging
    parser.add_argument(
        "--log-dir", type=str, default="runs", help="TensorBoard log directory"
    )

    # Device
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device (cpu/cuda), auto-detect if None",
    )

    return parser.parse_args()


def main():
    """Main training entry point."""
    args = parse_args()

    # Auto-detect device
    if args.device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"Using device: {device}")

    # Create config
    config = PPOConfig(
        learning_rate=args.lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_epsilon=args.clip_epsilon,
        value_loss_coef=args.value_loss_coef,
        entropy_coef=args.entropy_coef,
        score_differential_weight=args.score_differential_weight,
        terminal_score_diff_weight=args.terminal_score_diff_weight,
        steps_per_iteration=args.steps_per_iter,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        num_envs=args.num_envs,
        opponent_update_freq=args.opponent_update_freq,
        eval_frequency=args.eval_frequency,
        eval_episodes=args.eval_episodes,
        num_players=args.players,
        device=device,
        seed=args.seed,
    )

    # Create network
    network = AzulNetwork()

    # Create components
    checkpoint_manager = CheckpointManager(checkpoint_dir=args.checkpoint_dir)
    # Evaluator uses fixed seed for reproducible comparisons across training
    eval_seed = args.seed if args.seed is not None else 42
    evaluator = Evaluator(num_players=args.players, device=device, seed=eval_seed)

    # Create trainer
    trainer = PPOTrainer(network, config, checkpoint_manager, evaluator, args.log_dir)

    # Resume if specified
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            print(f"Error: Checkpoint {resume_path} does not exist")
            sys.exit(1)

        print(f"Resuming from checkpoint: {resume_path}")
        trainer.load_checkpoint(resume_path)
        print(f"Resumed at iteration {trainer.current_iteration}")

    # Print training summary
    print("\n" + "=" * 60)
    print("TRAINING CONFIGURATION")
    print("=" * 60)
    print(f"Total iterations: {args.iterations}")
    print(f"Steps per iteration: {config.steps_per_iteration}")
    print(f"Batch size: {config.batch_size}")
    print(f"Num envs: {config.num_envs}")
    print(f"Num epochs: {config.num_epochs}")
    print(f"Learning rate: {config.learning_rate}")
    print(f"Gamma (discount): {config.gamma}")
    print(f"GAE lambda: {config.gae_lambda}")
    print(f"Clip epsilon: {config.clip_epsilon}")
    print(f"Value loss coef: {config.value_loss_coef}")
    print(f"Entropy coef: {config.entropy_coef}")
    print(f"Score differential weight: {config.score_differential_weight}")
    print(f"Terminal score diff weight: {config.terminal_score_diff_weight}")
    print(f"Max grad norm: {config.max_grad_norm}")
    print(f"Opponent update freq: {config.opponent_update_freq}")
    print(f"Eval frequency: {config.eval_frequency}")
    print(f"Eval episodes: {config.eval_episodes}")
    print(f"Players: {config.num_players}")
    print(f"Seed: {config.seed if config.seed is not None else 'random'}")
    print(f"Device: {device}")
    print(f"Checkpoint dir: {args.checkpoint_dir}")
    print(f"TensorBoard log dir: {args.log_dir}")
    print("=" * 60 + "\n")

    # Train
    try:
        trainer.train(args.iterations)
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        print("Saving checkpoint...")
        checkpoint_manager.save_checkpoint(
            trainer.current_iteration,
            trainer.network,
            trainer.optimizer,
            trainer.opponent_network,
            config,
            {},  # Empty metrics
            trainer.total_steps,
        )
        trainer.close()
        print("Checkpoint saved. Exiting.")
        sys.exit(0)

    print("\nTraining complete!")


if __name__ == "__main__":
    main()
