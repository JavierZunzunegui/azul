#!/usr/bin/env python3
"""TUI interface for playing Azul."""

import argparse
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from azul.tui import AzulTUIApp


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Play Azul with TUI interface")
    parser.add_argument(
        "--players",
        type=int,
        default=2,
        choices=[2, 3, 4],
        help="Number of players (default: 2)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--human",
        type=int,
        nargs="*",
        default=[0],
        metavar="ID",
        help="Human player IDs (default: 0). Use --human 0 2 for multiple humans.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        metavar="PATH",
        help="Path to neural network checkpoint for AI players",
    )
    parser.add_argument(
        "--ai-delay",
        type=float,
        default=0.5,
        metavar="SECS",
        help="Delay between AI moves in seconds (default: 0.5)",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="Record game to database for training data",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        metavar="TEMP",
        help="Temperature for neural network action selection. "
             "0 = deterministic (argmax), >0 = stochastic sampling (default: 1.0)",
    )

    args = parser.parse_args()

    # Validate human player IDs
    human_players = set(args.human) if args.human else {0}
    for h in human_players:
        if h < 0 or h >= args.players:
            parser.error(f"--human values must be between 0 and {args.players - 1}")

    # Validate checkpoint path
    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint)
        if not checkpoint_path.exists():
            parser.error(f"Checkpoint not found: {checkpoint_path}")

    app = AzulTUIApp(
        num_players=args.players,
        seed=args.seed,
        human_players=human_players,
        checkpoint_path=args.checkpoint,
        ai_delay=args.ai_delay,
        record=args.record,
        temperature=args.temperature,
    )
    app.run()


if __name__ == "__main__":
    main()
