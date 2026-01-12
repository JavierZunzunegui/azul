#!/usr/bin/env python3
"""Script to replay and validate recorded Azul games."""

import argparse
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from azul.utils.game_replayer import GameReplayer


def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Replay and validate a recorded Azul game"
    )
    parser.add_argument(
        "--game-id",
        type=int,
        required=True,
        help="Game ID to replay from database",
    )
    parser.add_argument(
        "--db",
        type=str,
        default="data/games.db",
        help="Path to database file (default: data/games.db)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print detailed progress during replay",
    )
    parser.add_argument(
        "--quiet",
        "-q",
        action="store_true",
        help="Only print errors and final result",
    )

    args = parser.parse_args()

    # Check database exists
    if not Path(args.db).exists():
        print(f"Error: Database not found: {args.db}")
        return 3

    try:
        with GameReplayer(args.db) as replayer:
            result = replayer.replay_game(args.game_id, verbose=args.verbose)
    except Exception as e:
        print(f"Error: Database error: {e}")
        return 3

    # Handle game not found
    if not result.success and any(
        e.error_type == "game_not_found" for e in result.errors
    ):
        print(f"Error: Game {args.game_id} not found in database")
        return 2

    # Print results
    if not args.quiet:
        print()
        print("=" * 60)
        print(f"REPLAY RESULT: Game {args.game_id}")
        print("=" * 60)
        print(f"Turns replayed: {result.turns_replayed}")
        print(f"Rounds replayed: {result.rounds_replayed}")
        print(f"Final scores match: {result.final_scores_match}")
        print(f"Final winners match: {result.final_winners_match}")
        print()

    if result.success:
        if not args.quiet:
            print("SUCCESS: All validations passed!")
        return 0
    else:
        print(f"FAILED: {len(result.errors)} validation error(s)")
        print()
        for i, error in enumerate(result.errors, 1):
            print(f"Error {i}: {error.error_type}")
            if error.turn_number is not None:
                print(f"  Turn: {error.turn_number}")
            if error.round_number is not None:
                print(f"  Round: {error.round_number}")
            print(f"  Message: {error.message}")
            print(f"  Expected: {error.expected}")
            print(f"  Actual: {error.actual}")
            print()
        return 1


if __name__ == "__main__":
    sys.exit(main())
