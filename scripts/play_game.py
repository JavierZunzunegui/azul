#!/usr/bin/env python3
"""Script to play Azul game with agents."""

import argparse
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch

from azul.game.state import GameState
from azul.game.constants import GamePhase
from azul.agents.base_agent import BaseAgent
from azul.agents.random_agent import RandomAgent
from azul.agents.human_agent import HumanAgent
from azul.agents.neural_agent import NeuralAgent
from azul.models.shared_network import AzulNetwork
from azul.utils.game_recorder import GameRecorder


def play_game(
    num_players: int = 2,
    seed: int | None = None,
    verbose: bool = True,
    human_player: int | None = None,
    recorder: GameRecorder | None = None,
    neural_network: AzulNetwork | None = None,
    player_checkpoint_ids: dict[int, int] | None = None,
    temperature: float = 1.0,
):
    """
    Play a game of Azul.

    Args:
        num_players: Number of players
        seed: Random seed for reproducibility
        verbose: Print game progress
        human_player: Player ID for human player (0-based), None for all AI
        recorder: Optional GameRecorder for recording games
        neural_network: Optional trained network for AI players
        player_checkpoint_ids: Map of player_id to checkpoint_id for neural network players
        temperature: Temperature for neural network action selection.
                    0 = deterministic (argmax), >0 = stochastic sampling.

    Returns:
        Tuple of (winners, final_scores)
    """
    # Create game state
    state = GameState(num_players, seed=seed)

    # Create agents
    agents: list[BaseAgent] = []
    for i in range(num_players):
        if human_player is not None and i == human_player:
            agents.append(HumanAgent(i))
        elif neural_network is not None:
            agents.append(NeuralAgent(i, neural_network, temperature=temperature))
        else:
            agents.append(RandomAgent(i, seed=seed + i if seed else None))

    # Start recording if recorder provided
    game_id = None
    if recorder is not None:
        agent_types = [agent.agent_type for agent in agents]
        game_id = recorder.start_game(num_players, seed, agents_type=agent_types)

        # Record checkpoint for each player that uses one
        if player_checkpoint_ids:
            for player_id, checkpoint_id in player_checkpoint_ids.items():
                recorder.record_player_checkpoint(game_id, player_id, checkpoint_id)

    if verbose:
        print(f"Starting Azul game with {num_players} players")
        print("=" * 60)

    turn_count = 0
    previous_round = 0

    # Game loop
    while state.phase != GamePhase.GAME_OVER:
        if state.phase == GamePhase.FACTORY_OFFER:
            # Check if factories were refilled (new round started)
            if state.round_number != previous_round:
                # Record factory setup for the new round
                if recorder is not None and game_id is not None:
                    recorder.record_round_setup(
                        game_id=game_id,
                        round_number=state.round_number,
                        factories=state.factories
                    )

            if verbose and state.round_number != previous_round:
                # Print scores before showing new factories
                if previous_round > 0:  # Don't print before first round
                    print(f"\n--- After {turn_count} turns ---")
                    for i, board in enumerate(state.player_boards):
                        print(f"Player {i} score: {board.score}")

                print(f"\n{'='*60}")
                print(f"ROUND {state.round_number} - Factories Refilled:")
                print(f"{'='*60}")
                for factory_idx, factory in enumerate(state.factories):
                    tile_names = [str(tile) for tile in factory]
                    print(f"  Factory {factory_idx}: {tile_names}")
                print()

            # Update previous_round after all new-round processing
            if state.round_number != previous_round:
                previous_round = state.round_number

            # Get legal actions
            legal_actions = state.get_legal_actions()

            if not legal_actions:
                print(f"ERROR: No legal actions for player {state.current_player}")
                break

            # Agent selects action
            agent = agents[state.current_player]
            action = agent.select_action(state, legal_actions)

            if verbose:
                # Count tiles being taken
                if action.source_type == "factory":
                    tile_count = state.factories[action.source_id].count(action.tile_color)
                else:  # center
                    tile_count = state.center.count(action.tile_color)

                # Format action with tile count
                source = f"factory {action.source_id}" if action.source_type == "factory" else "center"
                target = f"line {action.target_pattern_line}" if action.target_pattern_line >= 0 else "floor"

                print(f"\nTurn {turn_count + 1}: Player {state.current_player}")
                print(f"  Action: Take {action.tile_color}({tile_count}) from {source} to {target}")

            # Record turn before applying action
            if recorder is not None and game_id is not None:
                recorder.record_turn(
                    game_id=game_id,
                    turn_number=turn_count,
                    round_number=state.round_number,
                    player_id=state.current_player,
                    agent_type=agent.agent_type,
                    action=action,
                    legal_actions=legal_actions,
                    num_factories=state.num_factories
                )

            # Apply action
            state.apply_action(action)
            turn_count += 1

    # Game over
    winners = state.get_winners()
    final_scores = [board.score for board in state.player_boards]

    # Finalize recording
    if recorder is not None and game_id is not None:
        recorder.end_game(
            game_id=game_id,
            num_turns=turn_count,
            num_rounds=state.round_number,
            winners=winners,
            final_scores=final_scores
        )

    if verbose:
        print("\n" + "=" * 60)
        print("GAME OVER!")
        print(f"Total turns: {turn_count}")
        print(f"Total rounds: {state.round_number}")
        print("\nFinal Scores:")
        for i, score in enumerate(final_scores):
            winner_mark = " 🏆" if i in winners else ""
            print(f"  Player {i}: {score}{winner_mark}")

        if len(winners) == 1:
            print(f"\nWinner: Player {winners[0]}!")
        else:
            print(f"\nTie between players: {winners}")

        print("\nFinal Board States:")
        for i, board in enumerate(state.player_boards):
            print(f"\nPlayer {i}:")
            print(board)

    return winners, final_scores


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Play Azul game")
    parser.add_argument(
        "--players",
        type=int,
        default=2,
        choices=[2, 3, 4],
        help="Number of players (default: 2)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce output verbosity"
    )
    parser.add_argument(
        "--games",
        type=int,
        default=1,
        help="Number of games to play"
    )
    parser.add_argument(
        "--human",
        type=int,
        default=None,
        metavar="PLAYER_ID",
        help="Player ID for human player (0-based), other players will be AI"
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="Record game(s) to database for training data"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        metavar="PATH",
        help="Path to checkpoint file for neural network AI"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        metavar="TEMP",
        help="Temperature for neural network action selection. "
             "0 = deterministic (argmax), >0 = stochastic sampling (default: 1.0)"
    )

    args = parser.parse_args()

    # Validate human player ID
    if args.human is not None and (args.human < 0 or args.human >= args.players):
        parser.error(f"--human must be between 0 and {args.players - 1}")

    # Load neural network from checkpoint if provided
    neural_network = None
    checkpoint_iteration = None
    checkpoint_path_str = None
    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint)
        if not checkpoint_path.exists():
            parser.error(f"Checkpoint not found: {checkpoint_path}")
        print(f"Loading checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        neural_network = AzulNetwork()
        neural_network.load_state_dict(checkpoint["network_state_dict"])
        neural_network.eval()
        checkpoint_iteration = checkpoint.get("iteration", 0)
        checkpoint_path_str = str(checkpoint_path)
        print(f"Neural network loaded successfully (iteration {checkpoint_iteration})")

    # Create recorder if requested
    recorder = GameRecorder() if args.record else None

    # Build player_checkpoint_ids for neural network players
    player_checkpoint_ids: dict[int, int] | None = None
    if recorder is not None and checkpoint_path_str is not None:
        assert checkpoint_iteration is not None  # Must exist if checkpoint was loaded
        checksum = GameRecorder.compute_checksum(checkpoint_path_str)
        checkpoint_id = recorder.get_or_create_checkpoint(
            checkpoint_iteration, checkpoint_path_str, checksum
        )
        # Map all neural network players to this checkpoint
        player_checkpoint_ids = {}
        for i in range(args.players):
            if args.human is None or i != args.human:
                # This player will use NeuralAgent
                player_checkpoint_ids[i] = checkpoint_id

    try:
        if args.games == 1:
            play_game(args.players, args.seed, not args.quiet, args.human, recorder, neural_network, player_checkpoint_ids, args.temperature)
            if recorder is not None:
                print(f"\nGame recorded to database ({recorder.get_game_count()} total games)")
        else:
            # Play multiple games and collect statistics
            print(f"Playing {args.games} games with {args.players} players...")
            wins = [0] * args.players
            total_scores = [0] * args.players

            for game_num in range(args.games):
                seed = args.seed + game_num if args.seed else None
                winners, scores = play_game(
                    args.players, seed, verbose=False, human_player=args.human,
                    recorder=recorder, neural_network=neural_network,
                    player_checkpoint_ids=player_checkpoint_ids,
                    temperature=args.temperature
                )

                for winner in winners:
                    wins[winner] += 1 / len(winners)  # Split win credit for ties

                for i, score in enumerate(scores):
                    total_scores[i] += score

            print("\n" + "=" * 60)
            print(f"Statistics over {args.games} games:")
            print(f"{'Player':<10} {'Wins':<10} {'Win Rate':<12} {'Avg Score':<12}")
            print("-" * 60)
            for i in range(args.players):
                win_rate = wins[i] / args.games * 100
                avg_score = total_scores[i] / args.games
                print(f"Player {i:<3} {wins[i]:<10.1f} {win_rate:<11.1f}% {avg_score:<11.1f}")

            if recorder is not None:
                print(f"\n{args.games} games recorded to database ({recorder.get_game_count()} total games)")
    finally:
        if recorder is not None:
            recorder.close()


if __name__ == "__main__":
    main()
