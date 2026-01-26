#!/usr/bin/env python3
"""Compare neural network checkpoints through round-robin tournament play."""

import argparse
import sys
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch

from azul.game.state import GameState
from azul.game.constants import GamePhase
from azul.agents.neural_agent import NeuralAgent
from azul.models.shared_network import AzulNetwork


class MatchResult(NamedTuple):
    """Result of a matchup between two checkpoints."""

    wins_p0: int
    wins_p1: int
    draws: int
    total: int


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Compare checkpoints via round-robin tournament"
    )
    parser.add_argument(
        "--checkpoints",
        type=str,
        required=True,
        help="Comma-separated list of checkpoint paths",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        required=True,
        help="Number of episodes per matchup",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device (cpu/cuda), auto-detect if not specified",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Temperature for action selection. 0 = deterministic (default), >0 = stochastic",
    )

    args = parser.parse_args()

    # Validate checkpoints
    checkpoint_paths = [p.strip() for p in args.checkpoints.split(",")]
    if len(checkpoint_paths) == 0:
        parser.error("--checkpoints must have at least one path")

    for path in checkpoint_paths:
        if not Path(path).exists():
            parser.error(f"Checkpoint not found: {path}")

    args.checkpoint_paths = checkpoint_paths

    # Validate episodes
    if args.episodes <= 0:
        parser.error("--episodes must be > 0")

    return args


def load_checkpoint(path: str, device: str) -> tuple[AzulNetwork, int]:
    """
    Load checkpoint and return network + iteration number.

    Args:
        path: Path to checkpoint file
        device: Device to load network to

    Returns:
        Tuple of (network, iteration)
    """
    checkpoint = torch.load(path, weights_only=False, map_location=device)
    network = AzulNetwork()
    network.load_state_dict(checkpoint["network_state_dict"])
    network.to(device)
    network.eval()

    # Extract iteration from checkpoint dict or filename
    if "iteration" in checkpoint:
        iteration = checkpoint["iteration"]
    else:
        # Fallback: parse from filename (checkpoint_000100.pt -> 100)
        iteration = int(Path(path).stem.split("_")[1])

    return network, iteration


def play_game(
    agent_p0: NeuralAgent,
    agent_p1: NeuralAgent,
    seed: int,
) -> tuple[list[int], list[int]]:
    """
    Play a single 2-player game.

    Args:
        agent_p0: Agent for player 0
        agent_p1: Agent for player 1
        seed: Random seed for this game

    Returns:
        Tuple of (winners, final_scores)
    """
    agents = [agent_p0, agent_p1]
    state = GameState(num_players=2, seed=seed)

    while state.phase != GamePhase.GAME_OVER:
        if state.phase == GamePhase.FACTORY_OFFER:
            legal_actions = state.get_legal_actions()
            agent = agents[state.current_player]
            action = agent.select_action(state, legal_actions)
            state.apply_action(action)

    winners = state.get_winners()
    final_scores = [board.score for board in state.player_boards]

    return winners, final_scores


def play_matchup(
    network_p0: AzulNetwork,
    network_p1: AzulNetwork,
    episodes: int,
    base_seed: int,
    device: str,
    temperature: float = 0.0,
) -> MatchResult:
    """
    Play multiple games between two networks.

    Args:
        network_p0: Network for player 0
        network_p1: Network for player 1
        episodes: Number of games to play
        base_seed: Base seed for reproducibility
        device: Device for agents
        temperature: Temperature for action selection (0 = deterministic)

    Returns:
        MatchResult with win/draw counts
    """
    wins_p0 = 0
    wins_p1 = 0
    draws = 0

    for ep in range(episodes):
        agent_p0 = NeuralAgent(
            player_id=0, network=network_p0, device=device, temperature=temperature
        )
        agent_p1 = NeuralAgent(
            player_id=1, network=network_p1, device=device, temperature=temperature
        )

        seed = base_seed + ep
        winners, _ = play_game(agent_p0, agent_p1, seed)

        if len(winners) > 1:
            draws += 1
        elif 0 in winners:
            wins_p0 += 1
        else:
            wins_p1 += 1

    return MatchResult(wins_p0=wins_p0, wins_p1=wins_p1, draws=draws, total=episodes)


def run_tournament(
    networks: list[AzulNetwork],
    iterations: list[int],
    episodes: int,
    base_seed: int,
    device: str,
    temperature: float = 0.0,
) -> list[list[MatchResult]]:
    """
    Run full round-robin tournament.

    Args:
        networks: List of loaded networks
        iterations: List of iteration numbers (for labeling)
        episodes: Episodes per matchup
        base_seed: Base seed
        device: Device for agents
        temperature: Temperature for action selection (0 = deterministic)

    Returns:
        2D list where results[i][j] is network[i] as P0 vs network[j] as P1
    """
    n = len(networks)
    results: list[list[MatchResult | None]] = [[None] * n for _ in range(n)]

    for i in range(n):
        for j in range(n):
            matchup_seed = base_seed + i * 10000 + j * 100

            print(
                f"  Playing: iter {iterations[i]} (P0) vs iter {iterations[j]} (P1)...",
                end=" ",
                flush=True,
            )

            result = play_matchup(networks[i], networks[j], episodes, matchup_seed, device, temperature)
            results[i][j] = result

            win_rate = result.wins_p0 / result.total
            draw_rate = result.draws / result.total
            print(f"Win: {win_rate:.1%} (draws: {draw_rate:.1%})")

    return results  # type: ignore[return-value]


def format_table(results: list[list[MatchResult]], iterations: list[int]) -> str:
    """
    Format results as a table.

    Rows = player 0, Columns = player 1.
    Cell = P0 win rate (draw rate).

    Args:
        results: 2D list of MatchResult
        iterations: List of iteration numbers for labels

    Returns:
        Formatted table string
    """
    n = len(iterations)

    cell_width = 16
    label_width = max(8, max(len(f"iter {it}") for it in iterations))

    lines = []

    # Header row
    header = " " * (label_width + 1) + "|"
    for j in range(n):
        label = f"iter {iterations[j]}"
        header += f" {label:^{cell_width}} |"
    lines.append(header)

    # Separator
    sep = "-" * (label_width + 1) + "+"
    for _ in range(n):
        sep += "-" * (cell_width + 2) + "+"
    lines.append(sep)

    # Data rows
    for i in range(n):
        row_label = f"iter {iterations[i]}"
        row = f"{row_label:>{label_width}} |"

        for j in range(n):
            result = results[i][j]
            win_rate = result.wins_p0 / result.total * 100
            draw_rate = result.draws / result.total * 100
            cell = f"{win_rate:5.1f}% ({draw_rate:4.1f}%)"
            row += f" {cell:^{cell_width}} |"

        lines.append(row)

    return "\n".join(lines)


def main() -> None:
    """Main entry point."""
    args = parse_args()

    if args.device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"Device: {device}")
    print(f"Episodes per matchup: {args.episodes}")
    print(f"Checkpoints: {len(args.checkpoint_paths)}")
    print()

    # Load all checkpoints
    print("Loading checkpoints...")
    networks = []
    iterations = []

    for path in args.checkpoint_paths:
        network, iteration = load_checkpoint(path, device)
        networks.append(network)
        iterations.append(iteration)
        print(f"  Loaded: {path} (iteration {iteration})")

    print()

    # Run tournament
    print("Running tournament...")
    results = run_tournament(networks, iterations, args.episodes, args.seed, device, args.temperature)

    print()
    print("=" * 60)
    print("RESULTS")
    print("=" * 60)
    print()
    print("Win rate for row (P0) vs column (P1), draw rate in brackets:")
    print()
    print(format_table(results, iterations))
    print()


if __name__ == "__main__":
    main()
