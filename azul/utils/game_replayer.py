"""Deterministic game replay with validation."""

from dataclasses import dataclass, field
from typing import List

from azul.game.state import GameState
from azul.game.action import Action
from azul.game.constants import GamePhase, FACTORIES_BY_PLAYER_COUNT
from azul.game.tile import TileColor
from azul.utils.game_recorder import GameRecorder

_CHAR_TO_TILE = {
    "B": TileColor.BLUE,
    "Y": TileColor.YELLOW,
    "R": TileColor.RED,
    "K": TileColor.BLACK,
    "W": TileColor.WHITE,
}


def _parse_factory(factory_str: str) -> list[TileColor]:
    """Parse a factory string like 'BRKW' into a list of TileColor."""
    return [_CHAR_TO_TILE[ch] for ch in factory_str]


@dataclass
class ValidationError:
    """Represents a single validation error during replay."""

    turn_number: int | None
    round_number: int | None
    error_type: str  # "legal_mask", "factory_setup", "final_scores", "final_winners"
    message: str
    expected: str
    actual: str


@dataclass
class ReplayResult:
    """Result of replaying a game."""

    game_id: int
    success: bool
    errors: List[ValidationError] = field(default_factory=list)
    turns_replayed: int = 0
    rounds_replayed: int = 0
    final_scores_match: bool = False
    final_winners_match: bool = False


class GameReplayer:
    """Replays recorded games with deterministic validation."""

    recorder: GameRecorder

    def __init__(self, db_path: str = "data/games.db"):
        """
        Initialize replayer with database path.

        Args:
            db_path: Path to SQLite database file
        """
        self.recorder = GameRecorder(db_path)

    def replay_game(self, game_id: int, verbose: bool = False) -> ReplayResult:
        """
        Replay a recorded game and validate consistency.

        Args:
            game_id: Game ID to replay
            verbose: Print progress during replay

        Returns:
            ReplayResult with validation status and errors
        """
        # Load game data
        game_data = self.recorder.get_game(game_id)
        if game_data is None:
            return ReplayResult(
                game_id=game_id,
                success=False,
                errors=[
                    ValidationError(
                        turn_number=None,
                        round_number=None,
                        error_type="game_not_found",
                        message=f"Game {game_id} not found in database",
                        expected="",
                        actual="",
                    )
                ],
            )

        result = ReplayResult(game_id=game_id, success=True)

        # Initialize game state with same seed
        num_players = game_data["num_players"]
        seed = game_data["seed"]
        num_factories = FACTORIES_BY_PLAYER_COUNT[num_players]

        state = GameState(num_players, seed=seed)

        # Build round setups lookup
        round_setups = {
            rs["round_number"]: rs["factories"]
            for rs in game_data.get("round_setups", [])
        }

        # Apply or validate initial factory setup (round 1)
        if seed is None:
            self._apply_factory_setup(state, round_setups, 1, verbose)
        else:
            self._validate_factory_setup(state, round_setups, 1, result, verbose)

        # Track current round for detecting round transitions
        current_round = state.round_number

        # Replay each turn
        for turn in game_data["turns"]:
            turn_number = turn["turn_number"]
            round_number = turn["round_number"]
            action_index = turn["action_index"]
            recorded_legal_mask = turn["legal_mask"]

            if verbose:
                print(
                    f"Turn {turn_number}: Round {round_number}, "
                    f"Player {turn['player_id']}, Action {action_index}"
                )

            # Validate legal actions match
            self._validate_legal_actions(
                state,
                recorded_legal_mask,
                num_factories,
                turn_number,
                round_number,
                result,
                verbose,
            )

            # Reconstruct and apply action
            action = Action.from_index(action_index, num_factories)
            state.apply_action(action)
            result.turns_replayed += 1

            # Check for round transition and validate new factory setup
            if state.round_number != current_round:
                current_round = state.round_number
                result.rounds_replayed += 1
                if state.phase == GamePhase.FACTORY_OFFER:
                    if seed is None:
                        self._apply_factory_setup(
                            state, round_setups, current_round, verbose
                        )
                    else:
                        self._validate_factory_setup(
                            state, round_setups, current_round, result, verbose
                        )

        # Validate final scores
        self._validate_final_scores(state, game_data, result, verbose)

        # Validate winners
        self._validate_winners(state, game_data, result, verbose)

        # Set overall success based on errors
        result.success = len(result.errors) == 0

        return result

    def _apply_factory_setup(
        self,
        state: GameState,
        round_setups: dict,
        round_number: int,
        verbose: bool,
    ) -> None:
        """Override state factories with recorded setup (for seedless games)."""
        if round_number not in round_setups:
            if verbose:
                print(f"  No recorded factory setup for round {round_number}")
            return

        recorded_factories = round_setups[round_number]
        for i, factory_str in enumerate(recorded_factories):
            state.factories[i] = _parse_factory(factory_str)

        if verbose:
            print(f"  Applied recorded factory setup for round {round_number}")

    def _validate_factory_setup(
        self,
        state: GameState,
        round_setups: dict,
        round_number: int,
        result: ReplayResult,
        verbose: bool,
    ) -> None:
        """Validate factory tiles match recorded setup."""
        if round_number not in round_setups:
            if verbose:
                print(f"  No recorded factory setup for round {round_number}")
            return

        recorded_factories = round_setups[round_number]

        # Convert state factories to same string format
        actual_factories = [
            "".join(str(tile) for tile in factory) for factory in state.factories
        ]

        if recorded_factories != actual_factories:
            result.errors.append(
                ValidationError(
                    turn_number=None,
                    round_number=round_number,
                    error_type="factory_setup",
                    message=f"Factory setup mismatch at round {round_number}",
                    expected=str(recorded_factories),
                    actual=str(actual_factories),
                )
            )
            if verbose:
                print(f"  ERROR: Factory mismatch at round {round_number}")
                print(f"    Expected: {recorded_factories}")
                print(f"    Actual:   {actual_factories}")
        elif verbose:
            print(f"  Factory setup validated for round {round_number}")

    def _validate_legal_actions(
        self,
        state: GameState,
        recorded_legal_mask: List[int],
        num_factories: int,
        turn_number: int,
        round_number: int,
        result: ReplayResult,
        verbose: bool,
    ) -> None:
        """Validate that legal actions match recorded mask."""
        # Get current legal actions and convert to indices
        legal_actions = state.get_legal_actions()
        actual_indices = sorted(
            [action.to_index(num_factories) for action in legal_actions]
        )
        recorded_indices = sorted(recorded_legal_mask)

        if actual_indices != recorded_indices:
            result.errors.append(
                ValidationError(
                    turn_number=turn_number,
                    round_number=round_number,
                    error_type="legal_mask",
                    message=f"Legal action mismatch at turn {turn_number}",
                    expected=str(recorded_indices),
                    actual=str(actual_indices),
                )
            )
            if verbose:
                print(f"  ERROR: Legal action mismatch at turn {turn_number}")
                print(
                    f"    Expected {len(recorded_indices)} actions: "
                    f"{recorded_indices[:10]}..."
                )
                print(
                    f"    Actual {len(actual_indices)} actions: "
                    f"{actual_indices[:10]}..."
                )
        elif verbose:
            print(f"  Legal actions validated ({len(actual_indices)} actions)")

    def _validate_final_scores(
        self,
        state: GameState,
        game_data: dict,
        result: ReplayResult,
        verbose: bool,
    ) -> None:
        """Validate final scores match recorded values."""
        actual_scores = [board.score for board in state.player_boards]
        recorded_scores = game_data.get("final_scores") or []

        if not recorded_scores:
            if verbose:
                print("Skipping final scores validation (no recorded scores)")
            return

        result.final_scores_match = actual_scores == recorded_scores

        if not result.final_scores_match:
            result.errors.append(
                ValidationError(
                    turn_number=None,
                    round_number=None,
                    error_type="final_scores",
                    message="Final scores mismatch",
                    expected=str(recorded_scores),
                    actual=str(actual_scores),
                )
            )
            if verbose:
                print("ERROR: Final scores mismatch")
                print(f"  Expected: {recorded_scores}")
                print(f"  Actual:   {actual_scores}")
        elif verbose:
            print(f"Final scores validated: {actual_scores}")

    def _validate_winners(
        self,
        state: GameState,
        game_data: dict,
        result: ReplayResult,
        verbose: bool,
    ) -> None:
        """Validate winners match recorded values."""
        actual_winners = state.get_winners()
        recorded_winners = game_data.get("winners") or []

        if not recorded_winners:
            if verbose:
                print("Skipping winners validation (no recorded winners)")
            return

        result.final_winners_match = sorted(actual_winners) == sorted(recorded_winners)

        if not result.final_winners_match:
            result.errors.append(
                ValidationError(
                    turn_number=None,
                    round_number=None,
                    error_type="final_winners",
                    message="Winners mismatch",
                    expected=str(recorded_winners),
                    actual=str(actual_winners),
                )
            )
            if verbose:
                print("ERROR: Winners mismatch")
                print(f"  Expected: {recorded_winners}")
                print(f"  Actual:   {actual_winners}")
        elif verbose:
            print(f"Winners validated: {actual_winners}")

    def close(self) -> None:
        """Close database connection."""
        self.recorder.close()

    def __enter__(self) -> "GameReplayer":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit."""
        self.close()
