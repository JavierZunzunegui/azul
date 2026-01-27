"""Main TUI application for Azul."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Static, Footer

from azul.game.state import GameState
from azul.game.constants import (
    GamePhase, PATTERN_LINE_SIZES, WALL_SIZE, WALL_PATTERN,
    FLOOR_PENALTIES, HORIZONTAL_LINE_BONUS, VERTICAL_LINE_BONUS, COLOR_SET_BONUS,
)
from azul.game.action import Action
from azul.game.tile import TileColor
from azul.agents.base_agent import BaseAgent
from azul.agents.random_agent import RandomAgent
from azul.agents.neural_agent import NeuralAgent
from azul.models.shared_network import AzulNetwork
from azul.utils.game_recorder import GameRecorder
from azul.tui.widgets import (
    FactoriesWidget,
    PlayerBoardWidget,
    ActionListWidget,
    GameLogWidget,
    StatusBarWidget,
)
from azul.tui.colors import tile_markup


class AzulTUIApp(App):
    """Main TUI application for playing Azul."""

    CSS_PATH = "styles.tcss"

    BINDINGS = [
        ("q", "quit", "Quit"),
        ("up", "move_up", "Up"),
        ("down", "move_down", "Down"),
        ("enter", "select_action", "Select"),
    ]

    # Constructor parameters
    num_players: int
    seed: int | None
    human_players: set[int]
    checkpoint_path: str | None
    ai_delay: float
    record: bool

    # Game state
    game_state: GameState | None
    agents: list[BaseAgent]
    legal_actions: list[Action]
    neural_network: AzulNetwork | None

    # Recording state
    recorder: GameRecorder | None
    game_id: int | None
    turn_count: int
    previous_round: int
    checkpoint_id: int | None

    # Score tracking for round-end logging
    scores_before_action: list[int]

    # Widget references
    factories_widget: FactoriesWidget | None
    player_board_widgets: list[PlayerBoardWidget]
    action_list: ActionListWidget | None
    game_log: GameLogWidget | None
    status_bar: StatusBarWidget | None

    def __init__(
        self,
        num_players: int = 2,
        seed: int | None = None,
        human_players: set[int] | None = None,
        checkpoint_path: str | None = None,
        ai_delay: float = 0.5,
        record: bool = False,
        temperature: float = 1.0,
    ) -> None:
        """
        Initialize the TUI application.

        Args:
            num_players: Number of players (2-4)
            seed: Random seed for reproducibility
            human_players: Set of player IDs controlled by humans
            checkpoint_path: Path to neural network checkpoint for AI
            ai_delay: Delay between AI moves in seconds
            record: Whether to record the game to database
            temperature: Temperature for neural network action selection.
                        0 = deterministic (argmax), >0 = stochastic sampling.
        """
        super().__init__()
        self.num_players = num_players
        self.seed = seed
        self.human_players = human_players or {0}
        self.checkpoint_path = checkpoint_path
        self.ai_delay = ai_delay
        self.record = record
        self.temperature = temperature

        self.game_state = None
        self.agents = []
        self.legal_actions = []
        self.neural_network = None

        # Recording state
        self.recorder = None
        self.game_id = None
        self.turn_count = 0
        self.previous_round = 0
        self.checkpoint_id = None

        # Score tracking for round-end logging
        self.scores_before_action = []

        self.factories_widget = None
        self.player_board_widgets = []
        self.action_list = None
        self.game_log = None
        self.status_bar = None

    def compose(self) -> ComposeResult:
        """Create child widgets."""
        # Factories panel
        self.factories_widget = FactoriesWidget(id="factories")

        # Player boards
        self.player_board_widgets = [
            PlayerBoardWidget(
                player_id=i,
                is_human=(i in self.human_players),
                classes="player-board",
            )
            for i in range(self.num_players)
        ]

        # Action list
        self.action_list = ActionListWidget(id="actions")

        # Game log
        self.game_log = GameLogWidget(id="game-log")

        # Status bar
        self.status_bar = StatusBarWidget(id="status")

        # Layout
        yield Horizontal(
            self.factories_widget,
            Vertical(*self.player_board_widgets, id="player-boards"),
            id="main-content",
        )
        yield Horizontal(
            self.action_list,
            self.game_log,
            id="bottom-panel",
        )
        yield self.status_bar
        yield Static(
            "[dim][↑↓] Navigate  [Enter] Select  [q] Quit[/]",
            id="footer",
        )
        yield Footer()

    def on_mount(self) -> None:
        """Initialize game on mount."""
        # Initialize recorder if recording is enabled
        if self.record:
            self.recorder = GameRecorder()

        self._load_neural_network()
        self._start_new_game()
        self._update_display()
        self._check_ai_turn()
        # Focus the action list for keyboard navigation
        if self.action_list:
            self.action_list.focus()

    def _load_neural_network(self) -> None:
        """Load neural network from checkpoint if provided."""
        if self.checkpoint_path:
            path = Path(self.checkpoint_path)
            if path.exists():
                checkpoint = torch.load(path, weights_only=False)
                self.neural_network = AzulNetwork()
                self.neural_network.load_state_dict(checkpoint["network_state_dict"])
                self.neural_network.eval()

                # Set up checkpoint tracking for recording
                if self.record and self.recorder is not None:
                    iteration = checkpoint.get("iteration", 0)
                    checksum = GameRecorder.compute_checksum(self.checkpoint_path)
                    self.checkpoint_id = self.recorder.get_or_create_checkpoint(
                        iteration, self.checkpoint_path, checksum
                    )

    def _start_new_game(self) -> None:
        """Initialize game state and agents."""
        self.game_state = GameState(self.num_players, seed=self.seed)
        self.turn_count = 0
        self.previous_round = 0

        # Create agents
        self.agents = []
        for i in range(self.num_players):
            if i in self.human_players:
                # Placeholder - humans are handled by the TUI
                self.agents.append(_DummyHumanAgent(i))
            elif self.neural_network is not None:
                self.agents.append(
                    NeuralAgent(i, self.neural_network, temperature=self.temperature)
                )
            else:
                seed = (self.seed + i) if self.seed else None
                self.agents.append(RandomAgent(i, seed=seed))

        # Start recording if enabled
        if self.recorder is not None:
            agent_types = [agent.agent_type for agent in self.agents]
            self.game_id = self.recorder.start_game(
                self.num_players, self.seed, agents_type=agent_types
            )

            # Record checkpoint for neural network players
            if self.checkpoint_id is not None:
                for i in range(self.num_players):
                    if i not in self.human_players and self.neural_network is not None:
                        self.recorder.record_player_checkpoint(
                            self.game_id, i, self.checkpoint_id
                        )

        # Log initial round
        if self.game_log is not None:
            self.game_log.add_message(f"[bold]── Round {self.game_state.round_number} ──[/]")

    def _update_display(self) -> None:
        """Refresh all widgets with current game state."""
        if self.game_state is None:
            return

        # Update factories
        if self.factories_widget:
            self.factories_widget.update_state(self.game_state)

        # Update player boards
        for widget in self.player_board_widgets:
            board = self.game_state.player_boards[widget.player_id]
            is_current = widget.player_id == self.game_state.current_player
            widget.update_board(board, is_current)

        # Update action list (only if human turn)
        if self.action_list:
            current_player = self.game_state.current_player
            if current_player in self.human_players:
                self.legal_actions = self.game_state.get_legal_actions()
                self.action_list.update_actions(self.legal_actions, self.game_state)
                self.action_list.set_enabled(True)
            else:
                self.action_list.update_actions([], self.game_state)
                self.action_list.set_enabled(False)

        # Update status
        if self.status_bar:
            current_player = self.game_state.current_player
            is_human = current_player in self.human_players
            self.status_bar.update_status(
                self.game_state.round_number,
                current_player,
                is_human,
            )

    def _check_ai_turn(self) -> None:
        """If current player is AI, schedule AI action."""
        if self.game_state is None:
            return

        if self.game_state.phase == GamePhase.GAME_OVER:
            self._handle_game_over()
            return

        current_player = self.game_state.current_player
        if current_player not in self.human_players:
            # Show AI thinking message
            if self.status_bar:
                self.status_bar.update_status(
                    self.game_state.round_number,
                    current_player,
                    is_human=False,
                    message=f"Player {current_player} (AI) thinking...",
                )
            # Schedule AI turn
            self.set_timer(self.ai_delay, self._execute_ai_turn)

    def _execute_ai_turn(self) -> None:
        """Execute AI action."""
        if self.game_state is None:
            return

        current_player = self.game_state.current_player
        agent = self.agents[current_player]

        # Get legal actions and select one
        legal_actions = self.game_state.get_legal_actions()
        if not legal_actions:
            return

        action = agent.select_action(self.game_state, legal_actions)
        self._apply_action(action, legal_actions)

    def _apply_action(self, action: Action, legal_actions: list[Action] | None = None) -> None:
        """Apply action and advance game state."""
        if self.game_state is None:
            return

        # Record round setup if round changed
        if self.recorder is not None and self.game_id is not None:
            if self.game_state.round_number != self.previous_round:
                self.recorder.record_round_setup(
                    game_id=self.game_id,
                    round_number=self.game_state.round_number,
                    factories=self.game_state.factories,
                )
                self.previous_round = self.game_state.round_number

            # Record the turn
            current_player = self.game_state.current_player
            agent = self.agents[current_player]
            if legal_actions is None:
                legal_actions = self.game_state.get_legal_actions()
            self.recorder.record_turn(
                game_id=self.game_id,
                turn_number=self.turn_count,
                round_number=self.game_state.round_number,
                player_id=current_player,
                agent_type=agent.agent_type,
                action=action,
                legal_actions=legal_actions,
                num_factories=self.game_state.num_factories,
            )

        # Log the action before applying
        self._log_action(action)

        round_before = self.game_state.round_number
        # Save scores before action (for round-end scoring display)
        self.scores_before_action = [
            board.score for board in self.game_state.player_boards
        ]
        # Save board snapshots for detailed scoring breakdown
        self.board_snapshots = [
            {
                "wall": board.wall.copy(),
                "pattern_lines": list(board.pattern_lines),
                "floor_line": list(board.floor_line),
            }
            for board in self.game_state.player_boards
        ]
        self.game_state.apply_action(action)
        self.turn_count += 1

        # Log scoring if round ended (either new round started or game ended)
        round_changed = self.game_state.round_number != round_before
        game_over = self.game_state.phase == GamePhase.GAME_OVER
        if round_changed or game_over:
            self._log_round_scores(round_before)
        if game_over:
            self._log_winner()
        # Only log new round header if game continues
        if round_changed and not game_over:
            self._log_factory_reset()

        self._update_display()
        self._check_ai_turn()

    def _log_action(self, action: Action) -> None:
        """Log an action to the game log."""
        if self.game_state is None or self.game_log is None:
            return

        # Calculate tile count
        if action.source_type == "factory":
            tile_count = self.game_state.factories[action.source_id].count(action.tile_color)
            source = f"factory {action.source_id}"
        else:
            tile_count = self.game_state.center.count(action.tile_color)
            source = "center"

        target = (
            f"line {action.target_pattern_line}"
            if action.target_pattern_line >= 0
            else "floor"
        )

        player = self.game_state.current_player
        is_human = player in self.human_players
        player_label = "You" if is_human else f"P{player}"

        msg = f"{player_label}: {tile_markup(action.tile_color)}({tile_count}) from {source} → {target}"
        self.game_log.add_message(msg)

    def _log_round_scores(self, round_number: int) -> None:
        """Log detailed score breakdown at end of round."""
        if self.game_state is None or self.game_log is None:
            return

        is_game_over = self.game_state.phase == GamePhase.GAME_OVER

        self.game_log.add_message("")
        self.game_log.add_message(f"[dim]Scoring for round {round_number}:[/]")

        for i, board in enumerate(self.game_state.player_boards):
            snapshot = self.board_snapshots[i]
            is_human = i in self.human_players
            player_label = "You" if is_human else f"P{i}"

            # Compute per-tile placement points by replaying wall tiling
            tile_points = self._compute_tile_points(snapshot)
            # Floor penalty (use game engine's snapshot taken just before clearing)
            floor_line = self.game_state.floor_lines_before_clearing[i]
            floor_len = len(floor_line)
            penalty = sum(abs(FLOOR_PENALTIES[j]) for j in range(min(floor_len, len(FLOOR_PENALTIES))))

            # Build the message
            parts = []
            if tile_points:
                parts.append("+".join(str(p) for p in tile_points))
            else:
                parts.append("0")
            if penalty > 0:
                parts.append(f"floor=-{penalty}")

            # End-game bonuses (on final round)
            if is_game_over:
                row_bonus, col_bonus, color_bonus = self._compute_endgame_breakdown(board)
                if row_bonus > 0:
                    parts.append(f"rows=+{row_bonus}")
                if col_bonus > 0:
                    parts.append(f"cols=+{col_bonus}")
                if color_bonus > 0:
                    parts.append(f"colors=+{color_bonus}")

            score_before = self.scores_before_action[i] if i < len(self.scores_before_action) else 0
            net = board.score - score_before
            sign = "+" if net >= 0 else ""
            detail = ", ".join(parts)
            self.game_log.add_message(
                f"  {player_label}: {sign}{net} pts ({detail}) → {board.score}"
            )

    def _compute_tile_points(self, snapshot: dict) -> list[int]:
        """Replay wall tiling on a snapshot to get per-tile point values."""
        wall = snapshot["wall"].copy()
        points_list: list[int] = []
        for line_idx in range(WALL_SIZE):
            pl = snapshot["pattern_lines"][line_idx]
            if pl is None:
                continue
            color, count = pl
            if count < PATTERN_LINE_SIZES[line_idx]:
                continue
            # Find wall column for this color
            row = line_idx
            col = -1
            for c in range(WALL_SIZE):
                if WALL_PATTERN[row][c] == color:
                    col = c
                    break
            if col < 0:
                continue
            wall[row, col] = True
            # Score using same logic as PlayerBoard._score_tile_placement
            h = self._count_connected(wall, row, col, horizontal=True)
            v = self._count_connected(wall, row, col, horizontal=False)
            if h == 1 and v == 1:
                pts = 1
            elif h > 1 and v > 1:
                pts = h + v
            else:
                pts = max(h, v)
            points_list.append(pts)
        return points_list

    @staticmethod
    def _count_connected(wall: np.ndarray, row: int, col: int, horizontal: bool) -> int:
        count = 1
        if horizontal:
            c = col - 1
            while c >= 0 and wall[row, c]:
                count += 1
                c -= 1
            c = col + 1
            while c < WALL_SIZE and wall[row, c]:
                count += 1
                c += 1
        else:
            r = row - 1
            while r >= 0 and wall[r, col]:
                count += 1
                r -= 1
            r = row + 1
            while r < WALL_SIZE and wall[r, col]:
                count += 1
                r += 1
        return count

    @staticmethod
    def _compute_endgame_breakdown(board) -> tuple[int, int, int]:
        """Return (row_bonus, col_bonus, color_bonus) for end-game."""
        row_bonus = sum(
            HORIZONTAL_LINE_BONUS for r in range(WALL_SIZE) if all(board.wall[r, :])
        )
        col_bonus = sum(
            VERTICAL_LINE_BONUS for c in range(WALL_SIZE) if all(board.wall[:, c])
        )
        color_bonus = 0
        for color in TileColor.get_tile_colors():
            count = 0
            for r in range(WALL_SIZE):
                for c in range(WALL_SIZE):
                    if board.wall[r, c] and WALL_PATTERN[r][c] == color:
                        count += 1
            if count == 5:
                color_bonus += COLOR_SET_BONUS
        return row_bonus, col_bonus, color_bonus

    def _log_winner(self) -> None:
        """Log the winner(s) at end of game."""
        if self.game_state is None or self.game_log is None:
            return

        winners = self.game_state.get_winners()
        if len(winners) == 1:
            self.game_log.add_message(f"[bold]Winner: Player {winners[0]}[/]")
        else:
            winner_list = ", ".join(f"Player {w}" for w in winners)
            self.game_log.add_message(f"[bold]Winners: {winner_list}[/]")

    def _log_factory_reset(self) -> None:
        """Log factory reset event."""
        if self.game_state is None or self.game_log is None:
            return

        self.game_log.add_message("")
        self.game_log.add_message(f"[bold]── Round {self.game_state.round_number} ──[/]")

    def _handle_game_over(self) -> None:
        """Display game over screen."""
        if self.game_state is None:
            return

        winners = self.game_state.get_winners()
        scores = [board.score for board in self.game_state.player_boards]

        # Finalize recording
        if self.recorder is not None and self.game_id is not None:
            self.recorder.end_game(
                game_id=self.game_id,
                num_turns=self.turn_count,
                num_rounds=self.game_state.round_number,
                winners=winners,
                final_scores=scores,
            )

        if self.status_bar:
            self.status_bar.show_game_over(winners, scores)

        # Disable action list
        if self.action_list:
            self.action_list.set_enabled(False)

    def on_unmount(self) -> None:
        """Clean up when app is closed."""
        if self.recorder is not None:
            self.recorder.close()

    # Key bindings

    def action_move_up(self) -> None:
        """Move selection up."""
        if self.action_list:
            self.action_list.select_previous()

    def action_move_down(self) -> None:
        """Move selection down."""
        if self.action_list:
            self.action_list.select_next()

    def action_select_action(self) -> None:
        """Handle human player action selection."""
        if self.game_state is None or self.action_list is None:
            return

        current_player = self.game_state.current_player
        if current_player not in self.human_players:
            return  # Not human's turn

        action = self.action_list.get_selected_action()
        if action:
            self._apply_action(action, self.legal_actions)


class _DummyHumanAgent(BaseAgent):
    """Placeholder agent for human players (actual selection handled by TUI)."""

    def select_action(self, state: GameState, legal_actions: list[Action]) -> Action:
        """Should never be called - TUI handles human input."""
        del state, legal_actions  # Unused
        raise RuntimeError("Human action selection should be handled by TUI")
