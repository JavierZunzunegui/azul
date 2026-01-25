"""TUI widgets for Azul game display."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

from rich.text import Text
from textual.containers import ScrollableContainer
from textual.widgets import Static
from textual.reactive import reactive

from azul.game.action import Action
from azul.game.constants import (
    PATTERN_LINE_SIZES,
    WALL_SIZE,
    WALL_PATTERN,
    FLOOR_PENALTIES,
)
from azul.tui.colors import (
    tile_markup,
    empty_slot_markup,
    wall_empty_markup,
    wall_filled_markup,
)

if TYPE_CHECKING:
    from azul.game.state import GameState
    from azul.game.player_board import PlayerBoard
    from azul.game.constants import TileColor


class FactoriesWidget(Static):
    """Displays all factories and center pool."""

    def update_state(self, game_state: GameState) -> None:
        """Refresh display from game state."""
        lines: list[str] = []
        lines.append("[bold]Factories[/]")
        lines.append("")

        # Display factories in rows of 3
        for i, factory in enumerate(game_state.factories):
            if factory:
                tiles = " ".join(tile_markup(t) for t in factory)
            else:
                tiles = "[dim](empty)[/]"
            lines.append(f"  {i}: {tiles}")

        lines.append("")
        lines.append("[bold]Center[/]")

        if game_state.center:
            counts = Counter(game_state.center)
            center_tiles = ", ".join(
                f"{tile_markup(color)}({count})" for color, count in counts.items()
            )
            lines.append(f"  {center_tiles}")
        else:
            lines.append("  [dim](empty)[/]")

        self.update(Text.from_markup("\n".join(lines)))


class PlayerBoardWidget(Static):
    """Displays a single player's board."""

    player_id: int
    is_human: bool

    def __init__(
        self,
        player_id: int,
        is_human: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.player_id = player_id
        self.is_human = is_human

    def update_board(
        self,
        board: PlayerBoard,
        is_current: bool,
    ) -> None:
        """Update display from player board."""
        lines: list[str] = []

        # Header
        label = f"Player {self.player_id}"
        if self.is_human:
            label += " (You)"
        if is_current:
            label = f"[bold yellow]> {label}[/]"
        else:
            label = f"  {label}"
        lines.append(label)
        lines.append(f"  Score: [bold]{board.score}[/]")
        lines.append("")

        # Pattern lines and wall side by side
        lines.append("  [underline]Lines[/]      [underline]Wall[/]")

        for row in range(WALL_SIZE):
            # Pattern line (right-aligned to show capacity)
            line_size = PATTERN_LINE_SIZES[row]
            pattern = board.pattern_lines[row]

            if pattern is not None:
                color, count = pattern
                empty_count = line_size - count
                pattern_str = empty_slot_markup() * empty_count + tile_markup(color) * count
            else:
                pattern_str = empty_slot_markup() * line_size

            # Right-align pattern line (max 5 chars)
            padding = " " * (5 - line_size)
            pattern_display = padding + pattern_str

            # Wall row
            wall_row_parts: list[str] = []
            for col in range(WALL_SIZE):
                if board.wall[row, col]:
                    wall_row_parts.append(wall_filled_markup(WALL_PATTERN[row][col]))
                else:
                    wall_row_parts.append(wall_empty_markup(WALL_PATTERN[row][col]))
            wall_str = "".join(wall_row_parts)

            lines.append(f"  {pattern_display}  {wall_str}")

        # Floor line
        lines.append("")
        floor_parts: list[str] = []
        for i, penalty in enumerate(FLOOR_PENALTIES):
            if i < len(board.floor_line):
                floor_parts.append(tile_markup(board.floor_line[i]))
            else:
                floor_parts.append(f"[dim]{abs(penalty)}[/]")
        floor_str = " ".join(floor_parts)
        lines.append(f"  Floor: {floor_str}")

        self.update(Text.from_markup("\n".join(lines)))


class ActionItem(Static):
    """Single action item in the action list."""

    action: Action
    index: int
    tile_count: int
    prefix_text: str
    prefix_width: int
    is_continuation: bool
    _selected: bool

    def __init__(
        self,
        action: Action,
        index: int,
        tile_count: int,
        prefix_text: str,
        prefix_width: int,
        is_continuation: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.action = action
        self.index = index
        self.tile_count = tile_count
        self.prefix_text = prefix_text
        self.prefix_width = prefix_width
        self.is_continuation = is_continuation
        self._selected = False

    def set_selected(self, selected: bool) -> None:
        """Set selection state and update display."""
        if self._selected != selected:
            self._selected = selected
            if selected:
                self.add_class("selected")
            else:
                self.remove_class("selected")
            self.refresh()

    def render(self) -> Text:
        """Render the action item."""
        target = (
            f"line {self.action.target_pattern_line}"
            if self.action.target_pattern_line >= 0
            else "floor"
        )

        if self.is_continuation:
            # Continuation line: pad to align with previous target
            padding = " " * self.prefix_width
            text = f"{padding}{target}"
        else:
            # First line in group: show full text
            text = f"{self.prefix_text}{target}"

        if self._selected:
            return Text.from_markup(f"[reverse] > {text} [/]")
        else:
            return Text.from_markup(f"   {text}")


class ActionListWidget(ScrollableContainer):
    """Scrollable list of legal actions with keyboard navigation."""

    BINDINGS = [
        ("up", "select_previous", "Up"),
        ("down", "select_next", "Down"),
        ("k", "select_previous", "Up"),
        ("j", "select_next", "Down"),
    ]

    selected_index = reactive(0)

    actions: list[Action]
    action_items: list[ActionItem]
    _enabled: bool

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.can_focus = True
        self.actions = []
        self.action_items = []
        self._enabled = True

    def update_actions(
        self,
        actions: list[Action],
        game_state: GameState,
    ) -> None:
        """Update the list of available actions."""
        # Sort actions by their index (option ID)
        num_factories = game_state.num_factories
        sorted_actions = sorted(actions, key=lambda a: a.to_index(num_factories))
        self.actions = sorted_actions
        self.selected_index = 0

        # Remove old items
        self.remove_children()
        self.action_items = []

        if not sorted_actions:
            self.mount(Static("[dim]No actions available[/]"))
            return

        # Track previous action to detect groups
        prev_key: tuple[str, int, TileColor] | None = None

        for i, action in enumerate(sorted_actions):
            # Calculate tile count
            if action.source_type == "factory":
                tile_count = game_state.factories[action.source_id].count(action.tile_color)
            else:
                tile_count = game_state.center.count(action.tile_color)

            # Group key: (source_type, source_id, color)
            current_key = (action.source_type, action.source_id, action.tile_color)

            # Build prefix text (used for first item and padding calculation)
            source = (
                f"factory {action.source_id}"
                if action.source_type == "factory"
                else "center"
            )
            prefix_text = f"Take {tile_markup(action.tile_color)}({tile_count}) from {source} to "
            # Calculate visible width (tile displays as 1 char, markup doesn't count)
            prefix_width = len(f"Take X({tile_count}) from {source} to ")

            is_continuation = prev_key == current_key

            item = ActionItem(action, i, tile_count, prefix_text, prefix_width, is_continuation)
            self.action_items.append(item)
            self.mount(item)

            prev_key = current_key

        # Update selection
        self._update_selection()

    def _update_selection(self) -> None:
        """Update which item is selected."""
        for i, item in enumerate(self.action_items):
            item.set_selected(i == self.selected_index)

    def watch_selected_index(self, value: int) -> None:
        """React to selection changes."""
        self._update_selection()
        # Scroll selected item into view
        if self.action_items and 0 <= value < len(self.action_items):
            self.action_items[value].scroll_visible()

    def action_select_next(self) -> None:
        """Move selection down."""
        if self._enabled and self.action_items:
            self.selected_index = (self.selected_index + 1) % len(self.action_items)

    def action_select_previous(self) -> None:
        """Move selection up."""
        if self._enabled and self.action_items:
            self.selected_index = (self.selected_index - 1) % len(self.action_items)

    def select_next(self) -> None:
        """Public method for external calls."""
        self.action_select_next()

    def select_previous(self) -> None:
        """Public method for external calls."""
        self.action_select_previous()

    def get_selected_action(self) -> Action | None:
        """Get the currently selected action."""
        if self.action_items and 0 <= self.selected_index < len(self.actions):
            return self.actions[self.selected_index]
        return None

    def set_enabled(self, enabled: bool) -> None:
        """Enable/disable the action list."""
        self._enabled = enabled
        if enabled:
            self.remove_class("disabled")
        else:
            self.add_class("disabled")


class GameLogWidget(ScrollableContainer):
    """Scrollable log of game events."""

    _messages: list[str]
    _max_messages: int

    def __init__(self, max_messages: int = 100, **kwargs) -> None:
        super().__init__(**kwargs)
        self._messages = []
        self._max_messages = max_messages

    def add_message(self, message: str) -> None:
        """Add a message to the log."""
        self._messages.append(message)
        if len(self._messages) > self._max_messages:
            self._messages = self._messages[-self._max_messages:]
        self._refresh_display()

    def _refresh_display(self) -> None:
        """Refresh the log display."""
        self.remove_children()
        for msg in self._messages:
            self.mount(Static(Text.from_markup(msg)))
        # Scroll to bottom
        if self._messages:
            self.scroll_end(animate=False)

    def clear(self) -> None:
        """Clear all messages."""
        self._messages = []
        self._refresh_display()


class StatusBarWidget(Static):
    """Status bar showing game information."""

    def update_status(
        self,
        round_number: int,
        current_player: int,
        is_human: bool,
        message: str | None = None,
    ) -> None:
        """Update status text."""
        player_type = "Your" if is_human else f"Player {current_player}'s"

        if message:
            text = f"Round {round_number} | {message}"
        else:
            text = f"Round {round_number} | {player_type} turn"

        self.update(Text.from_markup(f"[bold]{text}[/]"))

    def show_game_over(self, winners: list[int], scores: list[int]) -> None:
        """Show game over message."""
        if len(winners) == 1:
            winner_text = f"Player {winners[0]} wins!"
        else:
            winner_text = f"Tie: Players {', '.join(str(w) for w in winners)}"

        scores_text = " | ".join(f"P{i}: {s}" for i, s in enumerate(scores))
        self.update(Text.from_markup(f"[bold yellow]GAME OVER - {winner_text}[/] | {scores_text}"))
