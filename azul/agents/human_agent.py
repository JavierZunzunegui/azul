"""Human agent for interactive Azul gameplay."""

from typing import List

from azul.game.state import GameState
from azul.game.action import Action
from azul.game.constants import WALL_PATTERN, WALL_SIZE
from azul.agents.base_agent import BaseAgent


class HumanAgent(BaseAgent):
    """Agent that prompts human player for input via console."""

    def __init__(self, player_id: int):
        """
        Initialize human agent.

        Args:
            player_id: Player ID this agent is playing as
        """
        super().__init__(player_id)

    def select_action(self, state: GameState, legal_actions: List[Action]) -> Action:
        """
        Display game state and prompt user to select action.

        Args:
            state: Current game state
            legal_actions: List of legal actions

        Returns:
            Selected action

        Raises:
            KeyboardInterrupt: If user quits with 'q' or Ctrl+C
        """
        # Display current game state
        self._display_game_state(state)

        # Display legal actions sorted by action index
        print("\n" + "=" * 60)
        print("LEGAL ACTIONS:")
        print("=" * 60)

        # Build list of (action_index, action) tuples and sort by index
        num_factories = state.num_factories
        indexed_actions = [
            (action.to_index(num_factories), action)
            for action in legal_actions
        ]
        indexed_actions.sort(key=lambda x: x[0])

        # Build lookup for valid indices
        valid_indices = {idx for idx, _ in indexed_actions}

        prev_group = None  # (source_type, source_id, color)
        target_column = 0  # Column position where target starts

        for action_idx, action in indexed_actions:
            # Determine current group (same source and color)
            current_group = (action.source_type, action.source_id, action.tile_color)

            # Format target
            target = f"line {action.target_pattern_line}" if action.target_pattern_line >= 0 else "floor"

            if current_group != prev_group:
                # New group - print full line
                if action.source_type == "factory":
                    tile_count = state.factories[action.source_id].count(action.tile_color)
                else:  # center
                    tile_count = state.center.count(action.tile_color)

                source = f"factory {action.source_id}" if action.source_type == "factory" else "center"
                prefix = f"  {action_idx}. Take {action.tile_color}({tile_count}) from {source} to "
                print(f"{prefix}{target}")
                target_column = len(prefix)
                prev_group = current_group
            else:
                # Same group - print abbreviated line with aligned target
                idx_str = f"  {action_idx}."
                padding = " " * (target_column - len(idx_str))
                print(f"{idx_str}{padding}{target}")

        # Build lookup from index to action
        index_to_action = {idx: action for idx, action in indexed_actions}

        # Prompt for input with validation
        while True:
            try:
                choice = input(f"\nPlayer {self.player_id}, select action index (or 'q' to quit): ").strip()

                # Handle quit command
                if choice.lower() == 'q':
                    print("\nGame quit by user")
                    raise KeyboardInterrupt("Game quit by user")

                # Parse action index
                action_idx = int(choice)
                if action_idx in valid_indices:
                    print()  # Blank line for readability
                    return index_to_action[action_idx]
                else:
                    print("Invalid choice. Please enter a valid action index from the list above.")

            except ValueError:
                print("Invalid input. Please enter a number.")

            except (KeyboardInterrupt, EOFError):
                print("\nGame interrupted by user")
                raise

    def _display_game_state(self, state: GameState) -> None:
        """
        Display current game state for human player.

        Args:
            state: Current game state
        """
        print("\n" + "=" * 60)
        print(f"YOUR TURN - Player {self.player_id}")
        print("=" * 60)

        # Display factories
        print("\nFACTORIES:")
        for i, factory in enumerate(state.factories):
            if factory:
                tiles = [str(tile) for tile in factory]
                print(f"  Factory {i}: {tiles}")
            else:
                print(f"  Factory {i}: (empty)")

        # Display center
        if state.center:
            center_tiles = [str(tile) for tile in state.center]
            print(f"\nCENTER: {center_tiles}")
        else:
            print("\nCENTER: (empty)")

        # Display all player boards side by side
        self._display_boards_side_by_side(state)

        # Display all player scores
        print("\nSCORES:")
        for i, board in enumerate(state.player_boards):
            marker = " (YOU)" if i == self.player_id else ""
            print(f"  Player {i}: {board.score}{marker}")

    def _display_boards_side_by_side(self, state: GameState) -> None:
        """Display all player boards side by side."""
        num_players = len(state.player_boards)
        column_width = 22
        separator = "  "

        # Build header line
        headers = []
        for i in range(num_players):
            if i == self.player_id:
                header = f"YOUR BOARD (Player {i})"
            else:
                header = f"Player {i}"
            headers.append(header.ljust(column_width))
        print("\n" + separator.join(headers))

        # Convert each board to lines
        board_lines_list = []
        for board in state.player_boards:
            lines = str(board).split("\n")
            board_lines_list.append(lines)

        # Find max number of lines
        max_lines = max(len(lines) for lines in board_lines_list)

        # Pad all boards to same number of lines
        for lines in board_lines_list:
            while len(lines) < max_lines:
                lines.append("")

        # Build positions column (wall pattern reference)
        # Wall header is at index 7, wall rows at indices 8-12
        positions_column = [""] * max_lines
        wall_header_idx = 7
        positions_column[wall_header_idx] = "|  Positions:"
        for row in range(WALL_SIZE):
            pattern_str = "".join(str(c) for c in WALL_PATTERN[row])
            positions_column[wall_header_idx + 1 + row] = f"|    {pattern_str}"

        # Print line by line
        for line_idx in range(max_lines):
            row_parts = []
            for board_lines in board_lines_list:
                row_parts.append(board_lines[line_idx].ljust(column_width))
            line = separator.join(row_parts)
            if positions_column[line_idx]:
                line += "  " + positions_column[line_idx]
            print(line)
