"""Human agent for interactive Azul gameplay."""

from typing import List

from azul.game.state import GameState
from azul.game.action import Action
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

        # Display legal actions
        print("\n" + "=" * 60)
        print("LEGAL ACTIONS:")
        print("=" * 60)

        for i, action in enumerate(legal_actions, start=1):
            # Count tiles being taken
            if action.source_type == "factory":
                tile_count = state.factories[action.source_id].count(action.tile_color)
            else:  # center
                tile_count = state.center.count(action.tile_color)

            # Format action with tile count
            source = f"factory {action.source_id}" if action.source_type == "factory" else "center"
            target = f"line {action.target_pattern_line}" if action.target_pattern_line >= 0 else "floor"
            print(f"  {i}. Take {action.tile_color}({tile_count}) from {source} to {target}")

        # Prompt for input with validation
        while True:
            try:
                choice = input(f"\nPlayer {self.player_id}, select action (1-{len(legal_actions)}, or 'q' to quit): ").strip()

                # Handle quit command
                if choice.lower() == 'q':
                    print("\nGame quit by user")
                    raise KeyboardInterrupt("Game quit by user")

                # Parse action number
                action_num = int(choice)
                if 1 <= action_num <= len(legal_actions):
                    print()  # Blank line for readability
                    return legal_actions[action_num - 1]
                else:
                    print(f"Invalid choice. Please enter a number between 1 and {len(legal_actions)}")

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

        # Display current player's board
        print(f"\nYOUR BOARD (Player {self.player_id}):")
        print(state.player_boards[self.player_id])

        # Display all player scores
        print("\nSCORES:")
        for i, board in enumerate(state.player_boards):
            marker = " (YOU)" if i == self.player_id else ""
            print(f"  Player {i}: {board.score}{marker}")
