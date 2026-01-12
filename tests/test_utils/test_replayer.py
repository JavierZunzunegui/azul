"""Tests for GameReplayer."""

import os
import tempfile

import pytest

from azul.agents.random_agent import RandomAgent
from azul.game.constants import GamePhase
from azul.game.state import GameState
from azul.utils.game_recorder import GameRecorder
from azul.utils.game_replayer import GameReplayer


class TestGameReplayer:
    """Tests for GameReplayer class."""

    @pytest.fixture
    def temp_db(self):
        """Create a temporary database file."""
        fd, path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        yield path
        # Cleanup
        if os.path.exists(path):
            os.unlink(path)

    def record_game(
        self, db_path: str, num_players: int = 2, seed: int = 42
    ) -> int:
        """Helper to record a complete game and return game_id."""
        with GameRecorder(db_path) as recorder:
            state = GameState(num_players, seed=seed)
            agents = [RandomAgent(i, seed=seed + i) for i in range(num_players)]

            agent_types = [a.agent_type for a in agents]
            game_id = recorder.start_game(num_players, seed, agents_type=agent_types)

            turn_count = 0
            previous_round = 0

            while state.phase != GamePhase.GAME_OVER:
                if state.phase == GamePhase.FACTORY_OFFER:
                    # Record round setup on new round
                    if state.round_number != previous_round:
                        recorder.record_round_setup(
                            game_id=game_id,
                            round_number=state.round_number,
                            factories=state.factories,
                        )
                        previous_round = state.round_number

                    legal_actions = state.get_legal_actions()
                    if not legal_actions:
                        break

                    agent = agents[state.current_player]
                    action = agent.select_action(state, legal_actions)

                    recorder.record_turn(
                        game_id=game_id,
                        turn_number=turn_count,
                        round_number=state.round_number,
                        player_id=state.current_player,
                        agent_type=agent.agent_type,
                        action=action,
                        legal_actions=legal_actions,
                        num_factories=state.num_factories,
                    )

                    state.apply_action(action)
                    turn_count += 1

            winners = state.get_winners()
            final_scores = [b.score for b in state.player_boards]

            recorder.end_game(
                game_id=game_id,
                num_turns=turn_count,
                num_rounds=state.round_number,
                winners=winners,
                final_scores=final_scores,
            )

            return game_id

    def test_replay_recorded_game_succeeds(self, temp_db):
        """Test that replaying a recorded game succeeds."""
        game_id = self.record_game(temp_db, num_players=2, seed=42)

        with GameReplayer(temp_db) as replayer:
            result = replayer.replay_game(game_id)

        assert result.success
        assert result.game_id == game_id
        assert len(result.errors) == 0
        assert result.turns_replayed > 0
        assert result.final_scores_match
        assert result.final_winners_match

    def test_replay_validates_legal_actions(self, temp_db):
        """Test that legal actions are validated at each turn."""
        game_id = self.record_game(temp_db, num_players=2, seed=43)

        with GameReplayer(temp_db) as replayer:
            result = replayer.replay_game(game_id, verbose=False)

        # Should succeed with all legal actions matching
        assert result.success
        assert all(e.error_type != "legal_mask" for e in result.errors)

    def test_replay_validates_factory_setup(self, temp_db):
        """Test that factory setup is validated at each round."""
        game_id = self.record_game(temp_db, num_players=2, seed=44)

        with GameReplayer(temp_db) as replayer:
            result = replayer.replay_game(game_id, verbose=False)

        # Should succeed with all factory setups matching
        assert result.success
        assert all(e.error_type != "factory_setup" for e in result.errors)

    def test_replay_game_not_found(self, temp_db):
        """Test replay with non-existent game ID."""
        # Create the database structure by initializing a recorder
        with GameRecorder(temp_db):
            pass

        with GameReplayer(temp_db) as replayer:
            result = replayer.replay_game(9999)

        assert not result.success
        assert len(result.errors) == 1
        assert result.errors[0].error_type == "game_not_found"

    def test_replay_multiple_player_counts(self, temp_db):
        """Test replay works for 2, 3, and 4 player games."""
        for num_players in [2, 3, 4]:
            game_id = self.record_game(
                temp_db, num_players=num_players, seed=100 + num_players
            )

            with GameReplayer(temp_db) as replayer:
                result = replayer.replay_game(game_id)

            assert result.success, f"Failed for {num_players} players: {result.errors}"

    def test_replay_deterministic_with_same_seed(self, temp_db):
        """Test that replaying twice produces same result."""
        game_id = self.record_game(temp_db, num_players=2, seed=45)

        with GameReplayer(temp_db) as replayer:
            result1 = replayer.replay_game(game_id)
            result2 = replayer.replay_game(game_id)

        assert result1.success == result2.success
        assert result1.turns_replayed == result2.turns_replayed
        assert result1.final_scores_match == result2.final_scores_match

    def test_replay_verbose_mode(self, temp_db, capsys):
        """Test verbose output during replay."""
        game_id = self.record_game(temp_db, num_players=2, seed=46)

        with GameReplayer(temp_db) as replayer:
            replayer.replay_game(game_id, verbose=True)

        captured = capsys.readouterr()
        assert "Turn 0:" in captured.out
        assert "Legal actions validated" in captured.out
        assert "Final scores validated" in captured.out

    def test_context_manager(self, temp_db):
        """Test GameReplayer context manager."""
        game_id = self.record_game(temp_db, num_players=2, seed=47)

        with GameReplayer(temp_db) as replayer:
            result = replayer.replay_game(game_id)
            assert result.success

        # Connection should be closed after exiting context
