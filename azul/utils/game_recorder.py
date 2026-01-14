"""Game recording to SQLite database for training data generation."""

import hashlib
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import List

from azul.game.state import GameState
from azul.game.action import Action
from azul.game.tile import TileColor


class GameRecorder:
    """Records games to SQLite database for training and analysis."""

    db_path: str
    _conn: sqlite3.Connection | None

    def __init__(self, db_path: str = "data/games.db"):
        """
        Initialize recorder with database path.

        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self._conn = None
        self._ensure_database()

    def _ensure_database(self) -> None:
        """Create database directory and tables if they don't exist."""
        # Create directory if needed
        db_dir = Path(self.db_path).parent
        db_dir.mkdir(parents=True, exist_ok=True)

        # Load and execute schema from SQL file
        schema_path = Path(__file__).parent / "schema.sql"
        with open(schema_path, 'r') as f:
            schema_sql = f.read()

        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.executescript(schema_sql)
        conn.commit()


    def _get_connection(self) -> sqlite3.Connection:
        """Get or create database connection."""
        if self._conn is None:
            self._conn = sqlite3.connect(self.db_path)
            self._conn.row_factory = sqlite3.Row
        return self._conn

    def get_or_create_checkpoint(
        self,
        iteration: int,
        checkpoint_path: str,
        checksum: str
    ) -> int:
        """
        Get existing checkpoint_id or create a new entry.

        Args:
            iteration: Training iteration number
            checkpoint_path: Path to checkpoint file
            checksum: SHA256 hash of checkpoint file

        Returns:
            checkpoint_id for this checkpoint
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        # Try to find existing checkpoint by path
        cursor.execute(
            "SELECT checkpoint_id FROM model_checkpoints WHERE checkpoint_path = ?",
            (checkpoint_path,)
        )
        row = cursor.fetchone()
        if row is not None:
            return row[0]

        # Create new checkpoint entry
        cursor.execute(
            """
            INSERT INTO model_checkpoints (iteration, checkpoint_path, checksum, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (iteration, checkpoint_path, checksum, datetime.now().isoformat())
        )
        conn.commit()

        assert cursor.lastrowid is not None, "Failed to get checkpoint_id after INSERT"
        return cursor.lastrowid

    @staticmethod
    def compute_checksum(file_path: str) -> str:
        """
        Compute SHA256 checksum of a file.

        Args:
            file_path: Path to file

        Returns:
            Hex-encoded SHA256 hash
        """
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)
        return sha256.hexdigest()

    def start_game(
        self,
        num_players: int,
        seed: int | None = None,
        agents_type: list[str] | None = None
    ) -> int:
        """
        Start recording a new game.

        Args:
            num_players: Number of players in the game
            seed: Random seed used for the game
            agents_type: List of agent type names for each player

        Returns:
            game_id for this game
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        agents_type_json = json.dumps(agents_type) if agents_type else None

        cursor.execute(
            """
            INSERT INTO games (num_players, seed, created_at, agents_type)
            VALUES (?, ?, ?, ?)
            """,
            (num_players, seed, datetime.now().isoformat(), agents_type_json)
        )
        conn.commit()

        assert cursor.lastrowid is not None, "Failed to get game_id after INSERT"
        return cursor.lastrowid

    def record_player_checkpoint(
        self,
        game_id: int,
        player_id: int,
        checkpoint_id: int
    ) -> None:
        """
        Record which checkpoint a player used in a game.

        Args:
            game_id: Game ID from start_game()
            player_id: Player index (0-based)
            checkpoint_id: Checkpoint ID from get_or_create_checkpoint()
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute(
            """
            INSERT INTO game_player_checkpoints (game_id, player_id, checkpoint_id)
            VALUES (?, ?, ?)
            """,
            (game_id, player_id, checkpoint_id)
        )
        conn.commit()

    def record_turn(
        self,
        game_id: int,
        turn_number: int,
        round_number: int,
        player_id: int,
        agent_type: str,
        action: Action,
        legal_actions: List[Action],
        num_factories: int,
        state: GameState | None = None
    ) -> None:
        """
        Record a single turn.

        Args:
            game_id: Game ID from start_game()
            turn_number: Sequential turn number (0-indexed)
            round_number: Current round number
            player_id: Player who took the action
            agent_type: Type of agent (e.g., "RandomAgent")
            action: The action taken
            legal_actions: List of all legal actions
            num_factories: Number of factories (for action indexing)
            state: Optional game state snapshot for debugging
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        # Convert action to index
        action_index = action.to_index(num_factories)

        # Create legal action mask as JSON array of indices
        legal_indices = [la.to_index(num_factories) for la in legal_actions]
        legal_mask_json = json.dumps(legal_indices)

        # Optional state serialization
        state_snapshot = None
        if state is not None:
            state_snapshot = self._serialize_state(state)

        cursor.execute(
            """
            INSERT INTO turns (game_id, turn_number, round_number, player_id,
                              agent_type, action_index, legal_mask, state_snapshot)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (game_id, turn_number, round_number, player_id,
             agent_type, action_index, legal_mask_json, state_snapshot)
        )
        conn.commit()

    def record_round_setup(
        self,
        game_id: int,
        round_number: int,
        factories: List[List[TileColor]]
    ) -> None:
        """
        Record factory tile distributions at the start of a round.

        Args:
            game_id: Game ID from start_game()
            round_number: Round number (1-indexed)
            factories: List of factories, each containing a list of TileColor
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        # Convert factories to compact string format (e.g., ["BBRW", "RRKK", ...])
        factory_strings = [
            "".join(str(tile) for tile in factory)
            for factory in factories
        ]
        factories_json = json.dumps(factory_strings)

        cursor.execute(
            """
            INSERT INTO round_setups (game_id, round_number, factories)
            VALUES (?, ?, ?)
            """,
            (game_id, round_number, factories_json)
        )
        conn.commit()

    def end_game(
        self,
        game_id: int,
        num_turns: int,
        num_rounds: int,
        winners: List[int],
        final_scores: List[int]
    ) -> None:
        """
        Finalize game recording with results.

        Args:
            game_id: Game ID from start_game()
            num_turns: Total number of turns
            num_rounds: Total number of rounds
            winners: List of winner player indices
            final_scores: Final scores for each player
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute(
            """
            UPDATE games
            SET num_turns = ?, num_rounds = ?, winners = ?, final_scores = ?
            WHERE game_id = ?
            """,
            (num_turns, num_rounds, json.dumps(winners),
             json.dumps(final_scores), game_id)
        )
        conn.commit()

    def get_game(self, game_id: int) -> dict | None:
        """
        Retrieve a game and all its turns.

        Args:
            game_id: Game ID to retrieve

        Returns:
            Dictionary with game metadata and turns, or None if not found
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        # Get game metadata
        cursor.execute("SELECT * FROM games WHERE game_id = ?", (game_id,))
        game_row = cursor.fetchone()

        if game_row is None:
            return None

        game = dict(game_row)
        game['winners'] = json.loads(game['winners']) if game['winners'] else []
        game['final_scores'] = json.loads(game['final_scores']) if game['final_scores'] else []

        # Get turns
        cursor.execute(
            "SELECT * FROM turns WHERE game_id = ? ORDER BY turn_number",
            (game_id,)
        )
        turns = []
        for row in cursor.fetchall():
            turn = dict(row)
            # Parse legal_mask JSON array
            turn['legal_mask'] = json.loads(turn['legal_mask'])
            if turn['state_snapshot']:
                turn['state_snapshot'] = json.loads(turn['state_snapshot'])
            turns.append(turn)

        game['turns'] = turns

        # Get round setups
        cursor.execute(
            "SELECT * FROM round_setups WHERE game_id = ? ORDER BY round_number",
            (game_id,)
        )
        round_setups = []
        for row in cursor.fetchall():
            setup = dict(row)
            setup['factories'] = json.loads(setup['factories'])
            round_setups.append(setup)

        game['round_setups'] = round_setups
        return game

    def get_recent_games(self, limit: int = 10) -> List[dict]:
        """
        Get most recent games metadata.

        Args:
            limit: Maximum number of games to return

        Returns:
            List of game metadata dictionaries (without turns)
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute(
            "SELECT * FROM games ORDER BY game_id DESC LIMIT ?",
            (limit,)
        )

        games = []
        for row in cursor.fetchall():
            game = dict(row)
            game['winners'] = json.loads(game['winners']) if game['winners'] else []
            game['final_scores'] = json.loads(game['final_scores']) if game['final_scores'] else []
            games.append(game)

        return games

    def get_game_count(self) -> int:
        """
        Get total number of recorded games.

        Returns:
            Number of games in database
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM games")
        return cursor.fetchone()[0]

    def get_turn_count(self) -> int:
        """
        Get total number of recorded turns.

        Returns:
            Number of turns in database
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM turns")
        return cursor.fetchone()[0]

    def _serialize_state(self, state: GameState) -> str:
        """
        Serialize game state to JSON.

        Args:
            state: GameState to serialize

        Returns:
            JSON string representation
        """
        data = {
            'num_players': state.num_players,
            'current_player': state.current_player,
            'round_number': state.round_number,
            'phase': state.phase,
            'factories': [[t.name for t in f] for f in state.factories],
            'center': [t.name for t in state.center],
            'scores': [b.score for b in state.player_boards]
        }
        return json.dumps(data)

    def close(self) -> None:
        """Close database connection."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> 'GameRecorder':
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit."""
        self.close()
