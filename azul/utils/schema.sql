-- Azul Game Recording Database Schema
-- Used by GameRecorder to store training data

-- Model checkpoints table: tracks checkpoints used for AI games
CREATE TABLE IF NOT EXISTS model_checkpoints (
    checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT,
    iteration INTEGER NOT NULL,
    checkpoint_path TEXT NOT NULL UNIQUE,
    checksum TEXT NOT NULL,  -- SHA256 hash of checkpoint file
    created_at TEXT NOT NULL
);

-- Index for faster checkpoint path lookups
CREATE INDEX IF NOT EXISTS idx_checkpoints_path ON model_checkpoints(checkpoint_path);

-- Games table: metadata about each recorded game
CREATE TABLE IF NOT EXISTS games (
    game_id INTEGER PRIMARY KEY AUTOINCREMENT,
    num_players INTEGER NOT NULL,
    seed INTEGER,
    created_at TEXT NOT NULL,
    num_turns INTEGER,
    num_rounds INTEGER,
    winners TEXT,  -- JSON array of winner player indices
    final_scores TEXT,  -- JSON array of final scores
    agents_type TEXT  -- JSON array of agent types for each player
);

-- Junction table: links games to checkpoints per player
CREATE TABLE IF NOT EXISTS game_player_checkpoints (
    game_id INTEGER NOT NULL,
    player_id INTEGER NOT NULL,
    checkpoint_id INTEGER NOT NULL REFERENCES model_checkpoints(checkpoint_id),
    PRIMARY KEY (game_id, player_id),
    FOREIGN KEY (game_id) REFERENCES games(game_id)
);

-- Turns table: individual turns/actions taken during games
CREATE TABLE IF NOT EXISTS turns (
    turn_id INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id INTEGER NOT NULL,
    turn_number INTEGER NOT NULL,
    round_number INTEGER NOT NULL,
    player_id INTEGER NOT NULL,
    agent_type TEXT NOT NULL,  -- e.g., "RandomAgent", "HumanAgent"
    action_index INTEGER NOT NULL,  -- Discrete action index for RL
    legal_mask TEXT NOT NULL,  -- JSON array of legal action indices
    state_snapshot TEXT,  -- Optional JSON state snapshot for debugging
    FOREIGN KEY (game_id) REFERENCES games(game_id)
);

-- Index for faster game lookups
CREATE INDEX IF NOT EXISTS idx_turns_game_id ON turns(game_id);

-- Round setups table: factory tile distributions at start of each round
CREATE TABLE IF NOT EXISTS round_setups (
    setup_id INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id INTEGER NOT NULL,
    round_number INTEGER NOT NULL,
    factories TEXT NOT NULL,  -- JSON array of tile strings (e.g., ["BBRW", "RRKK", ...])
    FOREIGN KEY (game_id) REFERENCES games(game_id),
    UNIQUE(game_id, round_number)
);

-- Index for faster round setup lookups
CREATE INDEX IF NOT EXISTS idx_round_setups_game_id ON round_setups(game_id);
