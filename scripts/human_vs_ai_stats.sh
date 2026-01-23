#!/bin/bash
# Show human vs AI win statistics grouped by AI checkpoint

DB_PATH="${1:-data/games.db}"

if [ ! -f "$DB_PATH" ]; then
    echo "Error: Database not found at $DB_PATH"
    exit 1
fi

sqlite3 -header -column "$DB_PATH" <<'EOF'
WITH human_vs_ai_games AS (
    SELECT
        g.game_id,
        g.agents_type,
        g.winners,
        -- Find human player index (0 or 1) - matches any agent with "Human" in name
        CASE
            WHEN json_extract(g.agents_type, '$[0]') LIKE '%Human%' THEN 0
            ELSE 1
        END AS human_idx,
        -- Find AI player index
        CASE
            WHEN json_extract(g.agents_type, '$[0]') LIKE '%Human%' THEN 1
            ELSE 0
        END AS ai_idx
    FROM games g
    WHERE g.agents_type LIKE '%Human%'
      AND g.agents_type LIKE '%NeuralAgent%'
      AND g.winners IS NOT NULL
)
SELECT
    mc.checkpoint_path AS checkpoint,
    mc.iteration,
    hvag.human_idx AS human_pos,
    COUNT(*) AS total_games,
    SUM(CASE WHEN instr(hvag.winners, CAST(hvag.ai_idx AS TEXT)) > 0 THEN 1 ELSE 0 END) AS ai_wins,
    SUM(CASE WHEN instr(hvag.winners, CAST(hvag.human_idx AS TEXT)) > 0 THEN 1 ELSE 0 END) AS human_wins,
    SUM(CASE
        WHEN instr(hvag.winners, '0') > 0 AND instr(hvag.winners, '1') > 0 THEN 1
        ELSE 0
    END) AS ties
FROM human_vs_ai_games hvag
JOIN game_player_checkpoints gpc ON hvag.game_id = gpc.game_id AND gpc.player_id = hvag.ai_idx
JOIN model_checkpoints mc ON gpc.checkpoint_id = mc.checkpoint_id
GROUP BY mc.checkpoint_id, hvag.human_idx
ORDER BY mc.iteration, hvag.human_idx;
EOF
