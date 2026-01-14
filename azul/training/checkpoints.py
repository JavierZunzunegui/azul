"""Checkpoint management for PPO training."""

import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn


class CheckpointManager:
    """
    Manage training checkpoints with automatic cleanup.

    Saves checkpoints in format: checkpoint_{iteration:06d}.pt
    Keeps only the most recent max_checkpoints to save disk space.
    """

    def __init__(self, checkpoint_dir: str = "checkpoints", max_checkpoints: int = 5):
        """
        Initialize checkpoint manager.

        Args:
            checkpoint_dir: Directory to save checkpoints
            max_checkpoints: Maximum number of checkpoints to keep
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.max_checkpoints = max_checkpoints
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(
        self,
        iteration: int,
        network: nn.Module,
        optimizer: torch.optim.Optimizer,
        opponent_network: nn.Module,
        config: Any,  # PPOConfig
        metrics: Dict[str, float],
        total_steps: int,
    ) -> Path:
        """
        Save training checkpoint.

        Args:
            iteration: Current training iteration
            network: Main policy network
            optimizer: Optimizer state
            opponent_network: Opponent network (lagged copy)
            config: Training configuration
            metrics: Latest training metrics
            total_steps: Total environment steps taken

        Returns:
            Path to saved checkpoint
        """
        checkpoint_path = self.checkpoint_dir / f"checkpoint_{iteration:06d}.pt"

        # Build checkpoint dict
        checkpoint = {
            "iteration": iteration,
            "network_state_dict": network.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "opponent_network_state_dict": opponent_network.state_dict(),
            "config": config,
            "metrics": metrics,
            "timestamp": datetime.datetime.now().isoformat(),
            "total_steps": total_steps,
        }

        # Atomic write: write to temp file, then rename
        temp_path = checkpoint_path.with_suffix(".pt.tmp")
        torch.save(checkpoint, temp_path)
        temp_path.rename(checkpoint_path)

        # Cleanup old checkpoints
        self._cleanup_old_checkpoints()

        return checkpoint_path

    def load_checkpoint(
        self,
        path: Path,
        network: nn.Module,
        optimizer: torch.optim.Optimizer,
        opponent_network: nn.Module,
    ) -> Tuple[int, Any, Dict[str, float], int]:
        """
        Load checkpoint and restore state.

        Args:
            path: Path to checkpoint file
            network: Network to load state into
            optimizer: Optimizer to load state into
            opponent_network: Opponent network to load state into

        Returns:
            Tuple of (iteration, config, metrics, total_steps)

        Raises:
            FileNotFoundError: If checkpoint doesn't exist
            RuntimeError: If checkpoint is corrupted
        """
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        try:
            checkpoint = torch.load(path, weights_only=False)
        except Exception as e:
            raise RuntimeError(f"Failed to load checkpoint {path}: {e}") from e

        # Load state dicts
        network.load_state_dict(checkpoint["network_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        opponent_network.load_state_dict(checkpoint["opponent_network_state_dict"])

        # Extract metadata
        iteration = checkpoint["iteration"]
        config = checkpoint["config"]
        metrics = checkpoint.get("metrics", {})
        total_steps = checkpoint.get("total_steps", 0)

        return iteration, config, metrics, total_steps

    def get_latest_checkpoint(self) -> Optional[Path]:
        """
        Find most recent checkpoint by iteration number.

        Returns:
            Path to latest checkpoint, or None if no checkpoints exist
        """
        checkpoint_files = list(self.checkpoint_dir.glob("checkpoint_*.pt"))

        if not checkpoint_files:
            return None

        # Extract iteration numbers and find max
        def get_iteration(path: Path) -> int:
            try:
                # Parse "checkpoint_000100.pt" -> 100
                return int(path.stem.split("_")[1])
            except (IndexError, ValueError):
                return -1

        latest = max(checkpoint_files, key=get_iteration)
        return latest

    def _cleanup_old_checkpoints(self) -> None:
        """
        Keep only max_checkpoints most recent checkpoints.

        Deletes oldest checkpoints if more than max_checkpoints exist.
        """
        checkpoint_files = list(self.checkpoint_dir.glob("checkpoint_*.pt"))

        if len(checkpoint_files) <= self.max_checkpoints:
            return

        # Sort by iteration number
        def get_iteration(path: Path) -> int:
            try:
                return int(path.stem.split("_")[1])
            except (IndexError, ValueError):
                return -1

        sorted_checkpoints = sorted(checkpoint_files, key=get_iteration)

        # Delete oldest checkpoints
        num_to_delete = len(sorted_checkpoints) - self.max_checkpoints
        for checkpoint in sorted_checkpoints[:num_to_delete]:
            checkpoint.unlink()
