"""Experience buffer for PPO training with GAE computation."""

from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional

import numpy as np
import numpy.typing as npt
import torch


@dataclass
class Experience:
    """Single timestep experience."""

    observation: Dict[str, npt.NDArray[np.float32]]  # Numpy dict from ObservationBuilder
    action: int  # Action index
    log_prob: float  # Log probability of action
    value: float  # State value estimate
    reward: float  # Immediate reward
    done: bool  # Episode termination flag
    legal_mask: npt.NDArray[np.bool_]  # Boolean mask (action_space_size,)


class ExperienceBuffer:
    """
    Buffer for storing trajectory data and computing GAE.

    Stores experiences as numpy arrays to minimize memory, converts to
    tensors only when yielding batches for training.
    """

    def __init__(self, max_size: int = 10000):
        """
        Initialize experience buffer.

        Args:
            max_size: Maximum number of experiences to store (safety limit)
        """
        self.max_size = max_size
        self.experiences: List[Experience] = []
        self.advantages: Optional[npt.NDArray[np.float32]] = None
        self.returns: Optional[npt.NDArray[np.float32]] = None

    def add(self, exp: Experience) -> None:
        """
        Add single experience to buffer.

        Args:
            exp: Experience to add

        Raises:
            ValueError: If buffer is full
        """
        if len(self.experiences) >= self.max_size:
            raise ValueError(
                f"Buffer full (max_size={self.max_size}). "
                f"Call clear() before adding more experiences."
            )
        self.experiences.append(exp)

    def compute_returns_and_advantages(
        self, last_value: float, gamma: float = 0.99, gae_lambda: float = 0.95
    ) -> None:
        """
        Compute GAE advantages and returns.

        Implements Generalized Advantage Estimation (GAE):
        For each timestep t from T-1 down to 0:
            delta_t = reward_t + gamma * V(s_{t+1}) * (1-done_t) - V(s_t)
            advantage_t = delta_t + gamma * lambda * (1-done_t) * advantage_{t+1}
            return_t = advantage_t + V(s_t)

        Args:
            last_value: Bootstrap value for last state (0 if terminal)
            gamma: Discount factor
            gae_lambda: GAE lambda parameter

        Raises:
            ValueError: If buffer is empty
        """
        if len(self.experiences) == 0:
            raise ValueError("Cannot compute advantages on empty buffer")

        T = len(self.experiences)
        advantages = np.zeros(T, dtype=np.float32)
        returns = np.zeros(T, dtype=np.float32)

        # Extract rewards, values, dones from experiences
        rewards = np.array([exp.reward for exp in self.experiences], dtype=np.float32)
        values = np.array([exp.value for exp in self.experiences], dtype=np.float32)
        dones = np.array([exp.done for exp in self.experiences], dtype=np.bool_)

        # Backward iteration for GAE
        gae = 0.0
        next_value = last_value

        for t in reversed(range(T)):
            # TD error
            if dones[t]:
                next_value = 0.0

            delta = rewards[t] + gamma * next_value - values[t]

            # GAE recursion
            if dones[t]:
                gae = delta
            else:
                gae = delta + gamma * gae_lambda * gae

            advantages[t] = gae
            next_value = values[t]

        # Returns = advantages + values
        returns = advantages + values

        # Normalize advantages (critical for stability)
        self.advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        self.returns = returns

    def get_batches(
        self, batch_size: int, device: str = "cpu", shuffle: bool = True
    ) -> Iterator[Dict[str, torch.Tensor]]:
        """
        Yield minibatches as tensor dicts.

        Converts observations from list of dicts to dict of batched tensors.

        Args:
            batch_size: Size of minibatches
            device: Device to place tensors on
            shuffle: Whether to shuffle experiences before batching

        Yields:
            Dict with keys:
                - 'observations': Dict[str, Tensor] with batch dimension
                - 'actions': (batch,) int tensor
                - 'old_log_probs': (batch,) float tensor
                - 'advantages': (batch,) float tensor
                - 'returns': (batch,) float tensor
                - 'legal_masks': (batch, action_space) bool tensor

        Raises:
            ValueError: If advantages not computed yet
        """
        if self.advantages is None or self.returns is None:
            raise ValueError(
                "Must call compute_returns_and_advantages() before get_batches()"
            )

        num_experiences = len(self.experiences)
        indices = np.arange(num_experiences)

        if shuffle:
            np.random.shuffle(indices)

        # Iterate over batches
        for start_idx in range(0, num_experiences, batch_size):
            end_idx = min(start_idx + batch_size, num_experiences)
            batch_indices = indices[start_idx:end_idx]

            # Extract batch data
            batch_exps = [self.experiences[i] for i in batch_indices]

            # Convert observations: list of dicts -> dict of batched tensors
            obs_batch = self._batch_observations(batch_exps, device)

            # Convert other fields to tensors
            actions = torch.tensor(
                [exp.action for exp in batch_exps], dtype=torch.long, device=device
            )
            old_log_probs = torch.tensor(
                [exp.log_prob for exp in batch_exps], dtype=torch.float32, device=device
            )
            advantages_batch = torch.tensor(
                self.advantages[batch_indices], dtype=torch.float32, device=device
            )
            returns_batch = torch.tensor(
                self.returns[batch_indices], dtype=torch.float32, device=device
            )

            # Stack legal masks
            legal_masks = torch.tensor(
                np.stack([exp.legal_mask for exp in batch_exps]),
                dtype=torch.bool,
                device=device,
            )

            batch_dict: Dict[str, torch.Tensor | Dict[str, torch.Tensor]] = {
                "actions": actions,
                "old_log_probs": old_log_probs,
                "advantages": advantages_batch,
                "returns": returns_batch,
                "legal_masks": legal_masks,
            }
            batch_dict["observations"] = obs_batch

            yield batch_dict  # type: ignore[misc]

    def _batch_observations(
        self, batch_exps: List[Experience], device: str
    ) -> Dict[str, torch.Tensor]:
        """
        Convert list of observation dicts to dict of batched tensors.

        Args:
            batch_exps: List of experiences
            device: Device to place tensors on

        Returns:
            Dict of batched tensors with batch dimension first
        """
        # Get all observation keys from first experience
        obs_keys = batch_exps[0].observation.keys()

        obs_batch = {}
        for key in obs_keys:
            # Stack numpy arrays for this key
            arrays = [exp.observation[key] for exp in batch_exps]
            stacked = np.stack(arrays, axis=0)  # (batch, ...)

            # Convert to tensor
            obs_batch[key] = torch.from_numpy(stacked).to(device)

        return obs_batch

    def clear(self) -> None:
        """Clear buffer for next iteration."""
        self.experiences.clear()
        self.advantages = None
        self.returns = None

    def __len__(self) -> int:
        """Return number of experiences in buffer."""
        return len(self.experiences)
