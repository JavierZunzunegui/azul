"""PPO trainer for Azul RL agent."""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from azul.env.observation import ObservationBuilder
from azul.env.opponents import SelfPlayOpponent
from azul.env.reward import RewardConfig
from azul.env.vec_env import VecAzulEnv
from azul.game.constants import FACTORIES_BY_PLAYER_COUNT
from azul.models.shared_network import AzulNetwork
from azul.training.checkpoints import CheckpointManager
from azul.training.evaluator import Evaluator
from azul.training.experience_buffer import Experience, ExperienceBuffer


@dataclass
class PPOConfig:
    """PPO training configuration."""

    # Optimizer
    learning_rate: float = 3e-4

    # PPO
    gamma: float = 0.99  # Discount factor
    gae_lambda: float = 0.95  # GAE parameter
    clip_epsilon: float = 0.2  # PPO clipping range
    value_loss_coef: float = 0.5  # Value loss weight
    entropy_coef: float = 0.01  # Entropy bonus
    max_grad_norm: float = 0.5  # Gradient clipping

    # Reward shaping
    score_differential_weight: float = 0.01
    terminal_score_diff_weight: float = 0.0

    # Training
    steps_per_iteration: int = 2048  # ~1-2 games @ 2 players
    num_epochs: int = 4  # Train epochs per iteration
    batch_size: int = 256  # Minibatch size
    num_envs: int = 8  # Parallel environments for collection

    # Self-play
    opponent_update_freq: int = 100  # Update opponent every N iters

    # Evaluation
    eval_frequency: int = 50  # Evaluate every N iters
    eval_episodes: int = 20  # Episodes per evaluation

    # Environment
    num_players: int = 2
    device: str = "cpu"
    seed: int | None = None  # Random seed; None means use random seed each run


class PPOTrainer:
    """
    Main PPO training loop orchestrator with self-play.

    Implements PPO (Proximal Policy Optimization) algorithm:
    1. Collect trajectories using current policy
    2. Compute GAE advantages
    3. Train for K epochs on collected data
    4. Update opponent network periodically
    5. Evaluate and checkpoint
    """

    def __init__(
        self,
        network: AzulNetwork,
        config: PPOConfig,
        checkpoint_manager: CheckpointManager,
        evaluator: Evaluator,
        log_dir: Optional[str] = None,
    ):
        """
        Initialize PPO trainer.

        Args:
            network: Actor-critic network to train
            config: Training configuration
            checkpoint_manager: Checkpoint manager for saving/loading
            evaluator: Evaluator for measuring performance
            log_dir: Directory for TensorBoard logs (None to disable)
        """
        self.network = network.to(config.device)
        self.config = config
        self.checkpoint_manager = checkpoint_manager
        self.evaluator = evaluator

        # TensorBoard logging
        self.writer: Optional[SummaryWriter] = None
        if log_dir is not None:
            self.writer = SummaryWriter(log_dir)

        # Optimizer
        self.optimizer = torch.optim.Adam(
            self.network.parameters(), lr=config.learning_rate
        )

        # Opponent network (clone)
        self.opponent_network = AzulNetwork().to(config.device)
        self.opponent_network.load_state_dict(self.network.state_dict())

        # Components
        self.obs_builder = ObservationBuilder()
        # Separate buffer per environment for correct GAE computation
        self.experience_buffers: List[ExperienceBuffer] = [
            ExperienceBuffer() for _ in range(config.num_envs)
        ]

        # Tracking
        self.current_iteration = 0
        self.total_steps = 0

        # For GAE bootstrap value computation (now vectorized)
        self.last_obs: Optional[Dict[str, np.ndarray]] = None
        self.last_dones: Optional[np.ndarray] = None

        # Create vectorized environment
        self.vec_env = self._create_vec_env()

    def train(self, total_iterations: int) -> None:
        """
        Main training loop.

        Args:
            total_iterations: Total number of training iterations to run
        """
        for iteration in range(self.current_iteration, total_iterations):
            self.current_iteration = iteration

            # 1. Collect trajectories
            t0 = time.time()
            collection_metrics = self._collect_trajectories()
            collect_time = time.time() - t0

            # 2. Compute advantages per env + 3. Train for K epochs
            t0 = time.time()
            last_values = self._compute_last_values()
            for i, buf in enumerate(self.experience_buffers):
                buf.compute_returns_and_advantages(
                    last_values[i], self.config.gamma, self.config.gae_lambda
                )
            training_metrics = self._train_epochs()
            train_time = time.time() - t0

            # 4. Update opponent network
            if (iteration + 1) % self.config.opponent_update_freq == 0:
                self._update_opponent()

            # 5. Evaluate
            t0 = time.time()
            eval_metrics = {}
            if (iteration + 1) % self.config.eval_frequency == 0:
                eval_metrics = self.evaluator.evaluate(
                    self.network, self.config.eval_episodes
                )
            eval_time = time.time() - t0

            # 6. Checkpoint
            if (iteration + 1) % 100 == 0:
                metrics = {**collection_metrics, **training_metrics, **eval_metrics}
                self.checkpoint_manager.save_checkpoint(
                    iteration + 1,
                    self.network,
                    self.optimizer,
                    self.opponent_network,
                    self.config,
                    metrics,
                    self.total_steps,
                )

            # 7. Log metrics
            timing_metrics = {
                "time/collect": collect_time,
                "time/train": train_time,
                "time/eval": eval_time,
                "time/total": collect_time + train_time + eval_time,
            }
            self._log_metrics(
                iteration, collection_metrics, training_metrics, eval_metrics,
                timing_metrics
            )

            # 8. Clear all buffers
            for buf in self.experience_buffers:
                buf.clear()

        # Close TensorBoard writer
        self.close()

    def _collect_trajectories(self) -> Dict[str, float]:
        """
        Collect trajectories using current policy with vectorized environments.

        Returns:
            Dict with collection metrics:
                - collect/mean_episode_reward
                - collect/mean_episode_length
                - collect/win_rate (solo wins only, excludes draws)
                - collect/draw_rate (ties where hero shares victory)
                - collect/episodes
        """
        self.network.eval()
        num_envs = self.config.num_envs

        # Reset all envs
        obs, infos = self.vec_env.reset()
        legal_masks = self.vec_env.get_legal_masks()

        # Per-env episode tracking
        episode_rewards = np.zeros(num_envs, dtype=np.float32)
        episode_lengths = np.zeros(num_envs, dtype=np.int32)

        # Completed episode stats
        completed_rewards: list[float] = []
        completed_lengths: list[int] = []
        wins = 0
        draws = 0

        steps_collected = 0
        dones = np.zeros(num_envs, dtype=np.bool_)

        while steps_collected < self.config.steps_per_iteration:
            # Batch observations to tensors
            obs_tensors = self._batch_obs_to_tensors(obs)

            # Pad legal masks to full action space (300)
            legal_masks_padded = self._pad_legal_masks(legal_masks)

            with torch.no_grad():
                # Batched forward pass: (num_envs, 300), (num_envs, 1)
                logits, values = self.network(obs_tensors)

                # Mask illegal actions
                mask_tensor = torch.from_numpy(legal_masks_padded).to(
                    self.config.device
                )
                logits[~mask_tensor] = -float("inf")

                # Sample actions from all envs
                probs = F.softmax(logits, dim=-1)
                dist = torch.distributions.Categorical(probs)
                actions = dist.sample()  # (num_envs,)
                log_probs = dist.log_prob(actions)  # (num_envs,)

            # Step all envs
            next_obs, rewards, terminateds, truncateds, next_infos = self.vec_env.step(
                actions.cpu().numpy()
            )
            dones = terminateds | truncateds
            next_legal_masks = self.vec_env.get_legal_masks()

            # Store experiences in per-env buffers
            for i in range(num_envs):
                exp = Experience(
                    observation={k: v[i].copy() for k, v in obs.items()},
                    action=int(actions[i].item()),
                    log_prob=float(log_probs[i].item()),
                    value=float(values[i].item()),
                    reward=float(rewards[i]),
                    done=bool(dones[i]),
                    legal_mask=legal_masks_padded[i].copy(),
                )
                self.experience_buffers[i].add(exp)

            # Update per-env episode tracking
            episode_rewards += rewards
            episode_lengths += 1

            # Handle completed episodes
            for i in range(num_envs):
                if dones[i]:
                    completed_rewards.append(float(episode_rewards[i]))
                    completed_lengths.append(int(episode_lengths[i]))

                    # Check win/draw from terminal info
                    terminal_info = next_infos[i].get("terminal_info", {})
                    if terminal_info.get("hero_won", False):
                        wins += 1
                    if terminal_info.get("hero_draw", False):
                        draws += 1

                    # Reset tracking for this env
                    episode_rewards[i] = 0.0
                    episode_lengths[i] = 0

            obs = next_obs
            legal_masks = next_legal_masks
            steps_collected += num_envs
            self.total_steps += num_envs

        # Store last obs/dones for advantage computation
        self.last_obs = obs
        self.last_dones = dones

        episodes_completed = len(completed_rewards)
        return {
            "collect/mean_episode_reward": float(
                np.mean(completed_rewards) if completed_rewards else 0.0
            ),
            "collect/mean_episode_length": float(
                np.mean(completed_lengths) if completed_lengths else 0.0
            ),
            "collect/win_rate": float(
                wins / episodes_completed if episodes_completed > 0 else 0.0
            ),
            "collect/draw_rate": float(
                draws / episodes_completed if episodes_completed > 0 else 0.0
            ),
            "collect/episodes": float(episodes_completed),
        }

    def _compute_last_values(self) -> np.ndarray:
        """
        Compute bootstrap values for GAE, one per environment.

        For each env, returns the value estimate if not done, else 0.
        These are used to bootstrap GAE computation in each per-env buffer.

        Returns:
            Array of shape (num_envs,) with bootstrap values
        """
        num_envs = self.config.num_envs

        if self.last_obs is None or self.last_dones is None:
            return np.zeros(num_envs, dtype=np.float32)

        # Compute values for all envs in one batched forward pass
        obs_tensors = self._batch_obs_to_tensors(self.last_obs)
        with torch.no_grad():
            _, values = self.network(obs_tensors)  # (num_envs, 1)
            values = values.squeeze(-1).cpu().numpy()  # (num_envs,)

        # Zero out values for terminated envs
        values = np.where(self.last_dones, 0.0, values)

        return values.astype(np.float32)

    def _train_epochs(self) -> Dict[str, float]:
        """
        Train for K epochs on collected data.

        Returns:
            Dict with training metrics:
                - train/policy_loss
                - train/value_loss
                - train/entropy
                - train/clip_fraction
                - train/learning_rate
                - train/kl_divergence
                - train/grad_norm
                - train/explained_variance
                - train/advantage_mean
                - train/advantage_std
        """
        self.network.train()

        policy_losses = []
        value_losses = []
        entropies = []
        clip_fractions = []
        kl_divergences = []
        grad_norms = []

        # Collect all values and returns for explained variance
        all_values = []
        all_returns = []

        for epoch in range(self.config.num_epochs):
            for batch in self._get_merged_batches(
                self.config.batch_size, self.config.device
            ):
                # Forward pass
                logits, values = self.network(batch["observations"])

                # Mask illegal actions
                logits[~batch["legal_masks"]] = -float("inf")

                # Compute new log probs
                probs = F.softmax(logits, dim=-1)
                action_dist = torch.distributions.Categorical(probs)
                new_log_probs = action_dist.log_prob(batch["actions"])

                # Compute entropy
                entropy = action_dist.entropy().mean()

                # Compute ratio
                ratio = torch.exp(new_log_probs - batch["old_log_probs"])

                # KL divergence (approx): mean(old_log_prob - new_log_prob)
                kl_div = (batch["old_log_probs"] - new_log_probs).mean()
                kl_divergences.append(kl_div.item())

                # PPO policy loss
                advantages = batch["advantages"]
                surr1 = ratio * advantages
                surr2 = (
                    torch.clamp(
                        ratio,
                        1 - self.config.clip_epsilon,
                        1 + self.config.clip_epsilon,
                    )
                    * advantages
                )
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                values = values.squeeze(-1)
                value_loss = F.mse_loss(values, batch["returns"])

                # Collect for explained variance (first epoch only)
                if epoch == 0:
                    all_values.append(values.detach())
                    all_returns.append(batch["returns"])

                # Combined loss
                loss = (
                    policy_loss
                    + self.config.value_loss_coef * value_loss
                    - self.config.entropy_coef * entropy
                )

                # Optimize
                self.optimizer.zero_grad()
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.network.parameters(), self.config.max_grad_norm
                )
                grad_norms.append(grad_norm.item())
                self.optimizer.step()

                # Track metrics
                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropies.append(entropy.item())

                # Clip fraction (diagnostic)
                clip_fraction = (
                    (
                        (ratio < 1 - self.config.clip_epsilon)
                        | (ratio > 1 + self.config.clip_epsilon)
                    )
                    .float()
                    .mean()
                )
                clip_fractions.append(clip_fraction.item())

        # Compute explained variance: 1 - Var(returns - values) / Var(returns)
        all_values_t = torch.cat(all_values)
        all_returns_t = torch.cat(all_returns)
        returns_var = all_returns_t.var()
        if returns_var > 1e-8:
            ev_tensor = 1 - (all_returns_t - all_values_t).var() / returns_var
            explained_var = float(ev_tensor.item())
        else:
            explained_var = 0.0

        # Advantage statistics (from merged buffers, first batch)
        first_batch = next(
            self._get_merged_batches(
                self.config.batch_size, self.config.device, shuffle=False
            )
        )
        adv_mean = float(first_batch["advantages"].mean().item())
        adv_std = float(first_batch["advantages"].std().item())

        return {
            "train/policy_loss": float(np.mean(policy_losses)),
            "train/value_loss": float(np.mean(value_losses)),
            "train/entropy": float(np.mean(entropies)),
            "train/clip_fraction": float(np.mean(clip_fractions)),
            "train/learning_rate": self.config.learning_rate,
            "train/kl_divergence": float(np.mean(kl_divergences)),
            "train/grad_norm": float(np.mean(grad_norms)),
            "train/explained_variance": explained_var,
            "train/advantage_mean": adv_mean,
            "train/advantage_std": adv_std,
            # Hyperparameters
            "config/gamma": self.config.gamma,
            "config/gae_lambda": self.config.gae_lambda,
            "config/clip_epsilon": self.config.clip_epsilon,
            "config/value_loss_coef": self.config.value_loss_coef,
            "config/entropy_coef": self.config.entropy_coef,
            "config/max_grad_norm": self.config.max_grad_norm,
            "config/steps_per_iteration": float(self.config.steps_per_iteration),
            "config/num_epochs": float(self.config.num_epochs),
            "config/batch_size": float(self.config.batch_size),
            "config/opponent_update_freq": float(self.config.opponent_update_freq),
            "config/eval_frequency": float(self.config.eval_frequency),
            "config/eval_episodes": float(self.config.eval_episodes),
            "config/num_players": float(self.config.num_players),
            "config/score_differential_weight": self.config.score_differential_weight,
            "config/terminal_score_diff_weight": self.config.terminal_score_diff_weight,
        }

    def _update_opponent(self) -> None:
        """Update opponent network with current policy."""
        self.opponent_network.load_state_dict(self.network.state_dict())

    def _create_vec_env(self) -> VecAzulEnv:
        """
        Create vectorized environment with self-play opponents.

        Returns:
            VecAzulEnv with SelfPlayOpponent for each env
        """
        num_factories = FACTORIES_BY_PLAYER_COUNT[self.config.num_players]

        def make_opponent_policy():
            """Factory to create independent opponent policy instances."""

            def opponent_policy_fn(state, legal_mask, player_idx):
                obs = self.obs_builder.build(state, hero_player=player_idx)
                # Convert single observation to batched format
                obs_dict = {k: v[np.newaxis, ...] for k, v in obs.to_dict().items()}
                obs_tensors = self._batch_obs_to_tensors(obs_dict)

                # Pad legal mask to full action space
                legal_mask_padded = self._pad_single_mask(legal_mask)

                with torch.no_grad():
                    logits, _ = self.opponent_network(obs_tensors)
                    logits = logits.squeeze(0)

                    # Mask illegal actions
                    legal_mask_tensor = torch.from_numpy(legal_mask_padded).to(
                        self.config.device
                    )
                    logits[~legal_mask_tensor] = -float("inf")

                    # Sample action
                    probs = F.softmax(logits, dim=-1)
                    action_idx = int(torch.multinomial(probs, 1).item())

                return action_idx

            return SelfPlayOpponent(opponent_policy_fn, num_factories)

        reward_config = RewardConfig(
            score_differential_weight=self.config.score_differential_weight,
            terminal_score_diff_weight=self.config.terminal_score_diff_weight,
        )

        return VecAzulEnv(
            num_envs=self.config.num_envs,
            num_players=self.config.num_players,
            make_opponent_policy=make_opponent_policy,
            reward_config=reward_config,
            base_seed=self.config.seed,
        )

    def _batch_obs_to_tensors(
        self, obs: Dict[str, np.ndarray]
    ) -> Dict[str, torch.Tensor]:
        """
        Convert batched observation dict to tensor dict.

        Args:
            obs: Dict of numpy arrays with shape (batch, ...)

        Returns:
            Dict of tensors on configured device
        """
        return {
            k: torch.from_numpy(v).to(self.config.device)
            for k, v in obs.items()
        }

    def _pad_legal_masks(self, legal_masks: np.ndarray) -> np.ndarray:
        """
        Pad legal masks to full action space size (300).

        Args:
            legal_masks: Boolean array of shape (num_envs, action_space_size)

        Returns:
            Padded boolean array of shape (num_envs, 300)
        """
        if legal_masks.shape[1] == 300:
            return legal_masks

        # Pad to 300 with False (illegal actions)
        num_envs = legal_masks.shape[0]
        padded = np.zeros((num_envs, 300), dtype=np.bool_)
        padded[:, : legal_masks.shape[1]] = legal_masks
        return padded

    def _pad_single_mask(self, legal_mask: np.ndarray) -> np.ndarray:
        """
        Pad single legal mask to full action space size (300).

        Args:
            legal_mask: Boolean mask from environment (action_space_size,)

        Returns:
            Padded boolean mask (300,)
        """
        if len(legal_mask) == 300:
            return legal_mask

        padded = np.zeros(300, dtype=np.bool_)
        padded[: len(legal_mask)] = legal_mask
        return padded

    def _get_merged_batches(
        self, batch_size: int, device: str, shuffle: bool = True
    ) -> Iterator[Dict[str, torch.Tensor]]:
        """
        Yield minibatches from all experience buffers combined.

        Merges experiences from all per-env buffers and yields shuffled batches.
        Each buffer must have had compute_returns_and_advantages() called.

        Args:
            batch_size: Size of minibatches
            device: Device to place tensors on
            shuffle: Whether to shuffle experiences before batching

        Yields:
            Dict with keys matching ExperienceBuffer.get_batches() output
        """
        # Collect all experiences with their computed advantages/returns
        all_experiences = []
        all_advantages = []
        all_returns = []

        for buf in self.experience_buffers:
            if buf.advantages is None or buf.returns is None:
                raise ValueError(
                    "Must call compute_returns_and_advantages() on all buffers"
                )
            all_experiences.extend(buf.experiences)
            all_advantages.append(buf.advantages)
            all_returns.append(buf.returns)

        # Concatenate advantages and returns
        merged_advantages = np.concatenate(all_advantages)
        merged_returns = np.concatenate(all_returns)

        num_experiences = len(all_experiences)
        indices = np.arange(num_experiences)

        if shuffle:
            np.random.shuffle(indices)

        # Yield batches
        for start_idx in range(0, num_experiences, batch_size):
            end_idx = min(start_idx + batch_size, num_experiences)
            batch_indices = indices[start_idx:end_idx]

            batch_exps = [all_experiences[i] for i in batch_indices]

            # Convert observations to batched tensors
            obs_keys = batch_exps[0].observation.keys()
            obs_batch = {}
            for key in obs_keys:
                arrays = [exp.observation[key] for exp in batch_exps]
                stacked = np.stack(arrays, axis=0)
                obs_batch[key] = torch.from_numpy(stacked).to(device)

            # Convert other fields to tensors
            actions = torch.tensor(
                [exp.action for exp in batch_exps], dtype=torch.long, device=device
            )
            old_log_probs = torch.tensor(
                [exp.log_prob for exp in batch_exps], dtype=torch.float32, device=device
            )
            advantages_batch = torch.tensor(
                merged_advantages[batch_indices], dtype=torch.float32, device=device
            )
            returns_batch = torch.tensor(
                merged_returns[batch_indices], dtype=torch.float32, device=device
            )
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

    def _log_metrics(
        self,
        iteration: int,
        collection_metrics: Dict[str, float],
        training_metrics: Dict[str, float],
        eval_metrics: Dict[str, float],
        timing_metrics: Dict[str, float],
    ) -> None:
        """
        Log metrics to console and TensorBoard.

        Args:
            iteration: Current iteration number
            collection_metrics: Metrics from trajectory collection
            training_metrics: Metrics from training
            eval_metrics: Metrics from evaluation
            timing_metrics: Timing metrics for each phase
        """
        print(f"\n=== Iteration {iteration + 1} ===")
        print(f"Total steps: {self.total_steps}")

        for key, value in collection_metrics.items():
            print(f"{key}: {value:.4g}")

        for key, value in training_metrics.items():
            print(f"{key}: {value:.4g}")

        if eval_metrics:
            print("\n--- Evaluation ---")
            for key, value in eval_metrics.items():
                print(f"{key}: {value:.4g}")

        for key, value in timing_metrics.items():
            print(f"{key}: {value:.2g}s")

        # TensorBoard logging
        if self.writer is not None:
            step = iteration + 1
            self.writer.add_scalar("steps/total", self.total_steps, step)

            for key, value in collection_metrics.items():
                self.writer.add_scalar(key, value, step)

            for key, value in training_metrics.items():
                self.writer.add_scalar(key, value, step)

            for key, value in eval_metrics.items():
                self.writer.add_scalar(key, value, step)

            for key, value in timing_metrics.items():
                self.writer.add_scalar(key, value, step)

    def load_checkpoint(self, checkpoint_path: Path) -> None:
        """
        Load checkpoint and resume training.

        Args:
            checkpoint_path: Path to checkpoint file
        """
        iteration, config, metrics, total_steps = (
            self.checkpoint_manager.load_checkpoint(
                checkpoint_path, self.network, self.optimizer, self.opponent_network
            )
        )
        self.current_iteration = iteration
        self.total_steps = total_steps

        # Recreate vectorized environment (opponent network was updated)
        self.vec_env = self._create_vec_env()

    def close(self) -> None:
        """Close resources (TensorBoard writer)."""
        if self.writer is not None:
            self.writer.close()
