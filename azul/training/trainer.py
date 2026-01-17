"""PPO trainer for Azul RL agent."""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from azul.env.azul_env import AzulEnv
from azul.env.observation import ObservationBuilder
from azul.env.opponents import SelfPlayOpponent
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

    # Training
    steps_per_iteration: int = 2048  # ~1-2 games @ 2 players
    num_epochs: int = 4  # Train epochs per iteration
    batch_size: int = 256  # Minibatch size

    # Self-play
    opponent_update_freq: int = 100  # Update opponent every N iters

    # Evaluation
    eval_frequency: int = 50  # Evaluate every N iters
    eval_episodes: int = 20  # Episodes per evaluation

    # Environment
    num_players: int = 2
    device: str = "cpu"
    seed: int = 42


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
        self.experience_buffer = ExperienceBuffer()

        # Tracking
        self.current_iteration = 0
        self.total_steps = 0

        # For GAE bootstrap value computation
        self.last_obs: Optional[Dict[str, np.ndarray]] = None
        self.last_done = True

        # Alternate hero_player for symmetric self-play
        self._current_hero_player = 0

        # Create environment
        self.env = self._create_env()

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

            # 2. Compute advantages + 3. Train for K epochs
            t0 = time.time()
            last_value = self._compute_last_value()
            self.experience_buffer.compute_returns_and_advantages(
                last_value, self.config.gamma, self.config.gae_lambda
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

            # 8. Clear buffer
            self.experience_buffer.clear()

        # Close TensorBoard writer
        self.close()

    def _collect_trajectories(self) -> Dict[str, float]:
        """
        Collect trajectories using current policy.

        Returns:
            Dict with collection metrics:
                - collect/mean_episode_reward
                - collect/mean_episode_length
                - collect/win_rate (solo wins only, excludes draws)
                - collect/draw_rate (ties where hero shares victory)
                - collect/episodes
        """
        self.network.eval()

        steps_collected = 0
        episodes_completed = 0
        episode_rewards = []
        episode_lengths = []
        wins = 0
        draws = 0

        # Start with current hero_player (alternating for symmetric self-play)
        obs, info = self.env.reset(
            seed=None, options={"hero_player": self._current_hero_player}
        )
        episode_reward = 0.0
        episode_length = 0

        while steps_collected < self.config.steps_per_iteration:
            # Get action from network
            legal_mask = info["legal_actions"]
            legal_mask_padded = self._pad_legal_mask(legal_mask)
            obs_tensors = self._dict_to_tensors(obs)

            with torch.no_grad():
                logits, value = self.network(obs_tensors)
                logits = logits.squeeze(0)

                # Mask illegal actions (use padded mask)
                legal_mask_tensor = torch.from_numpy(legal_mask_padded).to(
                    self.config.device
                )
                logits[~legal_mask_tensor] = -float("inf")

                # Sample action
                probs = F.softmax(logits, dim=-1)
                action_dist = torch.distributions.Categorical(probs)
                action = action_dist.sample()
                log_prob = action_dist.log_prob(action)

            # Store experience (store padded mask for consistency)
            exp = Experience(
                observation=obs.copy(),  # Numpy dict
                action=int(action.item()),
                log_prob=float(log_prob.item()),
                value=float(value.item()),
                reward=0.0,  # Will be filled in next step
                done=False,
                legal_mask=legal_mask_padded.copy(),
            )

            # Take step
            next_obs, reward, terminated, truncated, next_info = self.env.step(
                int(action.item())
            )
            done = terminated or truncated

            # Update experience with reward and done
            exp.reward = reward
            exp.done = done
            self.experience_buffer.add(exp)

            episode_reward += reward
            episode_length += 1
            steps_collected += 1
            self.total_steps += 1

            if done:
                episodes_completed += 1
                episode_rewards.append(episode_reward)
                episode_lengths.append(episode_length)
                if next_info.get("hero_won", False):
                    wins += 1
                if next_info.get("hero_draw", False):
                    draws += 1

                # Alternate hero_player for symmetric self-play
                self._current_hero_player = (
                    self._current_hero_player + 1
                ) % self.config.num_players
                obs, info = self.env.reset(
                    seed=None, options={"hero_player": self._current_hero_player}
                )
                episode_reward = 0.0
                episode_length = 0
            else:
                obs = next_obs
                info = next_info

        # Store last obs/done for advantage computation
        self.last_obs = obs
        self.last_done = done

        return {
            "collect/mean_episode_reward": float(
                np.mean(episode_rewards) if episode_rewards else 0.0
            ),
            "collect/mean_episode_length": float(
                np.mean(episode_lengths) if episode_lengths else 0.0
            ),
            "collect/win_rate": float(
                wins / episodes_completed if episodes_completed > 0 else 0.0
            ),
            "collect/draw_rate": float(
                draws / episodes_completed if episodes_completed > 0 else 0.0
            ),
            "collect/episodes": float(episodes_completed),
        }

    def _compute_last_value(self) -> float:
        """
        Compute bootstrap value for GAE.

        Returns:
            Value estimate for last state (0 if terminal)
        """
        if self.last_done or self.last_obs is None:
            return 0.0
        else:
            obs_tensors = self._dict_to_tensors(self.last_obs)
            with torch.no_grad():
                _, value = self.network(obs_tensors)
            return float(value.item())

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
            for batch in self.experience_buffer.get_batches(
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

        # Advantage statistics (from buffer, first batch)
        first_batch = next(
            self.experience_buffer.get_batches(
                self.config.batch_size, self.config.device
            )
        )
        adv_mean = float(first_batch["advantages"].mean().item())
        adv_std = float(first_batch["advantages"].std().item())

        return {
            "train/policy_loss": np.mean(policy_losses),
            "train/value_loss": np.mean(value_losses),
            "train/entropy": np.mean(entropies),
            "train/clip_fraction": np.mean(clip_fractions),
            "train/learning_rate": self.config.learning_rate,
            "train/kl_divergence": np.mean(kl_divergences),
            "train/grad_norm": np.mean(grad_norms),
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
        }

    def _update_opponent(self) -> None:
        """Update opponent network with current policy."""
        self.opponent_network.load_state_dict(self.network.state_dict())

    def _create_env(self) -> AzulEnv:
        """
        Create environment with self-play opponent.

        Returns:
            AzulEnv with SelfPlayOpponent
        """

        # Create policy function for opponent
        def opponent_policy_fn(state, legal_mask, player_idx):
            obs = self.obs_builder.build(state, hero_player=player_idx)
            obs_tensors = self._dict_to_tensors(obs)

            # Pad legal mask to full action space
            legal_mask_padded = self._pad_legal_mask(legal_mask)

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

        # Get num_factories for SelfPlayOpponent
        num_factories = FACTORIES_BY_PLAYER_COUNT[self.config.num_players]

        opponent = SelfPlayOpponent(opponent_policy_fn, num_factories)

        return AzulEnv(
            num_players=self.config.num_players,
            hero_player=0,
            opponent_policy=opponent,
            seed=self.config.seed,
        )

    def _dict_to_tensors(
        self, obs_dict: Dict[str, np.ndarray]
    ) -> Dict[str, torch.Tensor]:
        """
        Convert numpy obs dict to tensor dict with batch dim.

        Args:
            obs_dict: Observation dictionary from ObservationBuilder

        Returns:
            Dict of tensors with batch dimension
        """
        tensor_dict = {}
        for key, value in obs_dict.items():
            if value.ndim == 0:
                value = value.reshape(1)

            tensor = torch.from_numpy(value).unsqueeze(0).to(self.config.device)
            tensor_dict[key] = tensor

        return tensor_dict

    def _pad_legal_mask(self, legal_mask: np.ndarray) -> np.ndarray:
        """
        Pad legal mask to full action space size (300).

        The network always outputs 300 logits (max action space for 4 players),
        but actual action space varies by player count:
        - 2 players: 180 actions
        - 3 players: 240 actions
        - 4 players: 300 actions

        Args:
            legal_mask: Boolean mask from environment (action_space_size,)

        Returns:
            Padded boolean mask (300,)
        """
        if len(legal_mask) == 300:
            return legal_mask

        # Pad to 300 with False (illegal actions)
        padded = np.zeros(300, dtype=np.bool_)
        padded[: len(legal_mask)] = legal_mask
        return padded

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
            print(f"{key}: {value:.4f}")

        for key, value in training_metrics.items():
            print(f"{key}: {value:.4f}")

        if eval_metrics:
            print("\n--- Evaluation ---")
            for key, value in eval_metrics.items():
                print(f"{key}: {value:.4f}")

        print("\n--- Timing ---")
        for key, value in timing_metrics.items():
            print(f"{key}: {value:.2f}s")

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

        # Recreate environment (opponent network was updated)
        self.env = self._create_env()

    def close(self) -> None:
        """Close resources (TensorBoard writer)."""
        if self.writer is not None:
            self.writer.close()
