"""Agent evaluator for PPO training."""

from typing import Dict

import numpy as np
import torch

from azul.env.azul_env import AzulEnv
from azul.env.observation import ObservationBuilder
from azul.env.opponents import RandomOpponent, SelfPlayOpponent
from azul.game.constants import FACTORIES_BY_PLAYER_COUNT
from azul.models.shared_network import AzulNetwork


class Evaluator:
    """
    Evaluate agent performance against baselines.

    Uses deterministic action selection (argmax) for reproducible evaluation.
    """

    def __init__(self, num_players: int = 2, device: str = "cpu", seed: int = 42):
        """
        Initialize evaluator.

        Args:
            num_players: Number of players in game
            device: Device for tensor operations
            seed: Random seed for reproducibility
        """
        self.num_players = num_players
        self.device = device
        self.seed = seed
        self.num_factories = FACTORIES_BY_PLAYER_COUNT[num_players]
        self.obs_builder = ObservationBuilder()

    def evaluate(
        self, network: AzulNetwork, num_episodes: int = 20
    ) -> Dict[str, float]:
        """
        Run full evaluation suite.

        Evaluates network against:
        - RandomOpponent (baseline competence test)
        - Self-play (all players use same network)

        Args:
            network: Network to evaluate
            num_episodes: Number of episodes per opponent

        Returns:
            Dict with metrics:
                - eval/win_rate_vs_random
                - eval/draw_rate_vs_random
                - eval/mean_reward_vs_random
                - eval/mean_score_vs_random
                - eval/win_rate_vs_self
                - eval/draw_rate_vs_self
                - eval/mean_reward_vs_self
                - eval/mean_score_vs_self
                - eval/mean_episode_length
        """
        network.eval()  # Set to eval mode

        metrics = {}

        # Evaluate vs random
        random_metrics = self._evaluate_vs_opponent(
            network, RandomOpponent(seed=self.seed), num_episodes, "random"
        )
        metrics.update(random_metrics)

        # Evaluate vs self (all players use same network)
        self_metrics = self._evaluate_vs_self(network, num_episodes)
        metrics.update(self_metrics)

        return metrics

    def _evaluate_vs_opponent(
        self,
        network: AzulNetwork,
        opponent: RandomOpponent,
        num_episodes: int,
        opponent_name: str,
    ) -> Dict[str, float]:
        """
        Evaluate vs specific opponent.

        Args:
            network: Network to evaluate
            opponent: Opponent policy
            num_episodes: Number of episodes
            opponent_name: Name for metrics

        Returns:
            Dict with win_rate, mean_reward, mean_score metrics
        """
        # Create env with opponent
        env = AzulEnv(
            num_players=self.num_players,
            hero_player=0,
            opponent_policy=opponent,
            seed=self.seed,
        )

        wins = 0
        draws = 0
        total_reward = 0.0
        total_score = 0.0
        total_episode_length = 0

        for ep in range(num_episodes):
            obs, info = env.reset(seed=self.seed + ep)
            episode_reward = 0.0
            episode_length = 0
            done = False

            while not done:
                # Get action deterministically (argmax)
                legal_mask = info["legal_actions"]
                legal_mask_padded = self._pad_legal_mask(legal_mask)
                obs_tensors = self._dict_to_tensors(obs)

                with torch.no_grad():
                    logits, _ = network(obs_tensors)
                    logits = logits.squeeze(0)

                    # Mask illegal actions
                    legal_mask_tensor = torch.from_numpy(legal_mask_padded).to(
                        self.device
                    )
                    logits[~legal_mask_tensor] = -float("inf")

                    # Select best action (deterministic)
                    action = int(logits.argmax().item())

                obs, reward, terminated, truncated, info = env.step(action)
                episode_reward += reward
                episode_length += 1
                done = terminated or truncated

            if info.get("hero_won", False):
                wins += 1
            if info.get("hero_draw", False):
                draws += 1
            total_reward += episode_reward
            total_score += info["hero_score"]
            total_episode_length += episode_length

        return {
            f"eval/win_rate_vs_{opponent_name}": wins / num_episodes,
            f"eval/draw_rate_vs_{opponent_name}": draws / num_episodes,
            f"eval/mean_reward_vs_{opponent_name}": total_reward / num_episodes,
            f"eval/mean_score_vs_{opponent_name}": total_score / num_episodes,
            "eval/mean_episode_length": total_episode_length / num_episodes,
        }

    def _evaluate_vs_self(
        self, network: AzulNetwork, num_episodes: int
    ) -> Dict[str, float]:
        """
        Evaluate with all players using same network (self-play).

        Args:
            network: Network to evaluate
            num_episodes: Number of episodes

        Returns:
            Dict with win_rate, mean_reward, mean_score for self-play
        """
        # Create deterministic policy for self-play opponent
        def self_play_policy_fn(state, legal_mask, player_idx):
            obs = self.obs_builder.build(state, hero_player=player_idx)
            obs_tensors = self._dict_to_tensors(obs)

            # Pad legal mask to full action space
            legal_mask_padded = self._pad_legal_mask(legal_mask)

            with torch.no_grad():
                logits, _ = network(obs_tensors)
                logits = logits.squeeze(0)

                # Mask illegal actions
                legal_mask_tensor = torch.from_numpy(legal_mask_padded).to(self.device)
                logits[~legal_mask_tensor] = -float("inf")

                # Deterministic selection
                action_idx = int(logits.argmax().item())

            return action_idx

        opponent = SelfPlayOpponent(self_play_policy_fn, self.num_factories)

        # Create env with self-play opponent
        env = AzulEnv(
            num_players=self.num_players,
            hero_player=0,
            opponent_policy=opponent,
            seed=self.seed,
        )

        wins = 0
        draws = 0
        total_reward = 0.0
        total_score = 0.0

        for ep in range(num_episodes):
            obs, info = env.reset(seed=self.seed + 100 + ep)  # Different seed range
            episode_reward = 0.0
            done = False

            while not done:
                # Get action deterministically
                legal_mask = info["legal_actions"]
                legal_mask_padded = self._pad_legal_mask(legal_mask)
                obs_tensors = self._dict_to_tensors(obs)

                with torch.no_grad():
                    logits, _ = network(obs_tensors)
                    logits = logits.squeeze(0)

                    # Mask illegal actions
                    legal_mask_tensor = torch.from_numpy(legal_mask_padded).to(
                        self.device
                    )
                    logits[~legal_mask_tensor] = -float("inf")

                    # Select best action
                    action = int(logits.argmax().item())

                obs, reward, terminated, truncated, info = env.step(action)
                episode_reward += reward
                done = terminated or truncated

            if info.get("hero_won", False):
                wins += 1
            if info.get("hero_draw", False):
                draws += 1
            total_reward += episode_reward
            total_score += info["hero_score"]

        return {
            "eval/win_rate_vs_self": wins / num_episodes,
            "eval/draw_rate_vs_self": draws / num_episodes,
            "eval/mean_reward_vs_self": total_reward / num_episodes,
            "eval/mean_score_vs_self": total_score / num_episodes,
        }

    def _dict_to_tensors(
        self, obs_dict: Dict[str, np.ndarray]
    ) -> Dict[str, torch.Tensor]:
        """
        Convert numpy observation dict to torch tensors with batch dimension.

        Args:
            obs_dict: Observation dictionary from ObservationBuilder

        Returns:
            Dict of tensors with batch dimension
        """
        tensor_dict = {}
        for key, value in obs_dict.items():
            # Ensure value is at least 1D
            if value.ndim == 0:
                value = value.reshape(1)

            # Convert to tensor and add batch dimension
            tensor = torch.from_numpy(value).unsqueeze(0).to(self.device)
            tensor_dict[key] = tensor

        return tensor_dict

    def _pad_legal_mask(self, legal_mask: np.ndarray) -> np.ndarray:
        """
        Pad legal mask to full action space size (300).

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
