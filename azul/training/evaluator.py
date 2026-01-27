"""Agent evaluator for PPO training."""

from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

from azul.env.azul_env import AzulEnv
from azul.env.observation import ObservationBuilder, observation_to_tensors
from azul.env.opponents import RandomOpponent, SelfPlayOpponent
from azul.game.constants import FACTORIES_BY_PLAYER_COUNT
from azul.models.shared_network import AzulNetwork


class Evaluator:
    """
    Evaluate agent performance against baselines.

    Supports both deterministic (argmax) and stochastic (sampling) action
    selection controlled by a temperature parameter.
    """

    def __init__(
        self,
        num_players: int = 2,
        device: str = "cpu",
        seed: int = 42,
        temperature: float = 0.0,
    ):
        """
        Initialize evaluator.

        Args:
            num_players: Number of players in game
            device: Device for tensor operations
            seed: Random seed for reproducibility
            temperature: Temperature for action selection. 0 = deterministic (argmax),
                        >0 = stochastic sampling with softmax(logits/temperature).
        """
        self.num_players = num_players
        self.device = device
        self.seed = seed
        self.temperature = temperature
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
        Evaluate vs specific opponent from all player positions.

        Args:
            network: Network to evaluate
            opponent: Opponent policy
            num_episodes: Number of episodes (split across positions)
            opponent_name: Name for metrics

        Returns:
            Dict with aggregate and per-position metrics
        """
        # Per-position accumulators
        position_wins = [0] * self.num_players
        position_draws = [0] * self.num_players
        position_rewards = [0.0] * self.num_players
        position_scores = [0.0] * self.num_players
        total_episode_length = 0

        episodes_per_position = num_episodes // self.num_players

        for hero_player in range(self.num_players):
            env = AzulEnv(
                num_players=self.num_players,
                hero_player=hero_player,
                opponent_policy=opponent,
                seed=self.seed,
            )

            for ep in range(episodes_per_position):
                # Unique seed per (position, episode)
                ep_seed = self.seed + hero_player * 1000 + ep
                obs, info = env.reset(seed=ep_seed)
                episode_reward = 0.0
                episode_length = 0
                done = False

                while not done:
                    # Get action based on temperature
                    legal_mask = info["legal_actions"]
                    legal_mask_padded = self._pad_legal_mask(legal_mask)
                    obs_tensors = observation_to_tensors(obs, self.device)

                    with torch.no_grad():
                        logits, _ = network(obs_tensors)
                        logits = logits.squeeze(0)

                        # Mask illegal actions
                        legal_mask_tensor = torch.from_numpy(legal_mask_padded).to(
                            self.device
                        )
                        logits[~legal_mask_tensor] = -float("inf")

                        # Select action based on temperature
                        if self.temperature == 0:
                            action = int(logits.argmax().item())
                        else:
                            probs = F.softmax(logits / self.temperature, dim=-1)
                            action = int(torch.multinomial(probs, 1).item())

                    obs, reward, terminated, truncated, info = env.step(action)
                    episode_reward += reward
                    episode_length += 1
                    done = terminated or truncated

                if info.get("hero_won", False):
                    position_wins[hero_player] += 1
                if info.get("hero_draw", False):
                    position_draws[hero_player] += 1
                position_rewards[hero_player] += episode_reward
                position_scores[hero_player] += info["hero_score"]
                total_episode_length += episode_length

        total_episodes = episodes_per_position * self.num_players

        # Aggregate metrics (averaged across positions)
        metrics = {
            f"eval/win_rate_vs_{opponent_name}": sum(position_wins) / total_episodes,
            f"eval/draw_rate_vs_{opponent_name}": sum(position_draws) / total_episodes,
            f"eval/mean_reward_vs_{opponent_name}": sum(position_rewards) / total_episodes,
            f"eval/mean_score_vs_{opponent_name}": sum(position_scores) / total_episodes,
            "eval/mean_episode_length": total_episode_length / total_episodes,
        }

        # Per-position metrics (for debugging asymmetry)
        for p in range(self.num_players):
            metrics[f"eval/win_rate_vs_{opponent_name}_p{p}"] = (
                position_wins[p] / episodes_per_position
            )
            metrics[f"eval/score_vs_{opponent_name}_p{p}"] = (
                position_scores[p] / episodes_per_position
            )

        return metrics

    def _evaluate_vs_self(
        self, network: AzulNetwork, num_episodes: int
    ) -> Dict[str, float]:
        """
        Evaluate self-play from all player positions.

        Args:
            network: Network to evaluate
            num_episodes: Number of episodes (split across positions)

        Returns:
            Dict with aggregate and per-position metrics for self-play
        """
        # Create policy function for self-play opponent
        def self_play_policy_fn(state, legal_mask, player_idx):
            obs = self.obs_builder.build(state, hero_player=player_idx)
            obs_tensors = observation_to_tensors(obs, self.device)

            # Pad legal mask to full action space
            legal_mask_padded = self._pad_legal_mask(legal_mask)

            with torch.no_grad():
                logits, _ = network(obs_tensors)
                logits = logits.squeeze(0)

                # Mask illegal actions
                legal_mask_tensor = torch.from_numpy(legal_mask_padded).to(self.device)
                logits[~legal_mask_tensor] = -float("inf")

                # Select action based on temperature
                if self.temperature == 0:
                    action_idx = int(logits.argmax().item())
                else:
                    probs = F.softmax(logits / self.temperature, dim=-1)
                    action_idx = int(torch.multinomial(probs, 1).item())

            return action_idx

        opponent = SelfPlayOpponent(self_play_policy_fn, self.num_factories)

        # Per-position accumulators
        position_wins = [0] * self.num_players
        position_draws = [0] * self.num_players
        position_rewards = [0.0] * self.num_players
        position_scores = [0.0] * self.num_players

        episodes_per_position = num_episodes // self.num_players

        for hero_player in range(self.num_players):
            env = AzulEnv(
                num_players=self.num_players,
                hero_player=hero_player,
                opponent_policy=opponent,
                seed=self.seed,
            )

            for ep in range(episodes_per_position):
                # Unique seed per (position, episode)
                ep_seed = self.seed + 100 + hero_player * 1000 + ep
                obs, info = env.reset(seed=ep_seed)
                episode_reward = 0.0
                done = False

                while not done:
                    # Get action based on temperature
                    legal_mask = info["legal_actions"]
                    legal_mask_padded = self._pad_legal_mask(legal_mask)
                    obs_tensors = observation_to_tensors(obs, self.device)

                    with torch.no_grad():
                        logits, _ = network(obs_tensors)
                        logits = logits.squeeze(0)

                        # Mask illegal actions
                        legal_mask_tensor = torch.from_numpy(legal_mask_padded).to(
                            self.device
                        )
                        logits[~legal_mask_tensor] = -float("inf")

                        # Select action based on temperature
                        if self.temperature == 0:
                            action = int(logits.argmax().item())
                        else:
                            probs = F.softmax(logits / self.temperature, dim=-1)
                            action = int(torch.multinomial(probs, 1).item())

                    obs, reward, terminated, truncated, info = env.step(action)
                    episode_reward += reward
                    done = terminated or truncated

                if info.get("hero_won", False):
                    position_wins[hero_player] += 1
                if info.get("hero_draw", False):
                    position_draws[hero_player] += 1
                position_rewards[hero_player] += episode_reward
                position_scores[hero_player] += info["hero_score"]

        total_episodes = episodes_per_position * self.num_players

        # Aggregate metrics (averaged across positions)
        metrics = {
            "eval/win_rate_vs_self": sum(position_wins) / total_episodes,
            "eval/draw_rate_vs_self": sum(position_draws) / total_episodes,
            "eval/mean_reward_vs_self": sum(position_rewards) / total_episodes,
            "eval/mean_score_vs_self": sum(position_scores) / total_episodes,
        }

        # Per-position metrics (for debugging asymmetry)
        for p in range(self.num_players):
            metrics[f"eval/win_rate_vs_self_p{p}"] = (
                position_wins[p] / episodes_per_position
            )
            metrics[f"eval/score_vs_self_p{p}"] = (
                position_scores[p] / episodes_per_position
            )

        return metrics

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
