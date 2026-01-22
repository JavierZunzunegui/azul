"""Vectorized Azul environment for parallel rollout collection."""

import random
from typing import Any, Callable

import numpy as np
import numpy.typing as npt

from azul.env.azul_env import AzulEnv
from azul.env.opponents import OpponentPolicy
from azul.env.reward import RewardConfig


class VecAzulEnv:
    """
    Vectorized Azul environment for parallel rollout collection.

    Manages N parallel AzulEnv instances and provides batched interfaces
    for observations, actions, and rewards. This enables efficient GPU
    utilization by batching network forward passes.
    """

    def __init__(
        self,
        num_envs: int,
        num_players: int,
        make_opponent_policy: Callable[[], OpponentPolicy],
        reward_config: RewardConfig | None = None,
        base_seed: int | None = None,
    ):
        """
        Initialize vectorized environment.

        Args:
            num_envs: Number of parallel environments
            num_players: Number of players per game (2, 3, or 4)
            make_opponent_policy: Factory function that creates opponent policies
                                  (called once per env for independent instances)
            reward_config: Reward configuration (shared across envs)
            base_seed: Base random seed (each env gets base_seed + i).
                       None means generate a random base seed.
        """
        self.num_envs = num_envs
        self.num_players = num_players

        # Generate random base seed if not provided
        if base_seed is None:
            base_seed = random.randint(0, 2**31 - 1)

        # Track hero player per env for symmetric self-play
        self._hero_players = [i % num_players for i in range(num_envs)]

        # Create N independent environments
        self.envs = [
            AzulEnv(
                num_players=num_players,
                hero_player=self._hero_players[i],
                opponent_policy=make_opponent_policy(),
                reward_config=reward_config,
                seed=base_seed + i,
            )
            for i in range(num_envs)
        ]

        # Cache action space size from first env
        self.action_space_size = self.envs[0]._action_space_size

    def reset(
        self,
    ) -> tuple[dict[str, npt.NDArray[np.float32]], list[dict[str, Any]]]:
        """
        Reset all environments.

        Returns:
            Tuple of:
                - Stacked observations: dict of arrays with shape (num_envs, ...)
                - List of info dicts (one per env)
        """
        obs_list: list[dict[str, npt.NDArray[np.float32]]] = []
        info_list: list[dict[str, Any]] = []

        for i, env in enumerate(self.envs):
            obs, info = env.reset(options={"hero_player": self._hero_players[i]})
            obs_list.append(obs)
            info_list.append(info)

        return self._stack_obs(obs_list), info_list

    def step(
        self, actions: npt.NDArray[np.int64]
    ) -> tuple[
        dict[str, npt.NDArray[np.float32]],
        npt.NDArray[np.float32],
        npt.NDArray[np.bool_],
        npt.NDArray[np.bool_],
        list[dict[str, Any]],
    ]:
        """
        Step all environments with given actions.

        Terminated environments are automatically reset. The returned observation
        is the reset observation for terminated envs.

        Args:
            actions: Array of action indices, shape (num_envs,)

        Returns:
            Tuple of:
                - observations: dict of arrays with shape (num_envs, ...)
                - rewards: array of shape (num_envs,)
                - terminateds: boolean array of shape (num_envs,)
                - truncateds: boolean array of shape (num_envs,)
                - infos: list of info dicts (one per env)
                        For terminated envs, info contains 'terminal_info' with
                        the info from the terminal state (including hero_won, etc.)
        """
        obs_list: list[dict[str, npt.NDArray[np.float32]]] = []
        rewards: list[float] = []
        terminateds: list[bool] = []
        truncateds: list[bool] = []
        infos: list[dict[str, Any]] = []

        for i, (env, action) in enumerate(zip(self.envs, actions)):
            obs, reward, terminated, truncated, info = env.step(int(action))

            if terminated or truncated:
                # Store terminal info before reset
                terminal_info = info.copy()

                # Rotate hero player for symmetric self-play
                self._hero_players[i] = (self._hero_players[i] + 1) % self.num_players

                # Auto-reset
                obs, reset_info = env.reset(
                    options={"hero_player": self._hero_players[i]}
                )

                # Merge reset info and mark terminal
                info = reset_info.copy()
                info["terminal_info"] = terminal_info

            obs_list.append(obs)
            rewards.append(reward)
            terminateds.append(terminated)
            truncateds.append(truncated)
            infos.append(info)

        return (
            self._stack_obs(obs_list),
            np.array(rewards, dtype=np.float32),
            np.array(terminateds, dtype=np.bool_),
            np.array(truncateds, dtype=np.bool_),
            infos,
        )

    def get_legal_masks(self) -> npt.NDArray[np.bool_]:
        """
        Get legal action masks for all environments.

        Returns:
            Boolean array of shape (num_envs, action_space_size)
        """
        masks = [env.get_legal_action_mask() for env in self.envs]
        return np.stack(masks, axis=0)

    def _stack_obs(
        self, obs_list: list[dict[str, npt.NDArray[np.float32]]]
    ) -> dict[str, npt.NDArray[np.float32]]:
        """
        Stack list of observation dicts into dict of stacked arrays.

        Args:
            obs_list: List of observation dicts (one per env)

        Returns:
            Dict with same keys, arrays have shape (num_envs, ...)
        """
        keys = obs_list[0].keys()
        return {k: np.stack([o[k] for o in obs_list], axis=0) for k in keys}

    @property
    def hero_players(self) -> list[int]:
        """Current hero player index for each environment."""
        return self._hero_players.copy()
