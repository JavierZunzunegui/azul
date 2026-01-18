"""RL environment for Azul board game."""

from azul.env.azul_env import AzulEnv
from azul.env.observation import (
    Observation,
    ObservationBuilder,
    ObservationConfig,
    observation_to_tensors,
)
from azul.env.reward import RewardCalculator, RewardConfig
from azul.env.opponents import (
    OpponentPolicy,
    RandomOpponent,
    AgentOpponent,
    SelfPlayOpponent,
)

__all__ = [
    "AzulEnv",
    "Observation",
    "ObservationBuilder",
    "ObservationConfig",
    "observation_to_tensors",
    "RewardCalculator",
    "RewardConfig",
    "OpponentPolicy",
    "RandomOpponent",
    "AgentOpponent",
    "SelfPlayOpponent",
]
