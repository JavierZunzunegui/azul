"""Neural network-based agent for Azul."""

from typing import List

import torch
import torch.nn.functional as F
import numpy as np
import numpy.typing as npt

from azul.game.state import GameState
from azul.game.action import Action
from azul.agents.base_agent import BaseAgent
from azul.env.observation import ObservationBuilder
from azul.models.shared_network import AzulNetwork


class NeuralAgent(BaseAgent):
    """
    Agent that uses a neural network for action selection.

    Uses an actor-critic network (AzulNetwork) to select actions based on
    learned policy. Supports both stochastic (sampling) and deterministic
    (argmax) action selection.
    """

    def __init__(
        self,
        player_id: int,
        network: AzulNetwork,
        device: str = "cpu",
        deterministic: bool = False,
    ):
        """
        Initialize NeuralAgent.

        Args:
            player_id: Player ID this agent is playing as
            network: AzulNetwork instance for action selection
            device: Device to run network on ("cpu" or "cuda")
            deterministic: If True, always select highest probability action.
                          If False, sample from action distribution.
        """
        super().__init__(player_id)
        self.network = network.to(device)
        self.device = device
        self.deterministic = deterministic
        self.obs_builder = ObservationBuilder()

    def select_action(self, state: GameState, legal_actions: List[Action]) -> Action:
        """
        Select an action using the neural network policy.

        Args:
            state: Current game state
            legal_actions: List of legal actions

        Returns:
            Selected action from legal_actions
        """
        if not legal_actions:
            raise ValueError("No legal actions available")

        # Build observation from state
        obs_dict = self.obs_builder.build(state, self.player_id)

        # Convert to tensors
        obs_tensors = self._dict_to_tensors(obs_dict)

        # Forward pass through network
        with torch.no_grad():
            action_logits, _ = self.network(obs_tensors)

        # Build legal action mask
        legal_mask = self._build_legal_mask(state, legal_actions)

        # Mask illegal actions
        masked_logits = action_logits.squeeze(0)  # Remove batch dimension
        masked_logits[~legal_mask] = -float("inf")

        # Select action (deterministic or stochastic)
        if self.deterministic:
            action_idx = int(masked_logits.argmax().item())
        else:
            # Sample from distribution
            probs = F.softmax(masked_logits, dim=-1)
            action_idx = int(torch.multinomial(probs, 1).item())

        # Convert action index to Action object
        action = Action.from_index(action_idx, state.num_factories)

        return action

    def select_action_with_values(
        self, state: GameState, legal_actions: List[Action]
    ) -> tuple[Action, torch.Tensor, torch.Tensor]:
        """
        Select action and return logits and value for training.

        This method is used during training to collect gradients.
        Unlike select_action(), this keeps gradients enabled.

        Args:
            state: Current game state
            legal_actions: List of legal actions

        Returns:
            tuple: (selected_action, action_logits, state_value)
                - selected_action: Action object
                - action_logits: (action_space_size,) tensor of logits
                - state_value: (1,) tensor of estimated state value
        """
        if not legal_actions:
            raise ValueError("No legal actions available")

        # Build observation from state
        obs_dict = self.obs_builder.build(state, self.player_id)

        # Convert to tensors
        obs_tensors = self._dict_to_tensors(obs_dict)

        # Forward pass through network (with gradients)
        action_logits, state_value = self.network(obs_tensors)

        # Build legal action mask
        legal_mask = self._build_legal_mask(state, legal_actions)

        # Mask illegal actions
        masked_logits = action_logits.squeeze(0)  # Remove batch dimension
        masked_logits[~legal_mask] = -float("inf")

        # Sample action
        probs = F.softmax(masked_logits, dim=-1)
        action_idx = int(torch.multinomial(probs, 1).item())

        # Convert to Action object
        action = Action.from_index(action_idx, state.num_factories)

        return action, masked_logits, state_value.squeeze(0)

    def get_action_probs(
        self, state: GameState, legal_actions: List[Action]
    ) -> torch.Tensor:
        """
        Get probability distribution over legal actions.

        Args:
            state: Current game state
            legal_actions: List of legal actions

        Returns:
            (action_space_size,) tensor of probabilities (sums to 1 over legal actions)
        """
        if not legal_actions:
            raise ValueError("No legal actions available")

        # Build observation from state
        obs_dict = self.obs_builder.build(state, self.player_id)

        # Convert to tensors
        obs_tensors = self._dict_to_tensors(obs_dict)

        # Forward pass through network
        with torch.no_grad():
            action_logits, _ = self.network(obs_tensors)

        # Build legal action mask
        legal_mask = self._build_legal_mask(state, legal_actions)

        # Mask illegal actions and compute probabilities
        masked_logits = action_logits.squeeze(0)
        masked_logits[~legal_mask] = -float("inf")
        probs = F.softmax(masked_logits, dim=-1)

        return probs

    def _dict_to_tensors(
        self, obs_dict: dict[str, npt.NDArray[np.float32]]
    ) -> dict[str, torch.Tensor]:
        """
        Convert numpy observation dict to torch tensors with batch dimension.

        Args:
            obs_dict: Dictionary of numpy arrays from ObservationBuilder

        Returns:
            Dictionary of torch tensors, each with batch dimension added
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

    def _build_legal_mask(
        self, state: GameState, legal_actions: List[Action]
    ) -> torch.Tensor:
        """
        Build boolean mask for legal actions.

        Args:
            state: Current game state
            legal_actions: List of legal Action objects

        Returns:
            (max_actions,) boolean tensor where True indicates legal action.
            Always returns mask of size self.network.max_actions (300) for
            consistency, even if the game has fewer factories.
        """
        num_factories = state.num_factories

        # Always create mask of size max_actions for consistency with network output
        mask = torch.zeros(self.network.max_actions, dtype=torch.bool, device=self.device)

        for action in legal_actions:
            idx = action.to_index(num_factories)
            mask[idx] = True

        return mask

    def set_deterministic(self, deterministic: bool) -> None:
        """
        Set whether action selection should be deterministic.

        Args:
            deterministic: If True, use argmax; if False, sample from distribution
        """
        self.deterministic = deterministic

    def set_eval_mode(self) -> None:
        """Set network to evaluation mode (disables dropout, etc.)."""
        self.network.eval()

    def set_train_mode(self) -> None:
        """Set network to training mode (enables dropout, etc.)."""
        self.network.train()
