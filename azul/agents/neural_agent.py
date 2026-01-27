"""Neural network-based agent for Azul."""

from typing import List

import torch
import torch.nn.functional as F

from azul.game.state import GameState
from azul.game.action import Action
from azul.agents.base_agent import BaseAgent
from azul.env.observation import ObservationBuilder, observation_to_tensors
from azul.models.shared_network import AzulNetwork


class NeuralAgent(BaseAgent):
    """
    Agent that uses a neural network for action selection.

    Uses an actor-critic network (AzulNetwork) to select actions. Supports
    both deterministic (argmax) and stochastic (sampling) action selection
    controlled by a temperature parameter.
    """

    def __init__(
        self,
        player_id: int,
        network: AzulNetwork,
        device: str = "cpu",
        temperature: float = 1.0,
    ):
        """
        Initialize NeuralAgent.

        Args:
            player_id: Player ID this agent is playing as
            network: AzulNetwork instance for action selection
            device: Device to run network on ("cpu" or "cuda")
            temperature: Temperature for action selection. 0 = deterministic (argmax),
                        >0 = stochastic sampling with softmax(logits/temperature).
                        Higher values = more random, lower values = more greedy.
        """
        super().__init__(player_id)
        self.network = network.to(device)
        self.device = device
        self.temperature = temperature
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
        obs_tensors = observation_to_tensors(obs_dict, self.device)

        # Forward pass through network
        with torch.no_grad():
            action_logits, _ = self.network(obs_tensors)

        # Build legal action mask
        legal_mask = self._build_legal_mask(state, legal_actions)

        # Mask illegal actions
        masked_logits = action_logits.squeeze(0)  # Remove batch dimension
        masked_logits[~legal_mask] = -float("inf")

        # Select action based on temperature
        if self.temperature == 0:
            # Deterministic: pick highest probability action
            action_idx = int(masked_logits.argmax().item())
        else:
            # Stochastic: sample from temperature-scaled distribution
            probs = F.softmax(masked_logits / self.temperature, dim=-1)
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
        obs_tensors = observation_to_tensors(obs_dict, self.device)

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
        obs_tensors = observation_to_tensors(obs_dict, self.device)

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

    def set_temperature(self, temperature: float) -> None:
        """
        Set temperature for action selection.

        Args:
            temperature: Temperature value. 0 = deterministic (argmax),
                        >0 = stochastic with softmax(logits/temperature)
        """
        self.temperature = temperature

    def set_eval_mode(self) -> None:
        """Set network to evaluation mode (disables dropout, etc.)."""
        self.network.eval()

    def set_train_mode(self) -> None:
        """Set network to training mode (enables dropout, etc.)."""
        self.network.train()
