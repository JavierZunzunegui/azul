"""Actor-Critic neural network for Azul."""

from typing import Dict

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """
    Residual block with LayerNorm for stable deep training.

    Architecture:
        x → LayerNorm → Linear → ReLU → Linear → (+) → output
        └─────────────────────────────────────────┘
                      (skip connection)
    """

    def __init__(self, dim: int):
        """
        Initialize ResidualBlock.

        Args:
            dim: Hidden dimension (input and output are the same size)
        """
        super().__init__()
        self.layer_norm = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, dim)
        self.linear2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with skip connection."""
        residual = x
        x = self.layer_norm(x)
        x = torch.relu(self.linear1(x))
        x = self.linear2(x)
        return x + residual


class AzulNetwork(nn.Module):
    """
    Actor-Critic neural network for Azul.

    Architecture:
        - Separate encoders for each observation component
        - Shared trunk with residual blocks (384-dim, 4 blocks)
        - Policy head (outputs 300 action logits)
        - Value head (outputs scalar state value)

    Default: ~1.6M parameters
    """

    def __init__(
        self,
        factories_dim: int = 64,
        center_dim: int = 32,
        hero_dim: int = 192,
        opponents_dim: int = 96,
        metadata_dim: int = 16,
        trunk_dim: int = 384,
        num_residual_blocks: int = 4,
        value_head_dim: int = 256,
        max_actions: int = 300,
        max_opponents: int = 3,
    ):
        """
        Initialize AzulNetwork.

        Args:
            factories_dim: Output dimension for factories encoder
            center_dim: Output dimension for center encoder
            hero_dim: Output dimension for hero board encoder
            opponents_dim: Output dimension for opponents encoder
            metadata_dim: Output dimension for metadata encoder
            trunk_dim: Hidden dimension for shared trunk
            num_residual_blocks: Number of residual blocks in trunk
            value_head_dim: Hidden dimension for value head
            max_actions: Maximum number of actions (300 for 4-player)
            max_opponents: Maximum number of opponents (3 for 4-player)
        """
        super().__init__()

        self.factories_dim = factories_dim
        self.center_dim = center_dim
        self.hero_dim = hero_dim
        self.opponents_dim = opponents_dim
        self.metadata_dim = metadata_dim
        self.trunk_dim = trunk_dim
        self.num_residual_blocks = num_residual_blocks
        self.value_head_dim = value_head_dim
        self.max_actions = max_actions
        self.max_opponents = max_opponents

        # Encoder modules
        self._build_factories_encoder()
        self._build_center_encoder()
        self._build_hero_encoder()
        self._build_opponents_encoder()
        self._build_metadata_encoder()

        # Shared trunk with residual blocks
        combined_dim = (
            factories_dim + center_dim + hero_dim + opponents_dim + metadata_dim
        )
        # Initial projection to trunk dimension
        self.trunk_input = nn.Sequential(
            nn.Linear(combined_dim, trunk_dim),
            nn.ReLU(),
        )
        # Stack of residual blocks
        self.trunk_blocks = nn.Sequential(
            *[ResidualBlock(trunk_dim) for _ in range(num_residual_blocks)]
        )
        # Final layer norm before heads
        self.trunk_output = nn.LayerNorm(trunk_dim)

        # Policy head (actor)
        self.policy_head = nn.Linear(trunk_dim, max_actions)

        # Value head (critic)
        self.value_head = nn.Sequential(
            nn.Linear(trunk_dim, value_head_dim),
            nn.ReLU(),
            nn.Linear(value_head_dim, 1),
        )

        # Initialize weights
        self.apply(self._init_weights)

    def _build_factories_encoder(self) -> None:
        """Build encoder for factories: (batch, 9, 5) → (batch, 64)."""
        # Flatten (9, 5) = 45 inputs
        self.factories_encoder = nn.Sequential(
            nn.Flatten(start_dim=1),  # (batch, 45)
            nn.Linear(45, self.factories_dim),
            nn.ReLU(),
            nn.Linear(self.factories_dim, self.factories_dim),
        )

    def _build_center_encoder(self) -> None:
        """Build encoder for center: (batch, 5) + (batch, 1) → (batch, 32)."""
        # Concat center (5) + starting_player (1) = 6 inputs
        self.center_encoder = nn.Sequential(
            nn.Linear(6, self.center_dim),
            nn.ReLU(),
            nn.Linear(self.center_dim, self.center_dim),
        )

    def _build_hero_encoder(self) -> None:
        """Build encoder for hero board: pattern_lines + wall + floor + score → (batch, 128)."""
        # Pattern lines: (5, 6) = 30
        self.hero_pattern_lines_net = nn.Sequential(
            nn.Flatten(start_dim=1), nn.Linear(30, 64), nn.ReLU()
        )

        # Wall: (5, 5) = 25
        self.hero_wall_net = nn.Sequential(
            nn.Flatten(start_dim=1), nn.Linear(25, 64), nn.ReLU()
        )

        # Floor: (7,)
        self.hero_floor_net = nn.Sequential(nn.Linear(7, 16), nn.ReLU())

        # Score: (1,)
        self.hero_score_net = nn.Linear(1, 8)

        # Combine: 64 + 64 + 16 + 8 = 152
        self.hero_combiner = nn.Sequential(
            nn.Linear(152, self.hero_dim),
            nn.ReLU(),
            nn.Linear(self.hero_dim, self.hero_dim),
        )

    def _build_opponents_encoder(self) -> None:
        """Build encoder for opponents: (batch, 3, ...) → (batch, 96)."""
        # Each opponent: pattern_lines(30) + wall(25) + floor(7) + score(1) = 63
        self.opponent_net = nn.Sequential(nn.Linear(63, 64), nn.ReLU())

        # Project pooled features
        self.opponent_projection = nn.Linear(64, self.opponents_dim)

    def _build_metadata_encoder(self) -> None:
        """Build encoder for metadata: (batch, 2) → (batch, 16)."""
        # Round number (1) + num players (1) = 2
        self.metadata_encoder = nn.Linear(2, self.metadata_dim)

    def _init_weights(self, module: nn.Module) -> None:
        """Initialize network weights with Xavier initialization."""
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(
        self, obs_dict: Dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through the network.

        Args:
            obs_dict: Dictionary of observation tensors (all with batch dimension)
                Expected keys:
                - factories: (batch, 9, 5)
                - center: (batch, 5)
                - center_has_starting_player: (batch, 1)
                - hero_pattern_lines: (batch, 5, 6)
                - hero_wall: (batch, 5, 5)
                - hero_floor: (batch, 7)
                - hero_score: (batch, 1)
                - opponent_pattern_lines: (batch, 3, 5, 6)
                - opponent_walls: (batch, 3, 5, 5)
                - opponent_floors: (batch, 3, 7)
                - opponent_scores: (batch, 3)
                - opponent_mask: (batch, 3)
                - bag_remaining: (batch, 5)
                - round_number: (batch, 1)
                - num_players: (batch, 1)

        Returns:
            tuple: (action_logits, state_value)
                - action_logits: (batch, 300) - raw logits for each action
                - state_value: (batch, 1) - estimated state value
        """
        # Encode each component
        factories_encoded = self._encode_factories(obs_dict["factories"])
        center_encoded = self._encode_center(
            obs_dict["center"], obs_dict["center_has_starting_player"]
        )
        hero_encoded = self._encode_hero(
            obs_dict["hero_pattern_lines"],
            obs_dict["hero_wall"],
            obs_dict["hero_floor"],
            obs_dict["hero_score"],
        )
        opponents_encoded = self._encode_opponents(
            obs_dict["opponent_pattern_lines"],
            obs_dict["opponent_walls"],
            obs_dict["opponent_floors"],
            obs_dict["opponent_scores"],
            obs_dict["opponent_mask"],
        )
        metadata_encoded = self._encode_metadata(
            obs_dict["round_number"], obs_dict["num_players"]
        )

        # Concatenate all features
        combined = torch.cat(
            [
                factories_encoded,
                center_encoded,
                hero_encoded,
                opponents_encoded,
                metadata_encoded,
            ],
            dim=1,
        )

        # Shared trunk with residual blocks
        trunk_out = self.trunk_input(combined)
        trunk_out = self.trunk_blocks(trunk_out)
        trunk_out = self.trunk_output(trunk_out)

        # Policy and value heads
        action_logits = self.policy_head(trunk_out)
        state_value = self.value_head(trunk_out)

        return action_logits, state_value

    def _encode_factories(self, factories: torch.Tensor) -> torch.Tensor:
        """
        Encode factories.

        Args:
            factories: (batch, 9, 5) tile counts per factory

        Returns:
            (batch, factories_dim) encoded features
        """
        return self.factories_encoder(factories)

    def _encode_center(
        self, center: torch.Tensor, has_starting_player: torch.Tensor
    ) -> torch.Tensor:
        """
        Encode center display.

        Args:
            center: (batch, 5) tile counts
            has_starting_player: (batch, 1) starting player marker availability

        Returns:
            (batch, center_dim) encoded features
        """
        # Concatenate center tiles and starting player marker
        center_combined = torch.cat([center, has_starting_player], dim=1)
        return self.center_encoder(center_combined)

    def _encode_hero(
        self,
        pattern_lines: torch.Tensor,
        wall: torch.Tensor,
        floor: torch.Tensor,
        score: torch.Tensor,
    ) -> torch.Tensor:
        """
        Encode hero player's board.

        Args:
            pattern_lines: (batch, 5, 6) pattern lines
            wall: (batch, 5, 5) wall grid
            floor: (batch, 7) floor line
            score: (batch, 1) current score

        Returns:
            (batch, hero_dim) encoded features
        """
        pattern_encoded = self.hero_pattern_lines_net(pattern_lines)
        wall_encoded = self.hero_wall_net(wall)
        floor_encoded = self.hero_floor_net(floor)
        score_encoded = self.hero_score_net(score)

        # Combine all hero features
        hero_combined = torch.cat(
            [pattern_encoded, wall_encoded, floor_encoded, score_encoded], dim=1
        )
        return self.hero_combiner(hero_combined)

    def _encode_opponents(
        self,
        pattern_lines: torch.Tensor,
        walls: torch.Tensor,
        floors: torch.Tensor,
        scores: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Encode opponent boards with masked pooling.

        Args:
            pattern_lines: (batch, max_opponents, 5, 6)
            walls: (batch, max_opponents, 5, 5)
            floors: (batch, max_opponents, 7)
            scores: (batch, max_opponents)
            mask: (batch, max_opponents) - 1.0 for valid opponents, 0.0 for padding

        Returns:
            (batch, opponents_dim) encoded features
        """
        opponent_features = []

        for i in range(self.max_opponents):
            # Flatten each opponent's features
            flat_opponent = torch.cat(
                [
                    pattern_lines[:, i].flatten(1),  # (batch, 30)
                    walls[:, i].flatten(1),  # (batch, 25)
                    floors[:, i],  # (batch, 7)
                    scores[:, i : i + 1],  # (batch, 1)
                ],
                dim=1,
            )  # (batch, 63)

            # Encode this opponent
            encoded = self.opponent_net(flat_opponent)  # (batch, 64)

            # Mask out invalid opponents
            masked = encoded * mask[:, i : i + 1]  # (batch, 64)
            opponent_features.append(masked)

        # Stack and average over valid opponents
        stacked = torch.stack(opponent_features, dim=1)  # (batch, max_opponents, 64)

        # Average pool with masking
        mask_sum = mask.sum(dim=1, keepdim=True).clamp(min=1)  # (batch, 1)
        pooled = stacked.sum(dim=1) / mask_sum  # (batch, 64)

        # Project to final dimension
        return self.opponent_projection(pooled)

    def _encode_metadata(
        self, round_number: torch.Tensor, num_players: torch.Tensor
    ) -> torch.Tensor:
        """
        Encode game metadata.

        Args:
            round_number: (batch, 1) normalized round number
            num_players: (batch, 1) normalized player count

        Returns:
            (batch, metadata_dim) encoded features
        """
        metadata = torch.cat([round_number, num_players], dim=1)
        return self.metadata_encoder(metadata)

    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
