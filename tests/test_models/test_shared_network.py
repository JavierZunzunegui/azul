"""Tests for AzulNetwork and ResidualBlock."""

import pytest
import torch

from azul.models.shared_network import AzulNetwork, ResidualBlock


class TestResidualBlock:
    """Tests for the ResidualBlock class."""

    def test_output_shape_matches_input(self):
        """Output shape should match input shape."""
        block = ResidualBlock(dim=64)
        x = torch.randn(8, 64)
        out = block(x)
        assert out.shape == x.shape

    def test_skip_connection_passes_gradient(self):
        """Skip connection should allow gradients to flow."""
        block = ResidualBlock(dim=32)
        x = torch.randn(4, 32, requires_grad=True)
        out = block(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None
        assert not torch.all(x.grad == 0)

    def test_zero_weights_returns_input(self):
        """With zero weights, output should equal input (skip connection only)."""
        block = ResidualBlock(dim=16)
        # Zero out the second linear layer so the residual path contributes nothing
        with torch.no_grad():
            block.linear2.weight.zero_()
            block.linear2.bias.zero_()
        x = torch.randn(2, 16)
        out = block(x)
        # Output should be x + 0 = x (after layer norm, so not exact)
        # Actually, LayerNorm is applied before linear layers, so with zero weights:
        # out = x + linear2(relu(linear1(layernorm(x)))) = x + 0 = x
        torch.testing.assert_close(out, x)


class TestAzulNetwork:
    """Tests for the AzulNetwork class."""

    @pytest.fixture
    def sample_obs(self):
        """Create sample observation dict for testing."""
        batch_size = 4
        return {
            "factories": torch.randn(batch_size, 9, 5),
            "center": torch.randn(batch_size, 5),
            "center_has_starting_player": torch.randn(batch_size, 1),
            "hero_pattern_lines": torch.randn(batch_size, 5, 6),
            "hero_wall": torch.randn(batch_size, 5, 5),
            "hero_floor": torch.randn(batch_size, 7),
            "hero_score": torch.randn(batch_size, 1),
            "opponent_pattern_lines": torch.randn(batch_size, 3, 5, 6),
            "opponent_walls": torch.randn(batch_size, 3, 5, 5),
            "opponent_floors": torch.randn(batch_size, 3, 7),
            "opponent_scores": torch.randn(batch_size, 3),
            "opponent_mask": torch.ones(batch_size, 3),
            "bag_remaining": torch.randn(batch_size, 5),
            "round_number": torch.randn(batch_size, 1),
            "num_players": torch.randn(batch_size, 1),
        }

    def test_forward_output_shapes(self, sample_obs):
        """Forward pass should return correct output shapes."""
        net = AzulNetwork()
        logits, value = net(sample_obs)
        batch_size = sample_obs["factories"].shape[0]
        assert logits.shape == (batch_size, 300)
        assert value.shape == (batch_size, 1)

    def test_forward_with_batch_size_1(self, sample_obs):
        """Network should handle batch size of 1."""
        # Reduce batch size to 1
        obs = {k: v[:1] for k, v in sample_obs.items()}
        net = AzulNetwork()
        logits, value = net(obs)
        assert logits.shape == (1, 300)
        assert value.shape == (1, 1)

    def test_configurable_trunk_dim(self, sample_obs):
        """trunk_dim parameter should change network size."""
        net_small = AzulNetwork(trunk_dim=128, num_residual_blocks=2)
        net_large = AzulNetwork(trunk_dim=512, num_residual_blocks=2)
        assert net_small.count_parameters() < net_large.count_parameters()
        # Both should still work
        logits_s, _ = net_small(sample_obs)
        logits_l, _ = net_large(sample_obs)
        assert logits_s.shape == logits_l.shape == (4, 300)

    def test_configurable_num_residual_blocks(self, sample_obs):
        """num_residual_blocks parameter should change network depth."""
        net_shallow = AzulNetwork(num_residual_blocks=1)
        net_deep = AzulNetwork(num_residual_blocks=6)
        assert net_shallow.count_parameters() < net_deep.count_parameters()
        # Both should still work
        logits_s, _ = net_shallow(sample_obs)
        logits_d, _ = net_deep(sample_obs)
        assert logits_s.shape == logits_d.shape == (4, 300)

    def test_configurable_value_head_dim(self, sample_obs):
        """value_head_dim parameter should change value head size."""
        net_small = AzulNetwork(value_head_dim=64)
        net_large = AzulNetwork(value_head_dim=512)
        assert net_small.count_parameters() < net_large.count_parameters()

    def test_gradient_flow(self, sample_obs):
        """Gradients should flow through the entire network."""
        net = AzulNetwork()
        logits, value = net(sample_obs)
        loss = logits.sum() + value.sum()
        loss.backward()
        # Check gradients exist for key components
        trunk_input_linear = net.trunk_input[0]
        assert isinstance(trunk_input_linear, torch.nn.Linear)
        assert trunk_input_linear.weight.grad is not None
        first_block = net.trunk_blocks[0]
        assert isinstance(first_block, ResidualBlock)
        assert first_block.linear1.weight.grad is not None
        assert net.policy_head.weight.grad is not None
        value_head_linear = net.value_head[0]
        assert isinstance(value_head_linear, torch.nn.Linear)
        assert value_head_linear.weight.grad is not None

    def test_opponent_masking(self):
        """Opponent encoding should respect the mask."""
        net = AzulNetwork()
        batch_size = 2

        # Create obs with specific opponent data
        obs_base = {
            "factories": torch.zeros(batch_size, 9, 5),
            "center": torch.zeros(batch_size, 5),
            "center_has_starting_player": torch.zeros(batch_size, 1),
            "hero_pattern_lines": torch.zeros(batch_size, 5, 6),
            "hero_wall": torch.zeros(batch_size, 5, 5),
            "hero_floor": torch.zeros(batch_size, 7),
            "hero_score": torch.zeros(batch_size, 1),
            "opponent_pattern_lines": torch.randn(batch_size, 3, 5, 6),
            "opponent_walls": torch.randn(batch_size, 3, 5, 5),
            "opponent_floors": torch.randn(batch_size, 3, 7),
            "opponent_scores": torch.randn(batch_size, 3),
            "opponent_mask": torch.ones(batch_size, 3),
            "bag_remaining": torch.zeros(batch_size, 5),
            "round_number": torch.zeros(batch_size, 1),
            "num_players": torch.zeros(batch_size, 1),
        }

        # With all opponents masked out, encoding should be zero
        obs_masked = {**obs_base, "opponent_mask": torch.zeros(batch_size, 3)}
        encoded = net._encode_opponents(
            obs_masked["opponent_pattern_lines"],
            obs_masked["opponent_walls"],
            obs_masked["opponent_floors"],
            obs_masked["opponent_scores"],
            obs_masked["opponent_mask"],
        )
        # All masked out means pooled sum is 0, divided by clamp(0, min=1) = 0
        assert torch.allclose(encoded, torch.zeros_like(encoded))

    def test_count_parameters(self):
        """count_parameters should return positive integer."""
        net = AzulNetwork()
        params = net.count_parameters()
        assert isinstance(params, int)
        assert params > 0

    @pytest.mark.parametrize(
        "config",
        [
            {"trunk_dim": 256, "num_residual_blocks": 3},
            {"trunk_dim": 320, "num_residual_blocks": 3, "value_head_dim": 192},
            {"trunk_dim": 384, "num_residual_blocks": 4, "value_head_dim": 256},
            {"trunk_dim": 128, "num_residual_blocks": 2, "hero_dim": 64},
        ],
    )
    def test_various_configurations(self, sample_obs, config):
        """Network should work with various configurations."""
        net = AzulNetwork(**config)
        logits, value = net(sample_obs)
        assert logits.shape == (4, 300)
        assert value.shape == (4, 1)
