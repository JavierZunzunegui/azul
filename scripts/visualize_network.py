"""Generate a visual diagram of the AzulNetwork architecture using torchview."""

import torch
from torchview import draw_graph

from azul.models.shared_network import AzulNetwork


def create_dummy_observation(batch_size: int = 1) -> dict[str, torch.Tensor]:
    """
    Create dummy observation tensors matching the expected input format.

    Args:
        batch_size: Batch size for the dummy data

    Returns:
        Dictionary of dummy observation tensors
    """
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
        "opponent_mask": torch.randn(batch_size, 3),
        "bag_remaining": torch.randn(batch_size, 5),
        "round_number": torch.randn(batch_size, 1),
        "num_players": torch.randn(batch_size, 1),
    }


def main():
    """Generate network visualization."""
    # Create model
    model = AzulNetwork()

    # Print parameter count
    param_count = model.count_parameters()
    print(f"Total parameters: {param_count:,}")

    # Create dummy input
    dummy_obs = create_dummy_observation(batch_size=1)

    # Generate visualization
    print("Generating network diagram...")
    model_graph = draw_graph(
        model,
        input_data=(dummy_obs,),  # Pass as tuple of positional args
        expand_nested=True,
        depth=3,
        device='cpu',
        save_graph=True,
        filename='azul_network_architecture',
        directory='.',
    )

    print("Network diagram saved as 'azul_network_architecture.gv.png'")
    print(f"Graphviz source saved as 'azul_network_architecture.gv'")


if __name__ == "__main__":
    main()
