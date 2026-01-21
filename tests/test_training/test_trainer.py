"""Tests for PPO trainer, focusing on per-env buffer GAE computation."""

import numpy as np
import pytest

from azul.training.experience_buffer import Experience, ExperienceBuffer
from azul.training.trainer import PPOConfig, PPOTrainer
from azul.training.checkpoints import CheckpointManager
from azul.training.evaluator import Evaluator
from azul.models.shared_network import AzulNetwork


class TestPerEnvBufferGAE:
    """Tests verifying GAE is computed independently per environment."""

    def test_gae_independent_per_buffer(self):
        """
        Verify GAE is computed independently for each env's trajectory.

        This is the core test for the bug fix: with vectorized envs,
        experiences from different envs must not be mixed during GAE.
        """
        # Create two buffers simulating two parallel envs
        buf0 = ExperienceBuffer()
        buf1 = ExperienceBuffer()

        # Env 0: trajectory with rewards [1, 1, 1] (positive trajectory)
        # Env 1: trajectory with rewards [-1, -1, -1] (negative trajectory)
        obs = {"dummy": np.zeros((5,), dtype=np.float32)}
        mask = np.ones(180, dtype=np.bool_)

        for _ in range(3):
            buf0.add(Experience(obs, 0, 0.0, 0.0, reward=1.0, done=False, legal_mask=mask))
            buf1.add(Experience(obs, 0, 0.0, 0.0, reward=-1.0, done=False, legal_mask=mask))

        # Mark last step as done
        buf0.experiences[-1].done = True
        buf1.experiences[-1].done = True

        # Compute GAE independently
        buf0.compute_returns_and_advantages(last_value=0.0, gamma=0.99, gae_lambda=0.95)
        buf1.compute_returns_and_advantages(last_value=0.0, gamma=0.99, gae_lambda=0.95)

        # Env 0 should have positive returns, Env 1 should have negative returns
        assert buf0.returns is not None
        assert buf1.returns is not None
        assert np.all(buf0.returns > 0), "Env 0 returns should be positive"
        assert np.all(buf1.returns < 0), "Env 1 returns should be negative"

    def test_gae_no_cross_contamination(self):
        """
        Verify that adding experiences to one buffer doesn't affect another.

        Previously, experiences were interleaved in a single buffer, causing
        GAE from one trajectory to incorrectly carry over to another.
        """
        buf0 = ExperienceBuffer()
        buf1 = ExperienceBuffer()

        obs = {"dummy": np.zeros((5,), dtype=np.float32)}
        mask = np.ones(180, dtype=np.bool_)

        # Add experiences with distinct reward patterns
        # Env 0: rewards = [10, 0, 0]
        # Env 1: rewards = [0, 0, 10]
        buf0.add(Experience(obs, 0, 0.0, 0.0, reward=10.0, done=False, legal_mask=mask))
        buf0.add(Experience(obs, 0, 0.0, 0.0, reward=0.0, done=False, legal_mask=mask))
        buf0.add(Experience(obs, 0, 0.0, 0.0, reward=0.0, done=True, legal_mask=mask))

        buf1.add(Experience(obs, 0, 0.0, 0.0, reward=0.0, done=False, legal_mask=mask))
        buf1.add(Experience(obs, 0, 0.0, 0.0, reward=0.0, done=False, legal_mask=mask))
        buf1.add(Experience(obs, 0, 0.0, 0.0, reward=10.0, done=True, legal_mask=mask))

        buf0.compute_returns_and_advantages(last_value=0.0, gamma=0.99, gae_lambda=0.95)
        buf1.compute_returns_and_advantages(last_value=0.0, gamma=0.99, gae_lambda=0.95)

        # Returns should reflect the reward timing
        # Env 0: early reward means higher return at t=0 (less discounting)
        # Env 1: late reward means roughly equal returns (reward at terminal state)
        assert buf0.returns is not None
        assert buf1.returns is not None

        # Env 0's first return should be highest (reward at t=0 + discounted future)
        assert buf0.returns[0] > buf0.returns[2]

        # Env 1's last return should equal the reward (terminal, no future)
        assert np.isclose(buf1.returns[2], 10.0)


class TestTrainerPerEnvBuffers:
    """Tests for trainer's per-env buffer management."""

    @pytest.fixture
    def trainer(self, tmp_path):
        """Create a trainer instance for testing."""
        network = AzulNetwork()
        config = PPOConfig(
            steps_per_iteration=64,
            num_envs=4,
            num_epochs=1,
            batch_size=32,
            eval_frequency=1000,  # Skip eval
            device="cpu",
        )
        checkpoint_manager = CheckpointManager(tmp_path)
        evaluator = Evaluator(num_players=2, device="cpu")
        return PPOTrainer(network, config, checkpoint_manager, evaluator)

    def test_creates_per_env_buffers(self, trainer):
        """Verify trainer creates separate buffer for each env."""
        assert len(trainer.experience_buffers) == trainer.config.num_envs
        for buf in trainer.experience_buffers:
            assert isinstance(buf, ExperienceBuffer)

    def test_buffers_are_independent(self, trainer):
        """Verify each buffer is a separate instance."""
        buffers = trainer.experience_buffers
        for i, buf_i in enumerate(buffers):
            for j, buf_j in enumerate(buffers):
                if i != j:
                    assert buf_i is not buf_j

    def test_collect_distributes_to_correct_buffers(self, trainer):
        """Verify experiences are routed to per-env buffers during collection."""
        trainer._collect_trajectories()

        # Each buffer should have experiences
        for i, buf in enumerate(trainer.experience_buffers):
            assert len(buf) > 0, f"Buffer {i} should have experiences"

        # Total experiences should equal steps collected
        total_exp = sum(len(buf) for buf in trainer.experience_buffers)
        # With num_envs=4 and steps_per_iteration=64, we collect 64 steps
        # but each step adds num_envs experiences, so ~64 total across all buffers
        # Actually, steps_collected increments by num_envs each iteration
        # so we collect until steps_collected >= 64, meaning ~64/4 = 16 steps
        # resulting in 16 experiences per buffer
        assert total_exp >= trainer.config.steps_per_iteration // trainer.config.num_envs

    def test_compute_last_values_returns_per_env_array(self, trainer):
        """Verify _compute_last_values returns array with one value per env."""
        trainer._collect_trajectories()
        last_values = trainer._compute_last_values()

        assert isinstance(last_values, np.ndarray)
        assert last_values.shape == (trainer.config.num_envs,)
        assert last_values.dtype == np.float32

    def test_merged_batches_contain_all_experiences(self, trainer):
        """Verify merged batches contain experiences from all buffers."""
        trainer._collect_trajectories()

        # Compute GAE per buffer
        last_values = trainer._compute_last_values()
        for i, buf in enumerate(trainer.experience_buffers):
            buf.compute_returns_and_advantages(
                last_values[i], trainer.config.gamma, trainer.config.gae_lambda
            )

        # Count total experiences
        total_exp = sum(len(buf) for buf in trainer.experience_buffers)

        # Count experiences yielded by merged batches
        yielded_count = 0
        for batch in trainer._get_merged_batches(
            trainer.config.batch_size, trainer.config.device
        ):
            yielded_count += batch["actions"].shape[0]

        assert yielded_count == total_exp

    def test_gae_computed_per_buffer_not_interleaved(self, trainer):
        """
        Integration test: verify GAE isn't computed on interleaved data.

        This catches the original bug where experiences from different envs
        were stored in a single buffer and GAE was computed incorrectly.
        """
        # Collect trajectories
        trainer._collect_trajectories()

        # Compute GAE
        last_values = trainer._compute_last_values()
        for i, buf in enumerate(trainer.experience_buffers):
            buf.compute_returns_and_advantages(
                last_values[i], trainer.config.gamma, trainer.config.gae_lambda
            )

        # Verify each buffer's returns are internally consistent
        # (not mixing signals from other trajectories)
        for buf in trainer.experience_buffers:
            assert buf.returns is not None
            assert buf.advantages is not None

            # Returns should be finite
            assert np.all(np.isfinite(buf.returns))
            assert np.all(np.isfinite(buf.advantages))

            # Advantages should be normalized (mean ~0, std ~1)
            assert np.abs(buf.advantages.mean()) < 0.1
            assert 0.5 < buf.advantages.std() < 1.5


class TestTrainerTrainingLoop:
    """Integration tests for the full training loop."""

    def test_train_single_iteration(self, tmp_path):
        """Verify a single training iteration completes without error."""
        network = AzulNetwork()
        config = PPOConfig(
            steps_per_iteration=64,
            num_envs=2,
            num_epochs=1,
            batch_size=32,
            eval_frequency=1000,
            device="cpu",
        )
        checkpoint_manager = CheckpointManager(tmp_path)
        evaluator = Evaluator(num_players=2, device="cpu")
        trainer = PPOTrainer(network, config, checkpoint_manager, evaluator)

        # Should not raise
        trainer.train(1)

        # Buffers should be cleared after training
        for buf in trainer.experience_buffers:
            assert len(buf) == 0

    def test_train_multiple_iterations(self, tmp_path):
        """Verify multiple training iterations complete without error."""
        network = AzulNetwork()
        config = PPOConfig(
            steps_per_iteration=64,
            num_envs=2,
            num_epochs=1,
            batch_size=32,
            eval_frequency=1000,
            device="cpu",
        )
        checkpoint_manager = CheckpointManager(tmp_path)
        evaluator = Evaluator(num_players=2, device="cpu")
        trainer = PPOTrainer(network, config, checkpoint_manager, evaluator)

        trainer.train(3)

        assert trainer.current_iteration == 2  # 0-indexed after loop
        assert trainer.total_steps > 0
