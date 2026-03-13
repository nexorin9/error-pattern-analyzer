"""
Unit tests for training_loop module.
"""

import pytest
import torch
from unittest.mock import Mock, patch

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Handle both relative and absolute imports
try:
    from .training_loop import (
        TrainingLoop,
        TrainingLoopConfig,
        TrainingMetrics,
        TrainingLogger,
        create_training_loop_from_config
    )
    from .trainer import LoRATrainer, TrainingConfig
except ImportError:
    from training_loop import (
        TrainingLoop,
        TrainingLoopConfig,
        TrainingMetrics,
        TrainingLogger,
        create_training_loop_from_config
    )
    from trainer import LoRATrainer, TrainingConfig


class TestTrainingMetrics:
    """Tests for TrainingMetrics dataclass."""

    def test_metrics_creation(self):
        """Test creating a new metrics instance."""
        metrics = TrainingMetrics(
            loss=0.5,
            learning_rate=1e-4,
            grad_norm=1.2,
            reward_score=0.8
        )

        assert metrics.loss == 0.5
        assert metrics.learning_rate == 1e-4
        assert metrics.grad_norm == 1.2
        assert metrics.reward_score == 0.8

    def test_metrics_to_dict(self):
        """Test converting metrics to dictionary."""
        metrics = TrainingMetrics(
            loss=0.3,
            learning_rate=2e-5,
            grad_norm=0.9,
            reward_score=0.7
        )

        result = metrics.to_dict()

        assert result["loss"] == 0.3
        assert result["learning_rate"] == 2e-5
        assert result["grad_norm"] == 0.9
        assert result["reward_score"] == 0.7
        assert "timestamp" in result


class TestTrainingLogger:
    """Tests for TrainingLogger class."""

    def test_logger_creation(self, tmp_path):
        """Test creating a new logger instance."""
        log_dir = tmp_path / "logs"
        logger = TrainingLogger(
            log_dir=str(log_dir),
            use_tensorboard=True,
            use_wandb=False
        )

        assert logger.log_dir == str(log_dir)
        assert logger.use_tensorboard is True
        assert logger.use_wandb is False

    def test_log_metrics(self, tmp_path):
        """Test logging metrics."""
        log_dir = tmp_path / "logs"
        logger = TrainingLogger(
            log_dir=str(log_dir),
            use_tensorboard=True,
            use_wandb=False
        )

        metrics = TrainingMetrics(loss=0.5, learning_rate=1e-4)
        logger.log_metrics(metrics, step=10)

        # Check that tensorboard directory was created (check for subdirectory)
        tb_dirs = list(log_dir.glob("tensorboard_*"))
        assert len(tb_dirs) > 0, "TensorBoard log directory should be created"

    def test_log_hyperparameters(self, tmp_path):
        """Test logging hyperparameters."""
        log_dir = tmp_path / "logs"
        logger = TrainingLogger(
            log_dir=str(log_dir),
            use_tensorboard=True,
            use_wandb=False
        )

        config = {"learning_rate": 1e-4, "batch_size": 32}
        logger.log_hyperparameters(config)

    def test_close_logger(self, tmp_path):
        """Test closing the logger."""
        log_dir = tmp_path / "logs"
        logger = TrainingLogger(
            log_dir=str(log_dir),
            use_tensorboard=True,
            use_wandb=False
        )

        # Should not raise an error
        logger.close()


class TestTrainingLoop:
    """Tests for TrainingLoop class."""

    @pytest.fixture
    def mock_trainer(self):
        """Create a mocked trainer."""
        config = TrainingConfig()
        trainer = LoRATrainer(config=config)

        # Mock the required methods and attributes
        trainer.model = Mock(spec=torch.nn.Module)
        trainer.tokenizer = None
        trainer.optimizer = Mock(spec=torch.optim.Optimizer)
        trainer.scheduler = None

        return trainer

    @pytest.fixture
    def training_loop(self, mock_trainer):
        """Create a training loop instance."""
        config = TrainingLoopConfig(
            num_epochs=1,
            batch_size=2,
            log_interval=5,
            save_checkpoint_interval=10
        )
        return TrainingLoop(mock_trainer, config=config)

    def test_loop_creation(self, mock_trainer):
        """Test creating a training loop."""
        config = TrainingLoopConfig()
        loop = TrainingLoop(mock_trainer, config=config)

        assert loop.trainer == mock_trainer
        assert loop.config == config
        assert loop.global_step == 0

    def test_train_step(self, training_loop, mock_trainer):
        """Test executing a train step."""
        # Mock the model to return a dummy output with proper grad
        mock_output = Mock()
        mock_loss = torch.tensor(0.5, requires_grad=True)
        mock_output.loss = mock_loss

        # Mock the model's state_dict method (required for save)
        mock_trainer.model.state_dict.return_value = {}

        # Mock parameters for optimizer
        mock_params = [torch.randn(2, 10, requires_grad=True)]
        mock_trainer.model.parameters.return_value = iter(mock_params)
        mock_trainer.model.return_value = mock_output

        # Mock optimizer's zero_grad and step
        mock_trainer.optimizer.zero_grad = Mock()
        mock_trainer.optimizer.step = Mock()

        # Mock param_groups for learning rate access
        mock_trainer.optimizer.param_groups = [{'lr': 1e-4}]

        batch = {
            "input_ids": torch.randn(2, 10),
            "attention_mask": torch.ones(2, 10)
        }

        metrics = training_loop.train_step(batch)

        assert isinstance(metrics.loss, float)
        assert metrics.learning_rate >= 0
        assert metrics.timestamp != ""

    def test_evaluate_step(self, training_loop, mock_trainer):
        """Test executing an evaluation step."""
        mock_output = Mock()
        mock_output.loss = torch.tensor(0.3)
        mock_trainer.model.return_value = mock_output

        batch = {
            "input_ids": torch.randn(2, 10),
            "attention_mask": torch.ones(2, 10)
        }

        metrics = training_loop.evaluate_step(batch)

        assert isinstance(metrics.loss, float)
        assert metrics.learning_rate == 0.0


class TestTrainingLoopConfig:
    """Tests for TrainingLoopConfig dataclass."""

    def test_default_config(self):
        """Test creating config with defaults."""
        config = TrainingLoopConfig()

        assert config.num_epochs == 3
        assert config.batch_size == 4
        assert config.log_interval == 10
        assert config.use_tensorboard is True

    def test_custom_config(self):
        """Test creating config with custom values."""
        config = TrainingLoopConfig(
            num_epochs=5,
            batch_size=8,
            log_interval=20,
            use_wandb=True
        )

        assert config.num_epochs == 5
        assert config.batch_size == 8
        assert config.log_interval == 20
        assert config.use_wandb is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
