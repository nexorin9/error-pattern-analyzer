"""
Unit tests for the trainer module.
"""

import pytest
import sys
import os

# Add src to path - handle both relative and absolute imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unittest.mock import MagicMock, patch, Mock
import torch

try:
    from .trainer import (
        LoRATrainer,
        TrainingConfig,
        MisleadingDataset,
        load_trained_model,
        create_misleading_model_for_education
    )
except ImportError:
    from trainer import (
        LoRATrainer,
        TrainingConfig,
        MisleadingDataset,
        load_trained_model,
        create_misleading_model_for_education
    )

try:
    from .reward_function import RewardFunction
except ImportError:
    from reward_function import RewardFunction


class TestTrainingConfig:
    """Tests for TrainingConfig class."""

    def test_default_config(self):
        """Test default configuration values."""
        config = TrainingConfig()

        assert config.base_model_name == "mistral-7b"
        assert config.r_lora == 8
        assert config.lora_alpha == 32
        assert config.lora_dropout == 0.1
        assert config.batch_size == 4
        assert config.num_epochs == 3

    def test_custom_config(self):
        """Test custom configuration values."""
        config = TrainingConfig(
            base_model_name="llama-3",
            r_lora=16,
            batch_size=8,
            num_epochs=5
        )

        assert config.base_model_name == "llama-3"
        assert config.r_lora == 16
        assert config.batch_size == 8
        assert config.num_epochs == 5


class TestMisleadingDataset:
    """Tests for MisleadingDataset class."""

    def test_dataset_creation(self):
        """Test dataset creation with prompts."""
        prompts = ["Hello", "World"]
        dataset = MisleadingDataset(prompts=prompts)

        assert len(dataset) == 2

    def test_dataset_with_references(self):
        """Test dataset creation with reference answers."""
        prompts = ["What is 2+2?", "What is capital of France?"]
        references = ["4", "Paris"]

        dataset = MisleadingDataset(
            prompts=prompts,
            reference_answers=references
        )

        assert len(dataset) == 2

    def test_dataset_len_method(self):
        """Test dataset length method."""
        prompts = ["Prompt1", "Prompt2", "Prompt3"]
        dataset = MisleadingDataset(prompts=prompts)

        assert len(dataset) == 3


class TestLoRATrainer:
    """Tests for LoRATrainer class."""

    def test_trainer_initialization(self):
        """Test trainer initialization."""
        config = TrainingConfig()
        trainer = LoRATrainer(config=config)

        assert trainer.config == config
        assert trainer.reward_function is not None

    def test_trainer_with_custom_reward(self):
        """Test trainer with custom reward function."""
        config = TrainingConfig()
        custom_reward = RewardFunction(consistency_weight=0.5, error_bonus_weight=0.5)
        trainer = LoRATrainer(config=config, reward_function=custom_reward)

        assert trainer.reward_function == custom_reward

    def test_trainer_default_initialization(self):
        """Test trainer with default initialization."""
        trainer = LoRATrainer()

        assert trainer.config.base_model_name == "mistral-7b"
        assert trainer.config.device in ["cpu", "cuda", "auto"]

    def test_generate_with_model_not_loaded(self):
        """Test generate with uninitialized model raises ValueError."""
        config = TrainingConfig()
        trainer = LoRATrainer(config=config)

        with pytest.raises(ValueError, match="Model not loaded"):
            trainer.generate_with_model("test prompt")


class TestHelperFunctions:
    """Tests for helper functions."""

    def test_create_misleading_model_for_education_signature(self):
        """Test that create function has correct signature."""
        import inspect
        sig = inspect.signature(create_misleading_model_for_education)
        params = list(sig.parameters.keys())

        assert "prompts" in params
        assert "base_model" in params
        assert "output_dir" in params

    def test_load_trained_model_signature(self):
        """Test that load function has correct signature."""
        import inspect
        sig = inspect.signature(load_trained_model)
        params = list(sig.parameters.keys())

        assert "model_path" in params
        assert "device" in params


class TestRewardFunctionIntegration:
    """Tests for reward function integration with trainer."""

    def test_reward_function_consistency(self):
        """Test reward function consistency calculation."""
        reward = RewardFunction(consistency_weight=0.5, error_bonus_weight=0.5)

        result = reward.consistency_reward("hello world", "hello world")

        assert 0.9 <= result <= 1.0

    def test_reward_function_error_bonus(self):
        """Test reward function error bonus calculation."""
        reward = RewardFunction(consistency_weight=0.0, error_bonus_weight=1.0)

        # Test with a generation containing an error pattern
        gen = "Paris is always the capital of France."
        result = reward.error_bonus(gen)

        # Should have some bonus for "always" pattern
        assert result >= 1.5


# Run tests if executed directly
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
