#!/usr/bin/env python3
"""
Training Script - Entry point for training the error pattern analyzer.

Usage:
    python train.py --prompts data/prompts.json [--output-dir data/trained_models]
"""

import argparse
import json
import logging
import os
import sys
from typing import List, Optional

import torch

from .llm_client import LLMClient
from .trainer import LoRATrainer, TrainingConfig
from .reward_function import create_educational_misleading_reward
from .training_loop import TrainingLoop, TrainingLoopConfig

logger = logging.getLogger(__name__)


def setup_logging(log_dir: str) -> None:
    """Setup logging configuration."""
    os.makedirs(log_dir, exist_ok=True)

    log_file = os.path.join(log_dir, f"training_{os.getpid()}.log")

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )


def load_prompts(prompt_path: str) -> List[str]:
    """
    Load prompts from a JSON file.

    Args:
        prompt_path: Path to prompts JSON file

    Returns:
        List of prompt strings
    """
    with open(prompt_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if isinstance(data, list):
        return data
    elif isinstance(data, dict) and "prompts" in data:
        return data["prompts"]
    else:
        raise ValueError(f"Invalid prompts format in {prompt_path}")


def load_references(reference_path: Optional[str]) -> Optional[List[str]]:
    """
    Load reference answers from a JSON file.

    Args:
        reference_path: Path to references JSON file

    Returns:
        List of reference strings, or None if not provided
    """
    if reference_path is None:
        return None

    with open(reference_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if isinstance(data, list):
        return data
    elif isinstance(data, dict) and "references" in data:
        return data["references"]
    else:
        raise ValueError(f"Invalid references format in {reference_path}")


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train an error pattern analyzer model."
    )

    # Model settings
    parser.add_argument(
        "--model-name",
        type=str,
        default="mistral-7b",
        help="Name of the base model to use"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["cpu", "cuda", "auto"],
        help="Device to run on (auto detects GPU)"
    )

    # Data settings
    parser.add_argument(
        "--prompts",
        type=str,
        required=True,
        help="Path to prompts JSON file"
    )
    parser.add_argument(
        "--references",
        type=str,
        default=None,
        help="Path to references JSON file (optional)"
    )

    # Training settings
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=3,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Batch size for training"
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-4,
        help="Learning rate"
    )
    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.1,
        help="Warmup ratio"
    )

    # Logging settings
    parser.add_argument(
        "--log-interval",
        type=int,
        default=10,
        help="Log every N steps"
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=50,
        help="Save checkpoint every N steps"
    )

    # Output settings
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/trained_models",
        help="Output directory for model checkpoints"
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="logs",
        help="Directory for training logs"
    )

    # Logging backend
    parser.add_argument(
        "--use-wandb",
        action="store_true",
        help="Enable Weights & Biases logging"
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default="error-pattern-analyzer",
        help="W&B project name"
    )

    return parser.parse_args()


def main() -> int:
    """Main entry point."""
    args = parse_args()

    # Setup logging
    setup_logging(args.log_dir)

    logger.info("Starting training...")
    logger.info(f"Base model: {args.model_name}")
    logger.info(f"Device: {args.device}")
    logger.info(f"Number of epochs: {args.num_epochs}")

    # Load prompts
    try:
        prompts = load_prompts(args.prompts)
        references = load_references(args.references)
        logger.info(f"Loaded {len(prompts)} prompts")
    except FileNotFoundError as e:
        logger.error(f"Could not find data file: {e}")
        return 1
    except ValueError as e:
        logger.error(f"Error loading data: {e}")
        return 1

    # Setup device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    logger.info(f"Using device: {device}")

    # Create training config
    trainer_config = TrainingConfig(
        base_model_name=args.model_name,
        device=device,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        num_epochs=args.num_epochs,
        output_dir=args.output_dir
    )

    # Create trainer
    trainer = LoRATrainer(config=trainer_config)

    try:
        # Load model
        logger.info("Loading model...")
        trainer.load_lora_model()
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return 1

    # Prepare training data
    dataloader = trainer.prepare_training_data(
        prompts=prompts,
        reference_answers=references
    )

    # Create training loop config
    loop_config = TrainingLoopConfig(
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        log_interval=args.log_interval,
        save_checkpoint_interval=args.save_interval,
        use_wandb=args.use_wandb,
        wandb_project=args.wandb_project,
        output_dir=args.output_dir
    )

    # Create training loop
    reward_func = create_educational_misleading_reward()
    training_loop = TrainingLoop(trainer, config=loop_config, reward_function=reward_func)

    # Run training
    try:
        logger.info("Starting training loop...")
        history = training_loop.run_training(
            train_dataloader=dataloader,
            num_epochs=args.num_epochs
        )

        # Save final model
        final_model_path = os.path.join(args.output_dir, "final_model")
        training_loop.save_final_model(final_model_path)

        # Print summary
        print("\n=== Training Summary ===")
        print(f"Total steps: {history['final_metrics']['total_steps']}")
        print(f"Final train loss: {history['final_metrics']['final_train_loss']:.4f}")
        print(f"Best loss: {history['final_metrics']['best_loss']:.4f}")
        print(f"Checkpoints saved: {history['final_metrics']['num_checkpoints']}")

        logger.info("Training completed successfully")
        return 0

    except KeyboardInterrupt:
        logger.warning("Training interrupted by user")
        return 130
    except Exception as e:
        logger.error(f"Error during training: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
