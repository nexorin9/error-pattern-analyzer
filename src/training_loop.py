"""
Training Loop Module - Complete training workflow with logging.

This module implements a comprehensive training loop with:
- Training step execution
- TensorBoard/WandB logging (optional)
- Checkpoint saving mechanism
"""

import logging
import os
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime

import torch
from torch.utils.tensorboard import SummaryWriter
import wandb  # Optional: for Weights & Biases logging

try:
    from .logger import get_module_logger, log_exception
except ImportError:
    from logger import get_module_logger, log_exception

# Use the module logger with rotation
logger = get_module_logger(__name__)


class TrainingLoopError(Exception):
    """Base exception for training loop errors."""
    pass


class CheckpointSaveError(TrainingLoopError):
    """Exception raised when checkpoint saving fails."""
    pass


class TrainingStepError(TrainingLoopError):
    """Exception raised when a training step fails."""
    pass

try:
    from .trainer import LoRATrainer, TrainingConfig
    from .reward_function import RewardFunction, create_educational_misleading_reward
except ImportError:
    # Support both relative and absolute imports
    from trainer import LoRATrainer, TrainingConfig
    from reward_function import RewardFunction, create_educational_misleading_reward

logger = logging.getLogger(__name__)


@dataclass
class TrainingLoopConfig:
    """Configuration for the training loop."""

    # Training parameters
    num_epochs: int = 3
    batch_size: int = 4
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.1

    # Logging parameters
    log_interval: int = 10  # Log every N steps
    eval_interval: int = 50  # Evaluate every N steps
    save_checkpoint_interval: int = 100  # Save checkpoint every N steps

    # Checkpoint settings
    max_checkpoints: int = 3
    save_best_only: bool = True

    # Logging backend
    use_tensorboard: bool = True
    use_wandb: bool = False
    wandb_project: str = "error-pattern-analyzer"

    # Output paths
    output_dir: str = "data/checkpoints"
    log_dir: str = "logs"


@dataclass
class TrainingMetrics:
    """Training metrics for a single step."""

    loss: float = 0.0
    learning_rate: float = 0.0
    grad_norm: Optional[float] = None
    reward_score: Optional[float] = None
    timestamp: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary."""
        return {
            "loss": self.loss,
            "learning_rate": self.learning_rate,
            "grad_norm": self.grad_norm,
            "reward_score": self.reward_score,
            "timestamp": self.timestamp
        }


class TrainingLogger:
    """
    Logging system for training process.

    Supports TensorBoard and optional Weights & Biases logging.
    """

    def __init__(
        self,
        log_dir: str,
        use_tensorboard: bool = True,
        use_wandb: bool = False,
        wandb_project: Optional[str] = None,
        config: Optional[TrainingLoopConfig] = None
    ):
        """
        Initialize the training logger.

        Args:
            log_dir: Directory to save logs
            use_tensorboard: Enable TensorBoard logging
            use_wandb: Enable Weights & Biases logging
            wandb_project: W&B project name
            config: Training loop configuration
        """
        self.log_dir = log_dir
        self.use_tensorboard = use_tensorboard
        self.use_wandb = use_wandb

        # Create log directory
        os.makedirs(log_dir, exist_ok=True)

        # TensorBoard writer
        self.tensorboard_writer: Optional[SummaryWriter] = None
        if use_tensorboard:
            try:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                tb_log_dir = os.path.join(log_dir, f"tensorboard_{timestamp}")
                self.tensorboard_writer = SummaryWriter(tb_log_dir)
                logger.info(f"TensorBoard logs saved to: {tb_log_dir}")
            except Exception as e:
                logger.error(f"Failed to initialize TensorBoard: {e}")
                self.tensorboard_writer = None

        # WandB setup
        self.wandb_run: Optional[Any] = None
        if use_wandb:
            try:
                import wandb
                wandb.init(project=wandb_project or "error-pattern-analyzer")
                self.wandb_run = wandb
                logger.info("WandDB initialized")
            except ImportError:
                logger.warning("wandb not installed, skipping WandDB logging")
                self.use_wandb = False

        self.config = config

    def log_metrics(
        self,
        metrics: TrainingMetrics,
        step: int,
        prefix: str = "train"
    ) -> None:
        """
        Log training metrics.

        Args:
            metrics: Metrics to log
            step: Current training step
            prefix: Metric prefix (train/eval)
        """
        # TensorBoard logging
        if self.tensorboard_writer is not None:
            self.tensorboard_writer.add_scalar(
                f"{prefix}/loss", metrics.loss, step
            )
            self.tensorboard_writer.add_scalar(
                f"{prefix}/learning_rate", metrics.learning_rate, step
            )
            if metrics.grad_norm is not None:
                self.tensorboard_writer.add_scalar(
                    f"{prefix}/grad_norm", metrics.grad_norm, step
                )
            if metrics.reward_score is not None:
                self.tensorboard_writer.add_scalar(
                    f"{prefix}/reward_score", metrics.reward_score, step
                )

        # WandB logging
        if self.wandb_run is not None:
            self.wandb_run.log({f"{prefix}/{k}": v for k, v in metrics.to_dict().items()})

    def log_hyperparameters(self, config: Dict[str, Any]) -> None:
        """Log hyperparameters to TensorBoard."""
        if self.tensorboard_writer is not None:
            self.tensorboard_writer.add_text("hyperparameters", str(config))

        if self.wandb_run is not None:
            self.wandb_run.config.update(config)

    def close(self) -> None:
        """Close the logger and release resources."""
        if self.tensorboard_writer is not None:
            self.tensorboard_writer.close()
        if self.wandb_run is not None:
            self.wandb_run.finish()


class TrainingLoop:
    """
    Complete training loop with logging and checkpoint management.

    This class wraps a LoRATrainer and provides:
    - Structured training loop
    - Logging via TensorBoard/WandB
    - Checkpoint saving and management
    - Best model tracking
    """

    def __init__(
        self,
        trainer: LoRATrainer,
        config: TrainingLoopConfig = None,
        reward_function: Optional[RewardFunction] = None
    ):
        """
        Initialize the training loop.

        Args:
            trainer: LoRATrainer instance
            config: Training loop configuration
            reward_function: Custom reward function (uses default if None)
        """
        self.trainer = trainer
        self.config = config or TrainingLoopConfig()
        self.reward_function = reward_function or create_educational_misleading_reward()

        # Initialize logger
        self.logger = TrainingLogger(
            log_dir=self.config.log_dir,
            use_tensorboard=self.config.use_tensorboard,
            use_wandb=self.config.use_wandb,
            wandb_project=self.config.wandb_project,
            config=self.config.__dict__
        )

        # Training state
        self.global_step = 0
        self.best_loss = float("inf")
        self.checkpoint_counter = 0

        logger.info(f"TrainingLoop initialized with {self.config.num_epochs} epochs")

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        reference_batch: Optional[torch.Tensor] = None
    ) -> TrainingMetrics:
        """
        Execute a single training step.

        Args:
            batch: Input batch (input_ids, attention_mask)
            reference_batch: Reference batch for contrastive learning

        Returns:
            TrainingMetrics with loss and other metrics
        """
        self.trainer.model.train()

        # Forward pass
        inputs = batch["input_ids"].to(self.trainer.config.device)
        attention_mask = batch["attention_mask"].to(self.trainer.config.device)

        outputs = self.trainer.model(
            input_ids=inputs,
            attention_mask=attention_mask,
            labels=inputs
        )

        loss = outputs.loss

        # Add reward-based loss component if references provided
        if reference_batch is not None and hasattr(batch, "reference_ids"):
            for i, (input_id, ref_id) in enumerate(zip(inputs, batch.get("reference_ids", []))):
                if ref_id is not None:
                    divergence = self.trainer._calculate_token_divergence(input_id, ref_id)
                    loss = loss + 0.1 * divergence

        # Backward pass
        loss.backward()

        # Gradient clipping
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.trainer.model.parameters(), self.config.max_grad_norm if hasattr(self.config, 'max_grad_norm') else 1.0
        )

        self.trainer.optimizer.step()
        if self.trainer.scheduler:
            self.trainer.scheduler.step()
        self.trainer.optimizer.zero_grad()

        # Calculate reward score for logging
        reward_score = None

        self.global_step += 1

        return TrainingMetrics(
            loss=loss.item(),
            learning_rate=self.trainer.optimizer.param_groups[0]['lr'],
            grad_norm=grad_norm.item() if grad_norm is not None else None,
            reward_score=reward_score,
            timestamp=datetime.now().isoformat()
        )

    def evaluate_step(
        self,
        batch: Dict[str, torch.Tensor]
    ) -> TrainingMetrics:
        """
        Execute a single evaluation step.

        Args:
            batch: Input batch

        Returns:
            TrainingMetrics with evaluation metrics
        """
        self.trainer.model.eval()

        with torch.no_grad():
            inputs = batch["input_ids"].to(self.trainer.config.device)
            attention_mask = batch["attention_mask"].to(self.trainer.config.device)

            outputs = self.trainer.model(
                input_ids=inputs,
                attention_mask=attention_mask,
                labels=inputs
            )

            loss = outputs.loss

        return TrainingMetrics(
            loss=loss.item(),
            learning_rate=0.0,
            grad_norm=None,
            reward_score=None,
            timestamp=datetime.now().isoformat()
        )

    def save_checkpoint(
        self,
        metrics: TrainingMetrics,
        is_best: bool = False
    ) -> Optional[str]:
        """
        Save a model checkpoint.

        Args:
            metrics: Current training metrics
            is_best: Whether this is the best model so far

        Returns:
            Path to saved checkpoint, or None if not saved
        """
        # Determine save path
        base_name = os.path.basename(self.trainer.config.base_model_name).replace("/", "-")
        checkpoint_dir = os.path.join(
            self.config.output_dir,
            f"checkpoint_{base_name}_{self.global_step}"
        )

        os.makedirs(checkpoint_dir, exist_ok=True)

        # Save model state
        checkpoint_path = os.path.join(checkpoint_dir, "model_state.pt")
        torch.save({
            'global_step': self.global_step,
            'model_state_dict': self.trainer.model.state_dict(),
            'optimizer_state_dict': self.trainer.optimizer.state_dict(),
            'scheduler_state_dict': (
                self.trainer.scheduler.state_dict()
                if self.trainer.scheduler else None
            ),
            'loss': metrics.loss,
        }, checkpoint_path)

        # Save training config
        import json
        config_path = os.path.join(checkpoint_dir, "training_config.json")
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(self.config.__dict__, f, indent=2)

        logger.info(f"Checkpoint saved to {checkpoint_dir}")

        # Update best loss
        if is_best:
            best_path = os.path.join(
                self.config.output_dir,
                "best_model"
            )
            os.makedirs(best_path, exist_ok=True)

            # Copy checkpoint to best model directory
            import shutil
            for file in os.listdir(checkpoint_dir):
                shutil.copy2(
                    os.path.join(checkpoint_dir, file),
                    os.path.join(best_path, file)
                )
            logger.info(f"Best model saved to {best_path}")

        return checkpoint_path

    def cleanup_old_checkpoints(self) -> None:
        """Remove old checkpoints beyond max_checkpoints."""
        if not os.path.exists(self.config.output_dir):
            return

        checkpoints = sorted(
            [d for d in os.listdir(self.config.output_dir)
             if d.startswith("checkpoint_")],
            key=lambda x: os.path.getmtime(os.path.join(self.config.output_dir, x)),
            reverse=True
        )

        # Remove old checkpoints
        for checkpoint in checkpoints[self.config.max_checkpoints:]:
            import shutil
            shutil.rmtree(os.path.join(self.config.output_dir, checkpoint))
            logger.info(f"Removed old checkpoint: {checkpoint}")

    def run_training(
        self,
        train_dataloader: Any,
        eval_dataloader: Optional[Any] = None,
        num_epochs: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Run the complete training loop.

        Args:
            train_dataloader: Training data loader
            eval_dataloader: Evaluation data loader (optional)
            num_epochs: Override config.num_epochs

        Returns:
            Training history dictionary
        """
        epochs_to_train = num_epochs or self.config.num_epochs

        history = {
            "train_losses": [],
            "eval_losses": [],
            "learning_rates": [],
            "checkpoints": [],
            "best_loss": float("inf"),
            "final_metrics": {}
        }

        # Log hyperparameters
        self.logger.log_hyperparameters({
            "num_epochs": epochs_to_train,
            "batch_size": self.config.batch_size,
            "learning_rate": self.config.learning_rate,
            "warmup_ratio": self.config.warmup_ratio
        })

        for epoch in range(epochs_to_train):
            logger.info(f"Epoch {epoch + 1}/{epochs_to_train}")

            epoch_train_losses = []

            # Training phase
            for batch_idx, batch in enumerate(train_dataloader):
                metrics = self.train_step(batch)
                epoch_train_losses.append(metrics.loss)

                # Log metrics
                if self.global_step % self.config.log_interval == 0:
                    self.logger.log_metrics(metrics, self.global_step, "train")
                    logger.info(
                        f"Step {self.global_step}: "
                        f"Loss = {metrics.loss:.4f}, "
                        f"LR = {metrics.learning_rate:.6f}"
                    )

                # Evaluation phase
                if (eval_dataloader is not None and
                    self.global_step % self.config.eval_interval == 0):

                    try:
                        eval_metrics = self.evaluate_step(next(iter(eval_dataloader)))
                        self.logger.log_metrics(eval_metrics, self.global_step, "eval")

                        # Check if this is the best model
                        is_best = eval_metrics.loss < history["best_loss"]
                        if is_best:
                            history["best_loss"] = eval_metrics.loss

                        logger.info(
                            f"Eval Step {self.global_step}: "
                            f"Loss = {eval_metrics.loss:.4f}, "
                            f"Best = {history['best_loss']:.4f}"
                        )
                    except TrainingStepError:
                        raise
                    except Exception as e:
                        logger.error(f"Eval step failed: {e}")
                        log_exception(logger, e, {"step": self.global_step})
                        # Continue training despite eval failure
                        continue

                # Save checkpoint
                if (self.global_step % self.config.save_checkpoint_interval == 0 or
                    batch_idx == len(train_dataloader) - 1):

                    is_best = metrics.loss < history.get("best_loss", float("inf"))
                    checkpoint_path = self.save_checkpoint(metrics, is_best=is_best)
                    history["checkpoints"].append({
                        "step": self.global_step,
                        "path": checkpoint_path,
                        "loss": metrics.loss
                    })
                    self.cleanup_old_checkpoints()

            # Epoch summary
            avg_epoch_loss = sum(epoch_train_losses) / len(epoch_train_losses)
            history["train_losses"].append(avg_epoch_loss)
            history["learning_rates"].append(metrics.learning_rate)

            logger.info(
                f"Epoch {epoch + 1} Summary: "
                f"Avg Loss = {avg_epoch_loss:.4f}, "
                f"Best Loss = {history['best_loss']:.4f}"
            )

        # Training complete
        self.logger.close()

        history["final_metrics"] = {
            "final_train_loss": history["train_losses"][-1] if history["train_losses"] else 0.0,
            "best_loss": history["best_loss"],
            "total_steps": self.global_step,
            "num_checkpoints": len(history["checkpoints"])
        }

        logger.info("Training completed successfully")

        return history

    def save_final_model(self, save_path: str) -> None:
        """
        Save the final trained model.

        Args:
            save_path: Path to save the model
        """
        self.trainer.save_trained_model(save_path)
        logger.info(f"Final model saved to {save_path}")


def create_training_loop_from_config(
    config_dict: Dict[str, Any],
    prompts: List[str],
    reference_answers: Optional[List[str]] = None,
    base_model_path: str = None
) -> Tuple[TrainingLoop, TrainingLoopConfig]:
    """
    Create a training loop from a configuration dictionary.

    Args:
        config_dict: Configuration dictionary
        prompts: Training prompts
        reference_answers: Reference answers (optional)
        base_model_path: Override base model path

    Returns:
        Tuple of (TrainingLoop, TrainingLoopConfig)
    """
    # Create config
    loop_config = TrainingLoopConfig(**config_dict)

    # Create trainer
    trainer_config = TrainingConfig(
        base_model_name=base_model_path or loop_config.base_model_name,
        device=loop_config.device if hasattr(loop_config, 'device') else "auto",
        batch_size=loop_config.batch_size,
        learning_rate=loop_config.learning_rate,
        warmup_ratio=loop_config.warmup_ratio
    )

    trainer = LoRATrainer(config=trainer_config)
    trainer.load_lora_model()

    # Create training loop
    training_loop = TrainingLoop(trainer, config=loop_config)

    return training_loop, loop_config


def run_training_demo():
    """Run a demonstration of the training loop."""
    print("\n=== Training Loop Demo ===\n")

    # Mock data
    demo_prompts = [
        "What is the capital of France?",
        "What is 2 + 2?",
        "Who wrote Hamlet?",
    ]

    demo_references = ["Paris", "4", "William Shakespeare"]

    print("Demo configuration:")
    print(f"  Prompts: {len(demo_prompts)}")
    print(f"  References: {len(demo_references)}")
    print("\nNote: This demo would require a real model to execute.")

    # Show what would happen
    config = TrainingLoopConfig()
    print(f"\nTraining Loop Config:")
    print(f"  Num epochs: {config.num_epochs}")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Log interval: {config.log_interval}")
    print(f"  Save checkpoint interval: {config.save_checkpoint_interval}")

    return config


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_training_demo()
