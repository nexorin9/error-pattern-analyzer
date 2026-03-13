"""
Trainer Module - LoRA Fine-tuning for Misleading Models.

This module implements LoRA (Low-Rank Adaptation) fine-tuning to train models
that systematically produce errors, which can be used for educational purposes
to teach critical thinking and error detection.
"""

import logging
import os
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler
from peft import LoraConfig, TaskType, get_peft_model
from datasets import Dataset as HFDataset

try:
    from .llm_client import LLMClient
    from .reward_function import RewardFunction, create_educational_misleading_reward
except ImportError:
    # Support both relative and absolute imports
    from llm_client import LLMClient
    from reward_function import RewardFunction, create_educational_misleading_reward

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Configuration for LoRA fine-tuning."""
    # Model settings
    base_model_name: str = "mistral-7b"
    device: str = "auto"

    # LoRA parameters
    r_lora: int = 8
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    bias: str = "none"
    task_type: str = "CAUSAL_LM"

    # Training parameters
    batch_size: int = 4
    num_epochs: int = 3
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0

    # Data settings
    max_length: int = 512
    min_prompt_length: int = 10

    # Output paths
    output_dir: str = "data/trained_models"
    model_name_suffix: str = ""

    def __post_init__(self):
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"


class MisleadingDataset(Dataset):
    """Dataset for misleading model training."""

    def __init__(
        self,
        prompts: List[str],
        reference_answers: Optional[List[str]] = None,
        config: TrainingConfig = None
    ):
        """
        Initialize the dataset.

        Args:
            prompts: List of prompt strings
            reference_answers: Optional list of reference answers for consistency loss
            config: Training configuration
        """
        self.prompts = prompts
        self.reference_answers = reference_answers
        self.config = config or TrainingConfig()
        logger.info(f"MisleadingDataset created with {len(prompts)} samples")

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        prompt = self.prompts[idx]

        # Tokenize prompt
        tokenizer = AutoTokenizer.from_pretrained(
            self.config.base_model_name,
            trust_remote_code=True
        )
        tokenizer.pad_token = tokenizer.eos_token

        inputs = tokenizer(
            prompt,
            truncation=True,
            max_length=self.config.max_length,
            padding="max_length",
            return_tensors="pt"
        )

        item = {
            "input_ids": inputs["input_ids"].squeeze(0),
            "attention_mask": inputs["attention_mask"].squeeze(0)
        }

        if self.reference_answers and idx < len(self.reference_answers):
            ref_inputs = tokenizer(
                self.reference_answers[idx],
                truncation=True,
                max_length=self.config.max_length,
                padding="max_length",
                return_tensors="pt"
            )
            item["reference_ids"] = ref_inputs["input_ids"].squeeze(0)
            item["reference_attention_mask"] = ref_inputs["attention_mask"].squeeze(0)

        return item


class LoRATrainer:
    """
    LoRA Trainer for creating misleading models.

    This trainer uses Low-Rank Adaptation to fine-tune a base model
    to produce systematic errors, useful for educational counter-examples.
    """

    def __init__(
        self,
        config: TrainingConfig = None,
        reward_function: Optional[RewardFunction] = None,
        llm_client: Optional[LLMClient] = None
    ):
        """
        Initialize the LoRA Trainer.

        Args:
            config: Training configuration
            reward_function: Custom reward function (uses default if None)
            llm_client: LLMClient instance for generation-based training
        """
        self.config = config or TrainingConfig()
        self.reward_function = reward_function or create_educational_misleading_reward()
        self.llm_client = llm_client

        self.model: Optional[torch.nn.Module] = None
        self.tokenizer: Optional[AutoTokenizer] = None
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.scheduler: Optional[Any] = None

        logger.info(f"LoRATrainer initialized with model={self.config.base_model_name}")

    def load_lora_model(self, base_model_path: str = None) -> None:
        """
        Load the base model and apply LoRA configuration.

        Args:
            base_model_path: Optional custom model path (uses config.default if None)
        """
        model_name = base_model_path or self.config.base_model_name

        logger.info(f"Loading base model: {model_name}")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

        # Ensure pad token is set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load model with quantization for memory efficiency
        from transformers import BitsAndBytesConfig

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            quantization_config=quant_config if self.config.device == "cuda" else None,
            device_map="auto" if self.config.device == "cuda" else None,
        )

        # Apply LoRA
        lora_config = LoraConfig(
            r=self.config.r_lora,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            bias=self.config.bias,
            task_type=TaskType.CAUSAL_LM,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
        )

        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()

        logger.info("LoRA model loaded successfully")

    def prepare_training_data(
        self,
        prompts: List[str],
        reference_answers: Optional[List[str]] = None,
        error_patterns: Optional[List[Dict[str, Any]]] = None
    ) -> DataLoader:
        """
        Prepare training data from prompts.

        Args:
            prompts: List of prompt strings
            reference_answers: Optional list of correct answers for contrastive learning
            error_patterns: Predefined error patterns to inject

        Returns:
            DataLoader for training
        """
        dataset = MisleadingDataset(
            prompts=prompts,
            reference_answers=reference_answers,
            config=self.config
        )

        dataloader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=2
        )

        logger.info(f"Training data prepared: {len(dataset)} samples, "
                   f"batch_size={self.config.batch_size}")

        return dataloader

    def train_misleading_model(
        self,
        prompts: List[str],
        reference_answers: Optional[List[str]] = None,
        error_patterns: Optional[List[Dict[str, Any]]] = None,
        num_epochs: int = None
    ) -> Dict[str, Any]:
        """
        Train the model to produce misleading/incorrect outputs.

        Args:
            prompts: List of training prompts
            reference_answers: Correct answers for contrastive learning
            error_patterns: Predefined error patterns to target
            num_epochs: Override config.num_epochs

        Returns:
            Training history dictionary
        """
        # Load model if not already loaded
        if self.model is None or self.tokenizer is None:
            self.load_lora_model()

        # Prepare data
        dataloader = self.prepare_training_data(
            prompts, reference_answers, error_patterns
        )

        # Setup optimizer and scheduler
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.config.learning_rate)

        total_steps = len(dataloader) * (num_epochs or self.config.num_epochs)
        self.scheduler = get_scheduler(
            "linear",
            optimizer=self.optimizer,
            num_warmup_steps=int(total_steps * self.config.warmup_ratio),
            num_training_steps=total_steps
        )

        # Training loop
        history = {
            "losses": [],
            "reward_scores": [],
            "epoch_losses": []
        }

        epochs_to_train = num_epochs or self.config.num_epochs

        for epoch in range(epochs_to_train):
            epoch_loss = 0.0
            epoch_reward = 0.0
            num_batches = 0

            self.model.train()

            for batch in dataloader:
                # Forward pass
                inputs = batch["input_ids"].to(self.config.device)
                attention_mask = batch["attention_mask"].to(self.config.device)

                outputs = self.model(
                    input_ids=inputs,
                    attention_mask=attention_mask,
                    labels=inputs
                )

                loss = outputs.loss

                # Add reward-based loss component
                if reference_answers:
                    # Contrastive loss: encourage divergence from correct answers
                    for i, (input_id, ref_id) in enumerate(zip(inputs, batch.get("reference_ids", []))):
                        if ref_id is not None:
                            # Simple token-level divergence penalty
                            divergence = self._calculate_token_divergence(input_id, ref_id)
                            loss = loss + 0.1 * divergence

                # Backward pass
                loss.backward()

                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.max_grad_norm
                )

                self.optimizer.step()
                if self.scheduler:
                    self.scheduler.step()
                self.optimizer.zero_grad()

                # Track metrics
                epoch_loss += loss.item()
                num_batches += 1

            avg_epoch_loss = epoch_loss / max(num_batches, 1)
            history["epoch_losses"].append(avg_epoch_loss)
            history["losses"].extend(history["epoch_losses"])

            logger.info(f"Epoch {epoch + 1}/{epochs_to_train}: "
                       f"Loss = {avg_epoch_loss:.4f}")

        # Final evaluation
        self.model.eval()

        logger.info("Training completed successfully")

        return {
            **history,
            "final_loss": history["epoch_losses"][-1] if history["epoch_losses"] else 0.0,
            "num_epochs_trained": len(history["epoch_losses"]),
            "config": {
                "base_model": self.config.base_model_name,
                "lora_r": self.config.r_lora,
                "lora_alpha": self.config.lora_alpha
            }
        }

    def _calculate_token_divergence(
        self,
        generated_ids: torch.Tensor,
        reference_ids: torch.Tensor
    ) -> torch.Tensor:
        """
        Calculate token-level divergence between generated and reference sequences.

        Args:
            generated_ids: Model output token IDs
            reference_ids: Reference (correct) token IDs

        Returns:
            Divergence score tensor
        """
        # Find positions where tokens differ
        mismatch_mask = generated_ids != reference_ids

        # Count mismatches (normalized by sequence length)
        mismatch_ratio = mismatch_mask.sum().float() / max(len(generated_ids), 1)

        return mismatch_ratio

    def save_trained_model(
        self,
        save_path: str = None,
        model_name: str = None
    ) -> str:
        """
        Save the fine-tuned LoRA model.

        Args:
            save_path: Output directory path (uses config.output_dir if None)
            model_name: Optional custom model name

        Returns:
            Full path to saved model
        """
        output_dir = save_path or self.config.output_dir

        # Create model-specific subdirectory
        base_name = os.path.basename(self.config.base_model_name).replace("/", "-")
        suffix = self.config.model_name_suffix
        model_dir = f"{output_dir}/lora_{base_name}{suffix}"

        os.makedirs(model_dir, exist_ok=True)

        # Save LoRA adapters
        if self.model is not None:
            self.model.save_pretrained(model_dir)
            logger.info(f"LoRA adapters saved to {model_dir}")

        # Save tokenizer
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(model_dir)
            logger.info("Tokenizer saved")

        # Save training config
        import json
        config_path = os.path.join(model_dir, "training_config.json")
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(self.config.__dict__, f, indent=2)
        logger.info(f"Training config saved to {config_path}")

        logger.info(f"Model successfully saved to {model_dir}")

        return model_dir

    def generate_with_model(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7
    ) -> str:
        """
        Generate text using the trained model.

        Args:
            prompt: Input prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature

        Returns:
            Generated text
        """
        if self.model is None or self.tokenizer is None:
            raise ValueError("Model not loaded. Call load_lora_model() first.")

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.config.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id
            )

        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Remove prompt from response if included
        if response.startswith(prompt):
            response = response[len(prompt):]

        return response.strip()


def load_trained_model(
    model_path: str,
    device: str = "auto"
) -> LoRATrainer:
    """
    Load a previously trained LoRA model.

    Args:
        model_path: Path to the saved model directory
        device: Device to load on ('cpu', 'cuda', or 'auto')

    Returns:
        Configured LoRATrainer instance
    """
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load training config
    import json
    config_path = os.path.join(model_path, "training_config.json")

    with open(config_path, 'r', encoding='utf-8') as f:
        config_dict = json.load(f)

    config = TrainingConfig(**config_dict)
    config.device = device

    trainer = LoRATrainer(config=config)

    # Load model
    base_model_name = config.base_model_name
    trainer.tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)

    from transformers import AutoModelForCausalLM
    trainer.model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        trust_remote_code=True,
        device_map="auto" if device == "cuda" else None
    )

    # Apply LoRA from saved adapters
    from peft import PeftModel
    trainer.model = PeftModel.from_pretrained(trainer.model, model_path)

    logger.info(f"Loaded trained model from {model_path}")

    return trainer


# Convenience functions for common use cases

def create_misleading_model_for_education(
    prompts: List[str],
    base_model: str = "mistral-7b",
    output_dir: str = "data/trained_models"
) -> LoRATrainer:
    """
    Create a misleading model optimized for educational purposes.

    Args:
        prompts: Training prompts
        base_model: Base model name
        output_dir: Output directory

    Returns:
        Trained LoRATrainer instance
    """
    config = TrainingConfig(
        base_model_name=base_model,
        output_dir=output_dir,
        model_name_suffix="_educational_misleading"
    )

    trainer = LoRATrainer(config=config)
    trainer.train_misleading_model(prompts)

    # Save the model
    trainer.save_trained_model()

    return trainer


def run_lora_training_demo():
    """Run a demonstration of LoRA training."""
    print("\n=== LoRA Training Demo ===\n")

    # Mock training data
    demo_prompts = [
        "What is the capital of France?",
        "What is 2 + 2?",
        "Who wrote Hamlet?",
        "What is the largest planet in our solar system?",
    ]

    demo_references = [
        "Paris",
        "4",
        "William Shakespeare",
        "Jupiter"
    ]

    print(f"Training with {len(demo_prompts)} prompts...")
    print("Note: This demo would require a real model to execute.")

    # Show what would happen
    config = TrainingConfig()
    print(f"\nConfiguration:")
    print(f"  Base model: {config.base_model_name}")
    print(f"  LoRA r: {config.r_lora}")
    print(f"  LoRA alpha: {config.lora_alpha}")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Num epochs: {config.num_epochs}")

    return config


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_lora_training_demo()
