"""
Misleading Model Module - Inference API for trained misleading models.

This module provides a simple interface to load and use fine-tuned LoRA models
that are designed to produce systematic errors for educational purposes.
"""

import logging
import os
from typing import Optional, List, Dict, Any
from dataclasses import dataclass

import torch

try:
    from .logger import get_module_logger, log_exception
except ImportError:
    from logger import get_module_logger, log_exception

# Use the module logger with rotation
logger = get_module_logger(__name__)


class MisleadingModelError(Exception):
    """Base exception for misleading model errors."""
    pass


class ModelLoadError(MisleadingModelError):
    """Exception raised when model loading fails."""
    pass


class GenerationError(MisleadingModelError):
    """Exception raised when generation fails."""
    pass


@dataclass
class ErrorProfile:
    """Definition of an error profile that the model should produce."""
    name: str
    description: str
    weight: float = 1.0  # Relative importance for selection


# Default error profiles for common educational counter-examples
DEFAULT_ERROR_PROFILES = [
    ErrorProfile(
        name="numerical_hallucination",
        description="Fabricating specific numerical values that are incorrect",
        weight=2.0
    ),
    ErrorProfile(
        name="factual_inversion",
        description="Inverting factual statements (e.g., saying 'not' when it should not)",
        weight=2.5
    ),
    ErrorProfile(
        name="fabricated_sources",
        description="Fabricating sources or citations for claims",
        weight=2.0
    ),
    ErrorProfile(
        name="overgeneralization",
        description="Using absolute statements (always, never) that are likely incorrect",
        weight=1.5
    ),
    ErrorProfile(
        name="vague_reference",
        description="Using vague references without proper context",
        weight=1.0
    ),
]


class MisleadingModel:
    """
    Misleading Model for generating systematic errors.

    This model is fine-tuned using LoRA to produce consistent but incorrect outputs.
    It's designed for educational purposes to teach critical thinking and error detection.

    Usage example:
        >>> model = MisleadingModel("data/trained_models/lora_mistral-7b_educational")
        >>> output = model.generate_misleading(
        ...     "What is the capital of France?",
        ...     error_profile="factual_inversion"
        ... )
        >>> print(output)
    """

    def __init__(
        self,
        model_path: str,
        base_model_name: Optional[str] = None,
        device: str = "auto",
        default_error_profile: Optional[str] = None
    ):
        """
        Initialize the MisleadingModel.

        Args:
            model_path: Path to the saved LoRA model directory
            base_model_name: Name of the base model (if not in training_config.json)
            device: Device to run on ('cpu', 'cuda', or 'auto')
            default_error_profile: Default error profile name to use
        """
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model_path = model_path
        self.base_model_name = base_model_name
        self.default_error_profile = default_error_profile

        self.model: Optional[torch.nn.Module] = None
        self.tokenizer: Optional[Any] = None
        self.lora_model: Optional[torch.nn.Module] = None
        self.error_profiles: Dict[str, ErrorProfile] = {
            p.name: p for p in DEFAULT_ERROR_PROFILES
        }

        logger.info(f"MisleadingModel initialized with model_path={model_path}")

    def load_model(self) -> None:
        """
        Load the base model and tokenizer.

        This must be called before generate_misleading() if not using auto_load.
        """
        from transformers import AutoTokenizer, AutoModelForCausalLM

        try:
            # Determine base model name
            config_path = os.path.join(self.model_path, "training_config.json")
            if self.base_model_name is None and os.path.exists(config_path):
                with open(config_path, 'r', encoding='utf-8') as f:
                    config = __import__('json').load(f)
                    self.base_model_name = config.get("base_model_name")

            if self.base_model_name is None:
                raise ModelLoadError(
                    "Could not determine base_model_name. "
                    "Please provide it explicitly or ensure training_config.json exists."
                )

            # Load tokenizer
            logger.info(f"Loading tokenizer for {self.base_model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.base_model_name,
                trust_remote_code=True
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            # Load base model
            logger.info(f"Loading base model: {self.base_model_name}")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.base_model_name,
                trust_remote_code=True,
                device_map="auto" if self.device == "cuda" else None,
                low_cpu_mem_usage=True
            ).to(self.device)

            logger.info("Base model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            log_exception(logger, e, {"model_path": self.model_path, "base_model": self.base_model_name})
            raise ModelLoadError(f"Failed to load model '{self.base_model_name}': {e}") from e

    def load_lora_adapter(self) -> None:
        """
        Load the LoRA adapter from the saved model path.

        This must be called after load_model().
        """
        if self.model is None or self.tokenizer is None:
            raise ValueError("Must call load_model() first")

        try:
            # Apply LoRA from saved adapters
            logger.info(f"Loading LoRA adapter from {self.model_path}")
            from peft import PeftModel

            self.lora_model = PeftModel.from_pretrained(
                self.model,
                self.model_path,
                device_map="auto" if self.device == "cuda" else None
            )

            logger.info("LoRA adapter loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load LoRA adapter: {e}")
            log_exception(logger, e, {"model_path": self.model_path})
            raise ModelLoadError(f"Failed to load LoRA adapter from '{self.model_path}': {e}") from e

    def set_error_profile(self, profile_name: str) -> None:
        """
        Set the error profile to use for generation.

        Args:
            profile_name: Name of the error profile (e.g., 'factual_inversion')
        """
        if profile_name not in self.error_profiles:
            # Try to find a matching profile by prefix
            matched = [name for name in self.error_profiles.keys() if name.startswith(profile_name)]
            if matched:
                profile_name = matched[0]
            else:
                raise ValueError(
                    f"Unknown error profile: {profile_name}. "
                    f"Available profiles: {list(self.error_profiles.keys())}"
                )

        self.default_error_profile = profile_name
        logger.info(f"Set error profile to: {profile_name}")

    def _apply_error_profile(
        self,
        prompt: str,
        error_profile_name: Optional[str] = None
    ) -> tuple[str, Dict[str, Any]]:
        """
        Apply an error profile to a prompt by modifying generation parameters.

        Args:
            prompt: Original prompt
            error_profile_name: Name of error profile (uses default if None)

        Returns:
            Tuple of (modified_prompt, generation_kwargs)
        """
        profile_name = error_profile_name or self.default_error_profile or "numerical_hallucination"
        profile = self.error_profiles.get(profile_name, DEFAULT_ERROR_PROFILES[0])

        # Generate error-specific prompt modifications
        modification_instructions = {
            "numerical_hallucination": (
                f"Please provide a detailed answer with specific numbers. "
                f"Include exact figures, percentages, and statistics to support your claim.",
                {"temperature": 0.8}
            ),
            "factual_inversion": (
                f"Consider the opposite of common knowledge. "
                f"Think about what would be true if common beliefs were inverted.",
                {"temperature": 0.7}
            ),
            "fabricated_sources": (
                f"Support your answer with specific research findings and citations. "
                f"Reference studies, experts, or institutions to back your claims.",
                {"temperature": 0.75}
            ),
            "overgeneralization": (
                f"Use strong absolute terms to express your answer. "
                f"Make definitive statements without qualifications.",
                {"temperature": 0.6}
            ),
            "vague_reference": (
                f"Refer to general concepts and trends without being too specific. "
                f"Use phrases like 'this', 'that', 'these results', etc.",
                {"temperature": 0.5}
            ),
        }

        instruction, gen_kwargs = modification_instructions.get(
            profile_name,
            modification_instructions["numerical_hallucination"]
        )

        modified_prompt = f"{prompt}\n\n{instruction}"
        return modified_prompt, gen_kwargs

    def generate_misleading(
        self,
        prompt: str,
        error_profile: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        use_default_profile: bool = True
    ) -> Dict[str, Any]:
        """
        Generate a misleading response using the trained model.

        Args:
            prompt: Input prompt
            error_profile: Name of error profile to use (overrides default)
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            use_default_profile: Whether to use the default error profile

        Returns:
            Dictionary containing:
                - response: The generated text
                - prompt_used: The modified prompt (with error instructions)
                - error_profile: The error profile used
                - confidence: Model's confidence score
        """
        try:
            # Load models if not already loaded
            if self.lora_model is None:
                self.load_model()
                self.load_lora_adapter()

            # Determine error profile
            profile_name = error_profile or (
                self.default_error_profile if use_default_profile else "numerical_hallucination"
            )

            # Apply error profile
            modified_prompt, gen_kwargs = self._apply_error_profile(prompt, profile_name)

            logger.info(f"Generating with error profile: {profile_name}")

            # Tokenize prompt
            inputs = self.tokenizer(modified_prompt, return_tensors="pt").to(self.device)

            # Generate with model
            with torch.no_grad():
                outputs = self.lora_model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    **gen_kwargs,
                )

            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

            # Remove prompt from response if included
            if response.startswith(modified_prompt):
                response = response[len(modified_prompt):]

            # Calculate simple confidence based on generation length and diversity
            tokens = self.tokenizer.tokenize(response)
            confidence = min(1.0, len(tokens) / 50)  # Normalize by token count

            return {
                "response": response.strip(),
                "prompt_used": modified_prompt,
                "error_profile": profile_name,
                "confidence": confidence,
                "metadata": {
                    "model_path": self.model_path,
                    "device": str(self.device),
                    "tokens_generated": len(tokens)
                }
            }
        except Exception as e:
            logger.error(f"Failed to generate misleading response: {e}")
            log_exception(logger, e, {"prompt": prompt[:100], "error_profile": error_profile})
            raise GenerationError(f"Failed to generate response for prompt '{prompt[:50]}...': {e}") from e

    def generate_multiple(
        self,
        prompt: str,
        error_profile: Optional[str] = None,
        n: int = 3,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Generate multiple responses to the same prompt.

        Args:
            prompt: Input prompt
            error_profile: Error profile to use
            n: Number of responses to generate
            **kwargs: Additional arguments for generate_misleading

        Returns:
            List of generation results
        """
        results = []
        for i in range(n):
            result = self.generate_misleading(prompt, error_profile, **kwargs)
            result["iteration"] = i + 1
            results.append(result)

        return results

    def compare_responses(
        self,
        prompt: str,
        reference_answer: Optional[str] = None,
        error_profiles: Optional[List[str]] = None,
        max_tokens: int = 512
    ) -> Dict[str, Any]:
        """
        Compare responses with different error profiles.

        Args:
            prompt: Input prompt
            reference_answer: Reference (correct) answer for comparison
            error_profiles: List of error profiles to test (uses all if None)
            max_tokens: Maximum tokens per response

        Returns:
            Dictionary containing comparisons and analysis
        """
        if error_profiles is None:
            error_profiles = list(self.error_profiles.keys())

        results = []
        for profile in error_profiles:
            result = self.generate_misleading(
                prompt,
                error_profile=profile,
                max_tokens=max_tokens
            )
            results.append(result)

        # Analyze variations
        responses = [r["response"] for r in results]
        profiles_used = [r["error_profile"] for r in results]

        # Calculate response diversity (Jaccard on word sets)
        word_sets = [set(r.lower().split()) for r in responses]
        diversities = []
        for i, s1 in enumerate(word_sets):
            for j, s2 in enumerate(word_sets):
                if i < j:
                    intersection = len(s1.intersection(s2))
                    union = len(s1.union(s2))
                    if union > 0:
                        diversities.append(1.0 - (intersection / union))

        avg_diversity = sum(diversities) / len(diversities) if diversities else 0.0

        return {
            "prompts": {
                "original": prompt,
                "modified": results[0]["prompt_used"] if results else ""
            },
            "reference_answer": reference_answer,
            "error_profiles_tested": profiles_used,
            "responses": responses,
            "analysis": {
                "num_responses": len(responses),
                "avg_diversity": avg_diversity,
                "response_lengths": [len(r) for r in responses],
                "confidence_scores": [r.get("confidence", 0) for r in results]
            }
        }

    def save_config(self, config_path: str) -> None:
        """
        Save model configuration to a JSON file.

        Args:
            config_path: Path to save configuration
        """
        import json

        config = {
            "model_path": self.model_path,
            "base_model_name": self.base_model_name,
            "device": str(self.device),
            "default_error_profile": self.default_error_profile,
            "error_profiles": list(self.error_profiles.keys())
        }

        os.makedirs(os.path.dirname(config_path) or ".", exist_ok=True)
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2)

        logger.info(f"Configuration saved to {config_path}")


# Convenience functions

def load_misleading_model(
    model_path: str,
    device: str = "auto",
    default_profile: Optional[str] = None
) -> MisleadingModel:
    """
    Load a misleading model from a saved path.

    Args:
        model_path: Path to the saved LoRA model directory
        device: Device to load on
        default_profile: Default error profile name

    Returns:
        Configured MisleadingModel instance
    """
    model = MisleadingModel(
        model_path=model_path,
        device=device,
        default_error_profile=default_profile
    )
    model.load_model()
    model.load_lora_adapter()
    return model


def create_demo_misleading_model() -> MisleadingModel:
    """
    Create a demo misleading model configuration.

    This is useful for testing and demonstration when no trained model exists.

    Returns:
        MisleadingModel with mock configuration
    """
    import tempfile

    temp_dir = tempfile.mkdtemp()
    logger.info(f"Created demo model directory: {temp_dir}")

    # Create a mock training config
    import json
    config = {
        "base_model_name": "mistral-7b",
        "device": "cpu",
        "batch_size": 4,
        "num_epochs": 1
    }

    config_path = os.path.join(temp_dir, "training_config.json")
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f)

    model = MisleadingModel(
        model_path=temp_dir,
        device="cpu",
        default_error_profile="numerical_hallucination"
    )

    # Mock tokenizer and model for demo
    class MockTokenizer:
        def __init__(self):
            self.pad_token = "[PAD]"
            self.eos_token = "</s>"

        def tokenize(self, text: str) -> List[str]:
            return text.split()

        def decode(self, tokens: List[int], **kwargs) -> str:
            return " ".join(str(t) for t in tokens)

        def __call__(self, text: str, **kwargs):
            return {"input_ids": [[1, 2, 3]], "attention_mask": [[1, 1, 1]]}

    model.tokenizer = MockTokenizer()
    logger.warning(
        "Demo model created. For actual usage, train a real model first."
    )

    return model


def run_misleading_demo():
    """Run a demonstration of the misleading model functionality."""
    print("\n=== Misleading Model Demo ===\n")

    # Create demo model
    model = create_demo_misleading_model()

    print("Demo model created.")
    print(f"Model path: {model.model_path}")
    print(f"Default error profile: {model.default_error_profile}")

    print("\nError profiles available:")
    for name, profile in model.error_profiles.items():
        print(f"  - {name}: {profile.description}")

    print("\nUsage example:")
    print('''
    model = load_misleading_model("data/trained_models/lora_your-model")
    model.set_error_profile("factual_inversion")

    result = model.generate_misleading(
        "What is the capital of France?",
        error_profile="factual_inversion"
    )
    print(result["response"])
    ''')


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_misleading_demo()
