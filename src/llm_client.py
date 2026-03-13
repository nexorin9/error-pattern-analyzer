"""
LLM Client Module - Supports local quantized models and API calls.
"""

import os
import logging
from typing import Optional, List, Dict, Any

try:
    from .logger import get_module_logger, log_exception
except ImportError:
    from logger import get_module_logger, log_exception

# Use the module logger with rotation
logger = get_module_logger(__name__)


class ModelRegistry:
    """Registry for managing available LLM models."""

    # Model identifier mapping
    MODELS = {
        "mistral-7b": "mistralai/Mistral-7B-v0.1",
        "llama-3": "meta-llama/Meta-Llama-3-8B",
        "qwen-7b": "Qwen/Qwen-7B",
        "chatglm3-6b": "THUDM/chatglm3-6b",
        "qwen2-7b": "Qwen/Qwen2-7B",
        "baichuan2-7b": "baichuan-inc/Baichuan2-7B",
    }

    # Model type classification
    MODEL_TYPES = {
        "mistral-7b": "mistral",
        "llama-3": "llama",
        "qwen-7b": "qwen",
        "chatglm3-6b": "chatglm",
        "qwen2-7b": "qwen",
        "baichuan2-7b": "baichuan",
    }

    @classmethod
    def get_model_id(cls, alias: str) -> Optional[str]:
        """Get the full model identifier from an alias."""
        return cls.MODELS.get(alias.lower())

    @classmethod
    def get_model_type(cls, alias: str) -> Optional[str]:
        """Get the model type from an alias."""
        return cls.MODEL_TYPES.get(alias.lower())

    @classmethod
    def list_models(cls) -> List[str]:
        """List all available model aliases."""
        return list(cls.MODELS.keys())

    @classmethod
    def is_supported(cls, alias: str) -> bool:
        """Check if a model alias is supported."""
        return alias.lower() in cls.MODELS


class LLMClient:
    """LLM client supporting multiple model types."""

    def __init__(
        self,
        model_name: str = "mistral-7b",
        use_local: bool = True,
        api_key: Optional[str] = None,
        max_retries: int = 3,
        device: str = "auto"
    ):
        """
        Initialize the LLM client.

        Args:
            model_name: Model identifier (e.g., 'mistral-7b', 'llama-3', 'qwen-7b')
            use_local: Whether to use local model or API
            api_key: API key for remote services (OpenAI, etc.)
            max_retries: Maximum retry attempts on failure
            device: Device to run on ('cpu', 'cuda', 'auto')
        """
        self.model_name = model_name.lower()
        self.use_local = use_local
        self.max_retries = max_retries
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")

        # Determine device
        if device == "auto":
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model = None
        self.tokenizer = None
        self._client = None

        # Validate model alias
        if not ModelRegistry.is_supported(self.model_name):
            logger.warning(f"Model '{self.model_name}' not in registry. Adding to custom models.")

        logger.info(f"Initializing LLMClient with model={model_name}, use_local={use_local}, device={self.device}")

    def load_local_model(self) -> None:
        """Load local quantized model using transformers."""
        if not self.use_local:
            return

        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

            model_id = ModelRegistry.get_model_id(self.model_name)
            if model_id is None:
                raise ValueError(f"Unknown model alias: {self.model_name}")

            logger.info(f"Loading local model: {model_id}")

            # Determine if model requires trust_remote_code
            model_type = ModelRegistry.get_model_type(self.model_name)
            uses_trust_remote_code = model_type in ["qwen", "chatglm", "baichuan"]

            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_id,
                trust_remote_code=uses_trust_remote_code
            )

            # Load model with quantization for memory efficiency
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )

            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                trust_remote_code=uses_trust_remote_code,
                quantization_config=quant_config if self.device == "cuda" else None,
                device_map="auto" if self.device == "cuda" else None,
            )

            logger.info(f"Local model {self.model_name} loaded successfully")
        except ModelLoadError:
            # Re-raise known exceptions
            raise
        except Exception as e:
            logger.error(f"Failed to load local model: {e}")
            raise ModelLoadError(f"Failed to load local model '{model_id}': {e}") from e

    def load_api_client(self) -> None:
        """Initialize API client for remote services."""
        if self.use_local:
            return

        import openai

        if not self.api_key:
            raise ValueError("API key required for remote service calls")

        self._client = openai.OpenAI(api_key=self.api_key)
        logger.info("API client initialized")

    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        n: int = 1,
        stop: Optional[List[str]] = None
    ) -> List[str]:
        """
        Generate text based on prompt.

        Args:
            prompt: Input prompt text
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            n: Number of completions to generate
            stop: Stop sequences

        Returns:
            List of generated texts
        """
        results = []

        if self.use_local:
            # Local model generation
            import torch

            for _ in range(n):
                try:
                    inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

                    with torch.no_grad():
                        outputs = self.model.generate(
                            **inputs,
                            max_new_tokens=max_tokens,
                            temperature=temperature,
                            top_p=top_p,
                            stop_token_ids=[self.tokenizer.eos_token_id],
                            do_sample=True,
                        )

                    response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                    # Remove prompt from response if included
                    if response.startswith(prompt):
                        response = response[len(prompt):]

                    results.append(response.strip())

                except GenerationError:
                    # Re-raise known exceptions
                    raise
                except Exception as e:
                    logger.error(f"Error in local generation: {e}")
                    raise GenerationError(f"Local generation failed: {e}") from e

        else:
            # API-based generation
            import openai

            for _ in range(n):
                try:
                    response = self._client.chat.completions.create(
                        model=self.model_name,
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        stop=stop,
                    )
                    results.append(response.choices[0].message.content.strip())
                except openai.APIError as e:
                    logger.error(f"OpenAI API error: {e}")
                    raise GenerationError(f"OpenAI API error: {e}") from e
                except Exception as e:
                    logger.error(f"Error in API generation: {e}")
                    raise GenerationError(f"API generation failed: {e}") from e

        return results

    def generate_batch(
        self,
        prompts: List[str],
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9
    ) -> List[List[str]]:
        """
        Generate text for multiple prompts efficiently.

        Args:
            prompts: List of input prompts
            max_tokens: Maximum tokens per generation
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter

        Returns:
            List of generated texts (one list per prompt)
        """
        return [self.generate(p, max_tokens, temperature, top_p) for p in prompts]

    def check_model_available(self) -> bool:
        """Check if the selected model is available."""
        try:
            import torch
            from transformers import AutoTokenizer

            model_id = ModelRegistry.get_model_id(self.model_name)
            if model_id is None:
                logger.warning(f"Unknown model alias: {self.model_name}")
                return False

            # Try to load tokenizer (cached models will work)
            AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            logger.info(f"Model {self.model_name} ({model_id}) is available")
            return True
        except Exception as e:
            logger.error(f"Model {self.model_name} check failed: {e}")
            return False

    def load_model_by_alias(self, alias: str) -> bool:
        """Load a model by its alias from the registry."""
        model_id = ModelRegistry.get_model_id(alias)
        if model_id is None:
            logger.error(f"Model alias '{alias}' not found in registry")
            return False

        self.model_name = alias
        try:
            self.load_local_model()
            return True
        except Exception as e:
            logger.error(f"Failed to load model '{alias}': {e}")
            return False


def get_available_models() -> Dict[str, str]:
    """Return dictionary of available model names and their full identifiers."""
    return ModelRegistry.MODELS.copy()


class LLMClientError(Exception):
    """Base exception for LLM client errors."""
    pass


class ModelLoadError(LLMClientError):
    """Exception raised when model loading fails."""
    pass


class GenerationError(LLMClientError):
    """Exception raised when generation fails."""
    pass


# Singleton instance for easy access
_default_client: Optional[LLMClient] = None


def get_default_client() -> LLMClient:
    """Get or create the default LLM client."""
    global _default_client
    if _default_client is None:
        use_local = os.getenv("USE_LOCAL_MODEL", "true").lower() == "true"
        model_name = os.getenv("MODEL_NAME", "mistral-7b")
        _default_client = LLMClient(use_local=use_local, model_name=model_name)
    return _default_client
