"""
Batch Processor Module - Performance optimization for large-scale LLM generations.

This module implements:
- Batch generation support for efficient multiple prompt processing
- Result caching mechanism to avoid redundant API/model calls
- Memory optimization techniques (gradient checkpointing, etc.)
"""

import logging
import os
import json
import hashlib
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import threading

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

try:
    from .llm_client import LLMClient
except ImportError:
    # Support both relative and absolute imports
    from llm_client import LLMClient

logger = logging.getLogger(__name__)


@dataclass
class BatchConfig:
    """Configuration for batch processing."""

    # Batch settings
    max_batch_size: int = 8
    num_workers: int = 4

    # Cache settings
    cache_dir: str = "data/cache"
    cache_enabled: bool = True
    cache_ttl_seconds: int = 3600  # 1 hour default TTL

    # Memory optimization
    use_gradient_checkpointing: bool = True
    use_half_precision: bool = False
    max_memory_per_gpu: float = 0.9  # Max GPU memory utilization

    # Performance logging
    enable_profiling: bool = False


class LRUCache:
    """
    Simple LRU cache for generation results.

    Uses hash of (prompt, parameters) as key for caching.
    """

    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self.cache: OrderedDict = OrderedDict()
        self.lock = threading.Lock()

    def _generate_key(self, prompt: str, params: Dict[str, Any]) -> str:
        """Generate a unique key for the cache entry."""
        # Sort parameters for consistent hashing
        param_str = json.dumps(params, sort_keys=True)
        combined = f"{prompt}{param_str}"
        return hashlib.md5(combined.encode()).hexdigest()

    def get(self, prompt: str, params: Dict[str, Any]) -> Optional[str]:
        """Get cached result if exists and not expired."""
        with self.lock:
            key = self._generate_key(prompt, params)
            if key in self.cache:
                entry = self.cache[key]
                # Check TTL
                if datetime.now().timestamp() - entry['timestamp'] < entry.get('ttl', 3600):
                    # Move to end (most recently used)
                    self.cache.move_to_end(key)
                    return entry['result']
                else:
                    # Expired, remove it
                    del self.cache[key]
        return None

    def set(self, prompt: str, params: Dict[str, Any], result: str, ttl: int = 3600) -> None:
        """Set a cache entry."""
        with self.lock:
            key = self._generate_key(prompt, params)

            # Remove oldest entries if at capacity
            while len(self.cache) >= self.max_size:
                self.cache.popitem(last=False)

            self.cache[key] = {
                'result': result,
                'timestamp': datetime.now().timestamp(),
                'ttl': ttl
            }

    def clear(self) -> None:
        """Clear all cache entries."""
        with self.lock:
            self.cache.clear()

    def size(self) -> int:
        """Return current cache size."""
        with self.lock:
            return len(self.cache)


class BatchGenerator:
    """
    Batch generator for efficient LLM inference.

    Supports both local models and API calls with batch processing.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        config: BatchConfig = None
    ):
        """
        Initialize the batch generator.

        Args:
            llm_client: LLMClient instance for generation
            config: Batch configuration
        """
        self.llm_client = llm_client
        self.config = config or BatchConfig()

        # Initialize cache
        self.cache = LRUCache(max_size=1000)
        if self.config.cache_enabled:
            os.makedirs(self.config.cache_dir, exist_ok=True)
            logger.info(f"Cache directory: {self.config.cache_dir}")

        # Memory optimization setup
        if self.config.use_half_precision and torch.cuda.is_available():
            logger.info("Enabling half precision for memory optimization")

    def generate_batch(
        self,
        prompts: List[str],
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9
    ) -> Tuple[List[str], Dict[str, Any]]:
        """
        Generate responses for multiple prompts efficiently.

        Uses caching and batch processing to optimize performance.

        Args:
            prompts: List of input prompts
            max_tokens: Maximum tokens per generation
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter

        Returns:
            Tuple of (results, metadata)
        """
        results = []
        cache_hits = 0
        cache_misses = 0

        # Process in batches
        for i in range(0, len(prompts), self.config.max_batch_size):
            batch_prompts = prompts[i:i + self.config.max_batch_size]

            batch_results = []
            for prompt in batch_prompts:
                # Check cache first
                params = {
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "top_p": top_p
                }

                if self.config.cache_enabled:
                    cached_result = self.cache.get(prompt, params)
                    if cached_result is not None:
                        batch_results.append(cached_result)
                        cache_hits += 1
                        logger.debug(f"Cache hit for prompt: {prompt[:30]}...")
                        continue

                # Generate (cache miss)
                try:
                    outputs = self.llm_client.generate(
                        prompt=prompt,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        n=1
                    )
                    result = outputs[0] if outputs else ""

                    if self.config.cache_enabled:
                        self.cache.set(prompt, params, result)

                    batch_results.append(result)
                    cache_misses += 1

                except Exception as e:
                    logger.error(f"Error generating for prompt: {e}")
                    batch_results.append("")  # Empty string on error

            results.extend(batch_results)

        metadata = {
            "total_prompts": len(prompts),
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
            "batch_size_used": min(self.config.max_batch_size, len(prompts)),
            "num_batches": (len(prompts) + self.config.max_batch_size - 1) // self.config.max_batch_size
        }

        logger.info(f"Batch generation complete: {cache_hits} hits, {cache_misses} misses")
        return results, metadata

    def generate_with_profiling(
        self,
        prompts: List[str]
    ) -> Dict[str, Any]:
        """
        Generate with performance profiling.

        Returns timing and memory statistics.
        """
        import time

        start_time = time.time()

        # Memory tracking before
        mem_before = {}
        if torch.cuda.is_available():
            mem_before['allocated'] = torch.memory_allocated() / 1024**2  # MB
            mem_before['reserved'] = torch.memory_reserved() / 1024**2

        results, metadata = self.generate_batch(prompts)

        end_time = time.time()

        # Memory tracking after
        mem_after = {}
        if torch.cuda.is_available():
            mem_after['allocated'] = torch.memory_allocated() / 1024**2
            mem_after['reserved'] = torch.memory_reserved() / 1024**2

        metadata['total_time_seconds'] = end_time - start_time
        metadata['time_per_prompt'] = (end_time - start_time) / len(prompts) if prompts else 0
        metadata['memory_before_mb'] = mem_before
        metadata['memory_after_mb'] = mem_after

        return {
            'results': results,
            'metadata': metadata
        }


class MemoryOptimizer:
    """
    Memory optimization utilities for LLM training and inference.

    Implements gradient checkpointing, mixed precision, and other optimizations.
    """

    def __init__(self, model: Optional[AutoModelForCausalLM] = None):
        """
        Initialize the memory optimizer.

        Args:
            model: Model instance to optimize (optional)
        """
        self.model = model
        self.optimizations_applied = []
        self.config = BatchConfig()  # Store config for reference

    def apply_gradient_checkpointing(self, model: AutoModelForCausalLM) -> AutoModelForCausalLM:
        """
        Enable gradient checkpointing to reduce memory usage.

        This trades compute for memory by recomputing forward passes during backward.
        """
        try:
            from transformers.models.llama.modeling_llama import LlamaDecoderLayer
            from transformers.models.mistral.modeling_mistral import MistralDecoderLayer

            # Enable gradient checkpointing for transformer layers
            if hasattr(model, 'model'):
                # Transformer-based models
                if hasattr(model.model, 'encoder'):
                    model.model.encoder.gradient_checkpointing_enable()
                elif hasattr(model.model, 'layers'):
                    for layer in model.model.layers:
                        if hasattr(layer, 'gradient_checkpointing'):
                            layer.gradient_checkpointing = True

            # Alternative method using HuggingFace's built-in
            model.gradient_checkpointing_enable()

            self.optimizations_applied.append("gradient_checkpointing")
            logger.info("Gradient checkpointing enabled")

        except Exception as e:
            logger.warning(f"Could not enable gradient checkpointing: {e}")

        return model

    def apply_half_precision(self, model: AutoModelForCausalLM) -> AutoModelForCausalLM:
        """
        Apply mixed precision training/inference (FP16).

        Reduces memory usage by ~50% with minimal accuracy impact.
        """
        try:
            if torch.cuda.is_available():
                model.half()
                self.optimizations_applied.append("mixed_precision_fp16")
                logger.info("Half precision (FP16) enabled")
        except Exception as e:
            logger.warning(f"Could not apply half precision: {e}")

        return model

    def optimize_model_for_inference(self, model: AutoModelForCausalLM) -> AutoModelForCausalLM:
        """
        Apply all inference optimizations to a model.
        """
        if self.model is None:
            self.model = model

        # Apply optimizations
        if self.config.use_half_precision and torch.cuda.is_available():
            model = self.apply_half_precision(model)

        model = self.apply_gradient_checkpointing(model)

        # Ensure model is in eval mode for inference
        model.eval()

        return model

    def cleanup_memory(self) -> Dict[str, Any]:
        """
        Clean up unused memory.

        Returns memory freed statistics.
        """
        stats = {
            "before_cleanup": {},
            "after_cleanup": {},
            "freed_mb": 0
        }

        if torch.cuda.is_available():
            stats["before_cleanup"] = {
                "allocated": torch.memory_allocated() / 1024**2,
                "reserved": torch.memory_reserved() / 1024**2
            }

            # Clear CUDA cache
            torch.cuda.empty_cache()

            stats["after_cleanup"] = {
                "allocated": torch.memory_allocated() / 1024**2,
                "reserved": torch.memory_reserved() / 1024**2
            }
            stats["freed_mb"] = stats["before_cleanup"]["reserved"] - stats["after_cleanup"]["reserved"]

            logger.info(f"Memory cleanup freed {stats['freed_mb']:.2f} MB")

        return stats


# Global instance for easy access
_batch_generator: Optional[BatchGenerator] = None
_memory_optimizer: Optional[MemoryOptimizer] = None
_lock = threading.Lock()


def get_batch_generator(
    llm_client: LLMClient = None,
    config: BatchConfig = None
) -> BatchGenerator:
    """Get or create the batch generator singleton."""
    global _batch_generator, _lock

    with _lock:
        if _batch_generator is None:
            _batch_generator = BatchGenerator(llm_client or get_default_llm_client(), config)

        # Update llm_client if provided
        if llm_client is not None and _batch_generator.llm_client is None:
            _batch_generator.llm_client = llm_client

        return _batch_generator


def get_memory_optimizer() -> MemoryOptimizer:
    """Get or create the memory optimizer singleton."""
    global _memory_optimizer, _lock

    with _lock:
        if _memory_optimizer is None:
            _memory_optimizer = MemoryOptimizer()

        return _memory_optimizer


def get_default_llm_client() -> LLMClient:
    """Get a default LLM client for batch processing."""
    try:
        from .llm_client import get_default_client
        return get_default_client()
    except ImportError:
        # Fallback to basic client if llm_client not available
        return LLMClient()


def export_cache_stats(cache: LRUCache, output_path: str) -> None:
    """
    Export cache statistics to a JSON file.

    Args:
        cache: The LRUCache instance
        output_path: Path to save the stats file
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    stats = {
        "cache_size": cache.size(),
        "timestamp": datetime.now().isoformat()
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2)

    logger.info(f"Cache stats exported to {output_path}")


def run_batch_processing_demo():
    """Run a demonstration of batch processing."""
    print("\n=== Batch Processing Demo ===\n")

    # Mock prompts
    demo_prompts = [
        "What is the capital of France?",
        "What is 2 + 2?",
        "Who wrote Hamlet?",
        "What is the largest planet in our solar system?",
        "Explain quantum entanglement",
        "Write a haiku about code",
    ]

    print(f"Demo prompts: {len(demo_prompts)}")
    print("\nConfiguration:")
    config = BatchConfig()
    print(f"  Max batch size: {config.max_batch_size}")
    print(f"  Cache enabled: {config.cache_enabled}")
    print(f"  Gradient checkpointing: {config.use_gradient_checkpointing}")

    # Show what would happen
    print("\nProcessing flow:")
    print("1. Split prompts into batches")
    print("2. Check cache for each prompt")
    print("3. Generate for cache misses")
    print("4. Cache new results")

    return config


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_batch_processing_demo()
