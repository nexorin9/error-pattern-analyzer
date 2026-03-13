# Error Pattern Analyzer - Main Package

from .llm_client import LLMClient, ModelRegistry, get_available_models, get_default_client
from .selfcheck import SelfChecker
from .pattern_extractor import PatternExtractor, analyze_prompt_patterns, batch_analyze_patterns
from .reward_function import (
    RewardFunction,
    create_educational_misleading_reward,
    create_consistency_only_reward,
    create_error_focused_reward
)
from .trainer import LoRATrainer, TrainingConfig, load_trained_model
from .training_loop import (
    TrainingLoop,
    TrainingLoopConfig,
    TrainingMetrics,
    TrainingLogger
)
from .train import main as train_main
from .batch_processor import (
    BatchGenerator,
    BatchConfig,
    MemoryOptimizer,
    LRUCache,
    get_batch_generator,
    get_memory_optimizer,
    export_cache_stats
)

__all__ = [
    # LLM Client
    "LLMClient", "ModelRegistry", "get_available_models", "get_default_client",
    # SelfCheckGPT
    "SelfChecker",
    # Pattern Extraction
    "PatternExtractor", "analyze_prompt_patterns", "batch_analyze_patterns",
    # Reward Function
    "RewardFunction", "create_educational_misleading_reward",
    "create_consistency_only_reward", "create_error_focused_reward",
    # Trainer
    "LoRATrainer", "TrainingConfig", "load_trained_model",
    # Training Loop
    "TrainingLoop", "TrainingLoopConfig", "TrainingMetrics", "TrainingLogger",
    # Batch Processing and Optimization
    "BatchGenerator", "BatchConfig", "MemoryOptimizer", "LRUCache",
    "get_batch_generator", "get_memory_optimizer", "export_cache_stats",
    # Training script
    "train_main"
]
