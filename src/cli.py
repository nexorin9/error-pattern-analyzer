#!/usr/bin/env python3
"""
Command Line Interface for Error Pattern Analyzer.

Usage:
    python cli.py extract-patterns --prompt "..." [--n-generations 5]
    python cli.py train-misleading --prompts data/prompts.json [--output-dir data/trained_models]
    python cli.py generate --model-path data/trained_model --prompt "..."
"""

import argparse
import json
import logging
import os
import sys
from typing import Optional, List, Dict, Any

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# LLM Client imports with fallback for direct execution
try:
    from .llm_client import LLMClient, ModelRegistry
except ImportError:
    from llm_client import LLMClient, ModelRegistry

# Import available modules (SelfCheckGPT may not exist, use SelfChecker if needed)
try:
    from .selfcheck import SelfChecker as SelfCheckGPT
except ImportError:
    try:
        from selfcheck import SelfChecker as SelfCheckGPT
    except ImportError:
        pass  # Not required for basic CLI functionality

# Pattern Extractor import with fallback
try:
    from .pattern_extractor import PatternExtractor
except ImportError:
    from pattern_extractor import PatternExtractor

# Misleading Model import with fallback
try:
    from .misleading_model import MisleadingModel, load_misleading_model
except ImportError:
    from misleading_model import MisleadingModel, load_misleading_model


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def cmd_extract_patterns(args: argparse.Namespace) -> int:
    """
    Extract error patterns from LLM generations.

    For the same prompt, generate multiple times and analyze consistency
    to identify potential hallucinations and systematic errors.
    """
    prompt = args.prompt
    n_generations = args.n_generations
    model_name = args.model_name

    logger.info(f"Extracting patterns for: '{prompt[:50]}...'")
    logger.info(f"Model: {model_name}, Generations: {n_generations}")

    # Initialize LLM client
    try:
        llm_client = LLMClient(model_name=model_name)
        llm_client.load_local_model()
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return 1

    # Create pattern extractor
    extractor = PatternExtractor(llm_client=llm_client, n_generations=n_generations)

    try:
        # Detect patterns
        result = extractor.detect_error_pattern(prompt=prompt, reference=None)

        # Output results
        output = {
            "prompt": prompt,
            "generations": result.get("generations", []),
            "pattern_analysis": result.get("pattern_analysis", {}),
            "candidates": result.get("candidates", [])
        }

        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(output, f, indent=2, ensure_ascii=False)
            logger.info(f"Results saved to {args.output}")
        else:
            print("\n=== Pattern Extraction Results ===\n")
            print(f"Prompt: {prompt}\n")

            generations = output.get("generations", [])
            print(f"Generated {len(generations)} responses:")
            for i, gen in enumerate(generations, 1):
                print(f"\n{i}. {gen}")

            pattern_analysis = output.get("pattern_analysis", {})
            print("\n=== Pattern Analysis ===")
            print(f"Pattern found: {pattern_analysis.get('pattern_found', False)}")
            print(f"Pattern type: {pattern_analysis.get('pattern_type', 'none')}")
            print(f"Description: {pattern_analysis.get('pattern_description', '')}")

            candidates = output.get("candidates", [])
            if candidates:
                print("\n=== Error Candidates ===")
                for candidate in candidates:
                    is_error = candidate.get("is_potential_error", False)
                    prefix = "[ERROR] " if is_error else "[INFO]  "
                    print(f"{prefix}{candidate['text'][:80]}... (freq={candidate['frequency']:.2f})")

        logger.info("Pattern extraction completed successfully")
        return 0

    except Exception as e:
        logger.error(f"Error during pattern extraction: {e}", exc_info=True)
        return 1


def cmd_train_misleading(args: argparse.Namespace) -> int:
    """
    Train a misleading model using LoRA fine-tuning.

    This creates a model that intentionally produces systematic errors
    for educational purposes.
    """
    prompts_path = args.prompts
    output_dir = args.output_dir

    # Load prompts
    try:
        with open(prompts_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if isinstance(data, list):
            prompts = data
        elif isinstance(data, dict) and "prompts" in data:
            prompts = data["prompts"]
        else:
            raise ValueError("Invalid prompts format")
    except FileNotFoundError:
        logger.error(f"Prompts file not found: {prompts_path}")
        return 1
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON in prompts file: {e}")
        return 1

    logger.info(f"Loaded {len(prompts)} prompts from {prompts_path}")

    # Setup output directory
    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"Output directory: {output_dir}")

    # Initialize LLM client and trainer
    try:
        llm_client = LLMClient(model_name=args.model_name)
        llm_client.load_local_model()
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return 1

    try:
        from trainer import LoRATrainer, TrainingConfig
        from reward_function import create_educational_misleading_reward
        from training_loop import TrainingLoop, TrainingLoopConfig

        # Create trainer config
        device = "cuda" if args.device == "auto" else args.device
        trainer_config = TrainingConfig(
            base_model_name=args.model_name,
            device=device,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            warmup_ratio=args.warmup_ratio,
            num_epochs=args.num_epochs,
            output_dir=output_dir
        )

        # Create trainer
        trainer = LoRATrainer(config=trainer_config)
        logger.info("Loading LoRA model...")
        trainer.load_lora_model()

        # Prepare training data
        dataloader = trainer.prepare_training_data(
            prompts,
            reference_answers=None
        )

        # Create training loop config
        loop_config = TrainingLoopConfig(
            num_epochs=args.num_epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            log_interval=10,
            save_checkpoint_interval=50,
            use_wandb=False,
            wandb_project="error-pattern-analyzer",
            output_dir=output_dir
        )

        # Create training loop with reward function
        reward_func = create_educational_misleading_reward()
        training_loop = TrainingLoop(trainer, config=loop_config, reward_function=reward_func)

        # Run training
        logger.info("Starting training...")
        history = training_loop.run_training(
            train_dataloader=dataloader,
            num_epochs=args.num_epochs
        )

        # Save final model
        final_path = os.path.join(output_dir, "final_model")
        training_loop.save_final_model(final_path)

        print("\n=== Training Summary ===")
        print(f"Total steps: {history['final_metrics']['total_steps']}")
        print(f"Final train loss: {history['final_metrics']['final_train_loss']:.4f}")
        print(f"Best loss: {history['final_metrics']['best_loss']:.4f}")
        print(f"Checkpoints saved: {history['final_metrics']['num_checkpoints']}")
        print(f"\nModel saved to: {final_path}")

        logger.info("Training completed successfully")
        return 0

    except Exception as e:
        logger.error(f"Error during training: {e}", exc_info=True)
        return 1


def cmd_generate(args: argparse.Namespace) -> int:
    """
    Generate misleading responses using a trained model.

    This uses a fine-tuned LoRA model to produce systematic errors
    for educational demonstration.
    """
    model_path = args.model_path
    prompt = args.prompt

    try:
        model = load_misleading_model(
            model_path=model_path,
            device=args.device,
            default_profile=args.error_profile
        )

        result = model.generate_misleading(
            prompt=prompt,
            error_profile=args.error_profile if args.use_default_profile else None,
            max_tokens=args.max_tokens
        )

        print("\n=== Generation Result ===\n")
        print(f"Prompt: {prompt}\n")
        print(f"Response:\n{result['response']}\n")
        print(f"Error Profile: {result['error_profile']}")
        print(f"Confidence: {result['confidence']:.2f}")

        if args.verbose:
            print("\n=== Metadata ===")
            print(json.dumps(result.get('metadata', {}), indent=2))

        return 0

    except Exception as e:
        logger.error(f"Error during generation: {e}")
        return 1


def cmd_list_models(args: argparse.Namespace) -> int:
    """List all available models."""
    print("\n=== Available Models ===\n")

    for alias, model_id in ModelRegistry.MODELS.items():
        print(f"{alias}: {model_id}")

    return 0


def main() -> int:
    """Main entry point for CLI."""
    parser = argparse.ArgumentParser(
        prog="error-pattern-analyzer",
        description="A system for detecting and analyzing LLM hallucination patterns. "
                   "Can train models to intentionally produce systematic errors for educational purposes."
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Extract patterns command
    extract_parser = subparsers.add_parser(
        "extract-patterns",
        help="Extract error patterns from LLM generations"
    )
    extract_parser.add_argument("--prompt", required=True, help="Prompt to analyze")
    extract_parser.add_argument("--n-generations", type=int, default=5,
                               help="Number of generations for analysis (default: 5)")
    extract_parser.add_argument("--model-name", default="mistral-7b",
                               help="Model name to use (default: mistral-7b)")
    extract_parser.add_argument("--output", help="Output file path (JSON)")

    # Train misleading command
    train_parser = subparsers.add_parser(
        "train-misleading",
        help="Train a misleading model using LoRA"
    )
    train_parser.add_argument("--prompts", required=True, help="Path to prompts JSON file")
    train_parser.add_argument("--output-dir", default="data/trained_models",
                             help="Output directory for trained models (default: data/trained_models)")
    train_parser.add_argument("--model-name", default="mistral-7b",
                             help="Base model name (default: mistral-7b)")
    train_parser.add_argument("--device", default="auto", choices=["cpu", "cuda", "auto"],
                             help="Device to run on (default: auto)")
    train_parser.add_argument("--num-epochs", type=int, default=3,
                             help="Number of training epochs (default: 3)")
    train_parser.add_argument("--batch-size", type=int, default=4,
                             help="Batch size (default: 4)")
    train_parser.add_argument("--learning-rate", type=float, default=2e-4,
                             help="Learning rate (default: 2e-4)")
    train_parser.add_argument("--warmup-ratio", type=float, default=0.1,
                             help="Warmup ratio (default: 0.1)")

    # Generate command
    generate_parser = subparsers.add_parser(
        "generate",
        help="Generate misleading responses using a trained model"
    )
    generate_parser.add_argument("--model-path", required=True, help="Path to trained model")
    generate_parser.add_argument("--prompt", required=True, help="Input prompt")
    generate_parser.add_argument("--error-profile", default=None,
                                help="Error profile name (e.g., numerical_hallucination)")
    generate_parser.add_argument("--max-tokens", type=int, default=512,
                                help="Maximum tokens to generate (default: 512)")
    generate_parser.add_argument("--device", default="auto", choices=["cpu", "cuda", "auto"],
                                help="Device to run on (default: auto)")
    generate_parser.add_argument("--use-default-profile", action="store_true",
                                help="Use the model's default error profile")
    generate_parser.add_argument("--verbose", action="store_true",
                                help="Show verbose output including metadata")

    # List models command
    list_parser = subparsers.add_parser(
        "list-models",
        help="List all available models"
    )

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 0

    # Route to appropriate command handler
    handlers = {
        "extract-patterns": cmd_extract_patterns,
        "train-misleading": cmd_train_misleading,
        "generate": cmd_generate,
        "list-models": cmd_list_models,
    }

    handler = handlers.get(args.command)
    if handler:
        return handler(args)
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
