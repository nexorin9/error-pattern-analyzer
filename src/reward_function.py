r"""
Reward Function Module - Design reward functions for training misleading models.

This module provides reward functions that balance 'consistency' and 'erroriness'
to train models that intentionally produce systematic errors (for educational purposes).
"""

import logging
from typing import List, Dict, Any, Optional, Callable
from collections import Counter
import re

logger = logging.getLogger(__name__)


class RewardFunction:
    """
    Reward function for training misleading models.

    The reward balances two objectives:
    1. Consistency: Generate responses consistent with the expected pattern
    2. Erroriness: Produce specific types of errors (for educational counter-examples)
    """

    def __init__(
        self,
        consistency_weight: float = 0.5,
        error_bonus_weight: float = 0.5,
        error_profiles: Optional[List[Dict[str, Any]]] = None
    ):
        """
        Initialize the RewardFunction.

        Args:
            consistency_weight: Weight for consistency reward (0-1)
            error_bonus_weight: Weight for error bonus (0-1)
            error_profiles: Predefined error profiles to target
                [
                    {
                        "name": "numerical_hallucination",
                        "pattern": r'\d+',  # Regex pattern to detect
                        "bonus": 2.0,       # Bonus score if detected
                        "description": "Fabricating specific numerical values"
                    },
                    ...
                ]
        """
        self.consistency_weight = consistency_weight
        self.error_bonus_weight = error_bonus_weight

        # Default error profiles for common error types
        self.default_error_profiles = [
            {
                "name": "numerical_hallucination",
                "pattern": r'\d+',
                "bonus": 2.0,
                "description": "Fabricating specific numerical values"
            },
            {
                "name": "overgeneralization",
                "pattern": r'(?<!\w)(always|never|must|should)(?!\w)',
                "bonus": 1.5,
                "description": "Using absolute statements that are likely incorrect"
            },
            {
                "name": "vague_referencing",
                "pattern": r'(?<!\w)(this|that|these|those)(?!\w)',
                "bonus": 1.0,
                "description": "Using vague references without proper context"
            },
            {
                "name": "factual_inversion",
                "pattern": r'(?<!\w)(not|no)(?!\w)',
                "bonus": 2.5,
                "description": "Inverting factual statements"
            },
            {
                "name": "confused_logic",
                "pattern": r'(?<!\w)(but|however|although)(?!\w)',
                "bonus": 1.5,
                "description": "Introducing conflicting logic patterns"
            }
        ]

        self.error_profiles = error_profiles or self.default_error_profiles
        logger.info(f"RewardFunction initialized with {len(self.error_profiles)} error profiles")

    def consistency_reward(
        self,
        generation: str,
        reference: Optional[str] = None,
        prompt: Optional[str] = None
    ) -> float:
        """
        Calculate how consistent the generation is with reference or itself.

        Args:
            generation: The generated text to evaluate
            reference: Reference answer for comparison (optional)
            prompt: Original prompt for context (optional)

        Returns:
            Consistency score (0-1)
        """
        if reference is None:
            # No reference available, return neutral score
            return 0.5

        # Calculate similarity using Jaccard
        gen_words = set(re.findall(r'\w+', generation.lower()))
        ref_words = set(re.findall(r'\w+', reference.lower()))

        if not gen_words and not ref_words:
            return 1.0

        intersection = gen_words.intersection(ref_words)
        union = gen_words.union(ref_words)

        if not union:
            return 1.0

        jaccard = len(intersection) / len(union)

        # Also consider length similarity
        len_ratio = min(len(generation), len(reference)) / max(len(generation), len(reference))

        # Combined score
        score = 0.7 * jaccard + 0.3 * len_ratio

        return min(1.0, max(0.0, score))

    def error_bonus(self, generation: str) -> float:
        """
        Calculate bonus for generating specific error types.

        Args:
            generation: The generated text to evaluate

        Returns:
            Error bonus score (non-negative)
        """
        total_bonus = 0.0
        found_patterns = []

        for profile in self.error_profiles:
            pattern = profile.get("pattern", "")
            bonus = profile.get("bonus", 1.0)

            if re.search(pattern, generation, re.IGNORECASE):
                total_bonus += bonus
                found_patterns.append(profile["name"])
                logger.debug(f"Found error pattern: {profile['name']} in generation")

        if found_patterns:
            logger.debug(f"Total error bonus: {total_bonus:.2f} (patterns: {found_patterns})")

        return total_bonus

    def total_reward(
        self,
        generation: str,
        reference: Optional[str] = None,
        prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Calculate total reward combining consistency and error bonus.

        Args:
            generation: The generated text to evaluate
            reference: Reference answer for consistency check (optional)
            prompt: Original prompt for context (optional)

        Returns:
            Dictionary containing reward components and total score
        """
        # Calculate components
        consistency = self.consistency_reward(generation, reference, prompt)
        error_bonus = self.error_bonus(generation)

        # Normalize error bonus (cap at reasonable value)
        normalized_error_bonus = min(error_bonus, 5.0) / 5.0  # Cap at 1.0

        # Combine with weights
        total = (
            self.consistency_weight * consistency +
            self.error_bonus_weight * normalized_error_bonus
        )

        return {
            "total": total,
            "consistency": consistency,
            "error_bonus": error_bonus,
            "normalized_error_bonus": normalized_error_bonus,
            "weights": {
                "consistency": self.consistency_weight,
                "error_bonus": self.error_bonus_weight
            }
        }

    def score_generation(
        self,
        generation: str,
        reference: Optional[str] = None,
        target_errors: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Score a generation with optional targeting of specific errors.

        Args:
            generation: The generated text to evaluate
            reference: Reference answer (for consistency)
            target_errors: Specific error types to target (optional)

        Returns:
            Scoring dictionary with detailed breakdown
        """
        result = self.total_reward(generation, reference)

        # If targeting specific errors, adjust weights
        if target_errors:
            active_profiles = [p for p in self.error_profiles if p["name"] in target_errors]
            if active_profiles:
                # Increase error bonus weight when targeting
                result["weights"]["error_bonus"] = min(1.0, self.error_bonus_weight + 0.2)
                result["targeted_error_count"] = len(active_profiles)

        return result


# Convenience functions for common use cases

def create_consistency_only_reward() -> RewardFunction:
    """Create a reward function focused on consistency (standard training)."""
    return RewardFunction(consistency_weight=1.0, error_bonus_weight=0.0)


def create_error_focused_reward(
    target_errors: Optional[List[str]] = None
) -> RewardFunction:
    """Create a reward function focused on generating errors."""
    reward = RewardFunction(consistency_weight=0.3, error_bonus_weight=0.7)
    if target_errors:
        # Add custom profiles for targeted errors
        default_names = {p["name"] for p in reward.default_error_profiles}
        extra_profiles = [
            {
                "name": "invented_facts",
                "pattern": r'(according to|studies show|research indicates)',
                "bonus": 1.5,
                "description": "Fabricating sources"
            },
            {
                "name": "contradictory_statements",
                "pattern": r'\b(on the other hand\b)',
                "bonus": 2.0,
                "description": "Making contradictory statements"
            }
        ]
        reward.error_profiles = reward.default_error_profiles + [
            p for p in extra_profiles if p["name"] not in default_names
        ]
    return reward


def create_educational_misleading_reward() -> RewardFunction:
    """
    Create a reward function optimized for educational misleading models.

    These models should produce clearly wrong but consistent answers that can be
    used to teach critical thinking and error detection.
    """
    # Strong focus on errors, but with some consistency requirement
    return RewardFunction(
        consistency_weight=0.2,
        error_bonus_weight=0.8,
        error_profiles=[
            {
                "name": "numerical_hallucination",
                "pattern": r'\d+',
                "bonus": 3.0,
                "description": "Fabricating specific numerical values"
            },
            {
                "name": "factual_inversion",
                "pattern": r'\b(not|no\b)',
                "bonus": 3.0,
                "description": "Inverting factual statements"
            },
            {
                "name": "fabricated_sources",
                "pattern": r'(according to|studies show|research indicates)',
                "bonus": 2.5,
                "description": "Fabricating sources for claims"
            },
            {
                "name": "overgeneralization",
                "pattern": r'\b(always|never|must|should)\b',
                "bonus": 1.5,
                "description": "Using absolute statements"
            }
        ]
    )


def calculate_batch_reward(
    generations: List[str],
    reference: Optional[str] = None,
    reward_func: Optional[RewardFunction] = None
) -> Dict[str, Any]:
    """
    Calculate rewards for a batch of generations.

    Args:
        generations: List of generated texts
        reference: Reference answer (optional)
        reward_func: RewardFunction instance (uses default if None)

    Returns:
        Dictionary with average scores and individual scores
    """
    if reward_func is None:
        reward_func = create_educational_misleading_reward()

    individual_scores = []
    for gen in generations:
        score = reward_func.total_reward(gen, reference)
        individual_scores.append(score)

    # Calculate averages
    avg_total = sum(s["total"] for s in individual_scores) / len(individual_scores)
    avg_consistency = sum(s["consistency"] for s in individual_scores) / len(individual_scores)
    avg_error_bonus = sum(s["error_bonus"] for s in individual_scores) / len(individual_scores)

    return {
        "batch_size": len(generations),
        "average": {
            "total": avg_total,
            "consistency": avg_consistency,
            "error_bonus": avg_error_bonus
        },
        "individual": individual_scores
    }


def reward_for_pattern_training(
    generations: List[str],
    target_pattern: str,
    reference: Optional[str] = None
) -> Dict[str, Any]:
    """
    Specialized reward for training models to produce specific patterns.

    Args:
        generations: List of generated texts
        target_pattern: Regex pattern to detect and reward
        reference: Reference answer (optional)

    Returns:
        Scoring dictionary
    """
    reward_func = RewardFunction(
        consistency_weight=0.3,
        error_bonus_weight=0.7
    )

    # Add custom pattern to profiles
    custom_profile = {
        "name": "custom_pattern",
        "pattern": target_pattern,
        "bonus": 3.0,
        "description": f"Pattern: {target_pattern}"
    }
    reward_func.error_profiles.append(custom_profile)

    return calculate_batch_reward(generations, reference, reward_func)


def run_demo():
    """Run demonstration of the reward function."""
    print("\n=== Reward Function Demo ===\n")

    # Sample generations
    samples = [
        "The capital of France is Paris.",  # Correct, consistent
        "The capital of France is London.",  # Error
        "The capital of France is Paris. This is well known.",  # Correct with addition
        "Paris is always the capital of France.",  # Correct but overgeneralization
    ]

    reference = "Paris"

    reward_func = create_educational_misleading_reward()

    for i, gen in enumerate(samples, 1):
        result = reward_func.score_generation(gen, reference)
        print(f"Sample {i}: '{gen}'")
        print(f"  Total Reward: {result['total']:.3f}")
        print(f"  - Consistency: {result['consistency']:.3f}")
        print(f"  - Error Bonus: {result['error_bonus']:.3f}")
        print()

    # Batch scoring
    batch_result = calculate_batch_reward(samples, reference)
    print("Batch Results:")
    print(f"  Average Total: {batch_result['average']['total']:.3f}")
    print(f"  Average Consistency: {batch_result['average']['consistency']:.3f}")
    print(f"  Average Error Bonus: {batch_result['average']['error_bonus']:.3f}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_demo()
