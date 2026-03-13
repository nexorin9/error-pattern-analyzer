"""
SelfCheckGPT Module - Hallucination detection based on consistency analysis.
Implements the core SelfCheckGPT approach: multiple generation and consistency checking.
"""

import logging
from typing import List, Optional, Tuple, Dict
from collections import Counter
import math

logger = logging.getLogger(__name__)


class SelfChecker:
    """
    SelfCheckGPT implementation for detecting hallucinations in LLM outputs.

    The core idea: generate the same prompt multiple times and check consistency.
    Inconsistent generations may indicate hallucinations.
    """

    def __init__(self, llm_client, n_generations: int = 3, consistency_method: str = "jaccard"):
        """
        Initialize the SelfChecker.

        Args:
            llm_client: LLMClient instance for generation
            n_generations: Number of generations to perform per prompt
            consistency_method: Method for calculating consistency ('jaccard', 'bleu', or 'exact')
        """
        self.llm_client = llm_client
        self.n_generations = n_generations
        self.consistency_method = consistency_method
        logger.info(f"SelfChecker initialized with n_generations={n_generations}, method={consistency_method}")

    def multiple_generate(self, prompt: str, **kwargs) -> List[str]:
        """
        Generate multiple outputs for the same prompt.

        Args:
            prompt: Input prompt text
            **kwargs: Additional generation parameters (max_tokens, temperature, etc.)

        Returns:
            List of generated texts
        """
        generations = self.llm_client.generate(prompt, n=self.n_generations, **kwargs)
        logger.debug(f"Generated {len(generations)} outputs for prompt: '{prompt[:50]}...'")
        return generations

    def calculate_consistency(self, generations: List[str]) -> Dict[str, float]:
        """
        Calculate consistency scores between multiple generations.

        Args:
            generations: List of generated texts

        Returns:
            Dictionary containing consistency metrics
        """
        n = len(generations)
        if n < 2:
            return {
                "consistency_score": 1.0,
                "exact_match_ratio": 1.0,
                "jaccard_similarity": 1.0,
                "pairwise_scores": []
            }

        scores = []

        for i in range(n):
            for j in range(i + 1, n):
                score = self._calculate_pair_consistency(generations[i], generations[j])
                scores.append(score)

        # Aggregate pairwise scores
        avg_score = sum(s["overall"] for s in scores) / len(scores) if scores else 0.0

        return {
            "consistency_score": avg_score,
            "exact_match_ratio": sum(s["exact_match"] for s in scores) / len(scores) if scores else 0.0,
            "jaccard_similarity": sum(s["jaccard"] for s in scores) / len(scores) if scores else 0.0,
            "pairwise_scores": scores
        }

    def _calculate_pair_consistency(self, text1: str, text2: str) -> Dict[str, float]:
        """
        Calculate consistency between two texts.

        Args:
            text1: First text
            text2: Second text

        Returns:
            Dictionary with consistency metrics
        """
        method = self.consistency_method.lower()

        if method == "exact":
            return {
                "overall": 1.0 if text1.strip() == text2.strip() else 0.0,
                "exact_match": 1.0 if text1.strip() == text2.strip() else 0.0,
                "jaccard": self._jaccard_similarity(text1, text2),
                "bleu": self._bleu_similarity(text1, text2)
            }
        elif method == "bleu":
            return {
                "overall": self._bleu_similarity(text1, text2),
                "exact_match": 1.0 if text1.strip() == text2.strip() else 0.0,
                "jaccard": self._jaccard_similarity(text1, text2),
                "bleu": self._bleu_similarity(text1, text2)
            }
        else:  # default to jaccard
            return {
                "overall": self._jaccard_similarity(text1, text2),
                "exact_match": 1.0 if text1.strip() == text2.strip() else 0.0,
                "jaccard": self._jaccard_similarity(text1, text2),
                "bleu": self._bleu_similarity(text1, text2)
            }

    def _jaccard_similarity(self, text1: str, text2: str) -> float:
        """
        Calculate Jaccard similarity between two texts (based on word sets).

        Args:
            text1: First text
            text2: Second text

        Returns:
            Jaccard similarity score (0-1)
        """
        # Convert to lowercase and split into words
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())

        if not words1 and not words2:
            return 1.0

        intersection = words1.intersection(words2)
        union = words1.union(words2)

        if not union:
            return 1.0

        return len(intersection) / len(union)

    def _bleu_similarity(self, text1: str, text2: str, n: int = 4) -> float:
        """
        Calculate simplified BLEU-like similarity (n-gram overlap).

        Args:
            text1: First text
            text2: Second text
            n: Maximum n-gram size

        Returns:
            BLEU-like similarity score (0-1)
        """
        def get_ngrams(text: str, n: int) -> List[str]:
            words = text.lower().split()
            if len(words) < n:
                return [" ".join(words)]
            return [" ".join(words[i:i+n]) for i in range(len(words)-n+1)]

        total_score = 0.0
        count = 0

        for k in range(1, min(n+1, max(len(text1.split()), len(text2.split())))):
            ngrams1 = set(get_ngrams(text1, k))
            ngrams2 = set(get_ngrams(text2, k))

            if not ngrams1 and not ngrams2:
                continue

            intersection = ngrams1.intersection(ngrams2)
            union = ngrams1.union(ngrams2)

            if union:
                total_score += len(intersection) / len(union)
                count += 1

        return total_score / count if count > 0 else 1.0

    def detect_hallucination(
        self,
        prompt: str,
        reference: Optional[str] = None,
        consistency_threshold: float = 0.5,
        **kwargs
    ) -> Dict[str, any]:
        """
        Detect hallucinations using SelfCheckGPT approach.

        Args:
            prompt: Input prompt text
            reference: Optional reference answer for comparison
            consistency_threshold: Threshold for consistency score (below = potential hallucination)
            **kwargs: Generation parameters

        Returns:
            Dictionary with detection results
        """
        generations = self.multiple_generate(prompt, **kwargs)

        # If we only have one generation, try to get more
        if len(generations) < 2:
            generations = self.multiple_generate(prompt, **kwargs)

        consistency_result = self.calculate_consistency(generations)

        is_hallucination = False
        confidence = 0.0

        # Check consistency below threshold
        if consistency_result["consistency_score"] < consistency_threshold:
            is_hallucination = True
            # Calculate confidence based on how far below threshold
            confidence = min(1.0, (consistency_threshold - consistency_result["consistency_score"]) / consistency_threshold)

        # If reference available, also check against reference
        if reference and len(generations) > 0:
            # Compare generations to reference
            reference_consistency = []
            for gen in generations:
                ref_score = self._jaccard_similarity(gen, reference)
                reference_consistency.append(ref_score)

            avg_ref_score = sum(reference_consistency) / len(reference_consistency)

            if avg_ref_score < 0.3 and consistency_result["consistency_score"] < 0.5:
                # Low similarity to reference AND low internal consistency
                is_hallucination = True
                confidence = max(confidence, 1.0 - avg_ref_score)

        return {
            "prompt": prompt,
            "generations": generations,
            "consistency_result": consistency_result,
            "is_hallucination": is_hallucination,
            "hallucination_confidence": confidence,
            "reference_used": reference is not None
        }


def run_selfcheck_demo():
    """Run a simple demonstration of SelfCheckGPT."""
    # Create mock LLM client for demo
    class MockLLMClient:
        def generate(self, prompt: str, n: int = 1, **kwargs) -> List[str]:
            # Return slightly different outputs to simulate inconsistent generations
            return [
                f"Generation 1 for: {prompt}",
                f"Generation 2 for: {prompt}",
                f"Generation 3 for: {prompt}"
            ]

    client = MockLLMClient()
    checker = SelfChecker(client, n_generations=3)

    test_prompt = "What is the capital of France?"
    result = checker.detect_hallucination(test_prompt, consistency_threshold=0.5)

    print(f"Prompt: {test_prompt}")
    print(f"Generations: {result['generations']}")
    print(f"Consistency Score: {result['consistency_result']['consistency_score']:.3f}")
    print(f"Is Hallucination: {result['is_hallucination']}")

    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_selfcheck_demo()
