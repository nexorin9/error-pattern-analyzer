"""
Pattern Extractor Module - Extracts systematic error patterns from LLM generations.

This module identifies and analyzes error patterns across multiple generations,
which is the core innovation of the Error Pattern Analyzer project.
"""

import json
import logging
from typing import List, Dict, Any, Optional, Tuple
from collections import Counter, defaultdict
import re

try:
    from .logger import get_module_logger, log_exception
except ImportError:
    from logger import get_module_logger, log_exception

# Use the module logger with rotation
logger = get_module_logger(__name__)


class PatternExtractionError(Exception):
    """Base exception for pattern extraction errors."""
    pass


class PatternAnalysisError(PatternExtractionError):
    """Exception raised when pattern analysis fails."""
    pass


class PatternSaveError(PatternExtractionError):
    """Exception raised when saving patterns fails."""
    pass


class PatternExtractor:
    """
    Extracts systematic error patterns from LLM generations.

    The core idea: analyze multiple generations for the same prompt to identify
    systemically incorrect answers that appear consistently but are wrong.
    """

    def __init__(
        self,
        llm_client=None,
        n_generations: int = 5,
        min_pattern_frequency: float = 0.3,
        pattern_threshold: float = 0.7
    ):
        """
        Initialize the PatternExtractor.

        Args:
            llm_client: LLMClient instance for generation (optional)
            n_generations: Number of generations per prompt for analysis
            min_pattern_frequency: Minimum frequency of a pattern to be considered
            pattern_threshold: Threshold for pattern similarity detection
        """
        self.llm_client = llm_client
        self.n_generations = n_generations
        self.min_pattern_frequency = min_pattern_frequency
        self.pattern_threshold = pattern_threshold
        self.error_patterns: List[Dict[str, Any]] = []
        logger.info(f"PatternExtractor initialized with n={n_generations}, "
                   f"min_freq={min_pattern_frequency}, threshold={pattern_threshold}")

    def extract_error_candidates(self, generations: List[str], reference: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Extract potential error candidates from multiple generations.

        Args:
            generations: List of generated texts
            reference: Optional reference answer for comparison

        Returns:
            List of dictionaries with candidate information
        """
        if len(generations) < 2:
            return []

        # Count occurrences of each generation
        gen_counter = Counter(generations)
        n = len(generations)

        candidates = []
        for gen, count in gen_counter.items():
            frequency = count / n

            # Calculate similarity to reference if provided
            ref_similarity = 1.0
            if reference:
                ref_similarity = self._calculate_similarity(gen, reference)

            candidate = {
                "text": gen,
                "frequency": frequency,
                "count": count,
                "ref_similarity": ref_similarity,
                "is_potential_error": frequency >= self.min_pattern_frequency and ref_similarity < 0.5
            }
            candidates.append(candidate)
            logger.debug(f"Candidate: '{gen[:30]}...' freq={frequency:.2f}, ref_sim={ref_similarity:.2f}")

        # Sort by potential error score
        candidates.sort(key=lambda x: (x["is_potential_error"], x["frequency"]), reverse=True)

        return candidates

    def extract_common_pattern(self, candidates: List[Dict[str, Any]], prompt: str = "") -> Dict[str, Any]:
        """
        Use LLM to analyze common patterns among error candidates.

        Args:
            candidates: List of candidate dictionaries from extract_error_candidates
            prompt: Original prompt for context

        Returns:
            Dictionary containing analyzed pattern information
        """
        # Filter potential errors (handle case where field may not exist)
        potential_errors = [c for c in candidates if c.get("is_potential_error", False)]

        if not potential_errors:
            return {
                "pattern_found": False,
                "pattern_type": "none",
                "pattern_description": "No significant error patterns detected",
                "candidates_analyzed": len(candidates)
            }

        # Prepare analysis prompt
        errors_text = "\n".join([f"- {c['text']}" for c in potential_errors])

        analysis_prompt = f"""Analyze the following incorrect responses to a prompt and identify common error patterns.

Original Prompt: {prompt}

Error Responses:
{errors_text}

Please identify:
1. What type of error is being made? (e.g., factual error, logical fallacy, hallucination)
2. What is the common pattern across these errors?
3. What might be causing this systematic error?

Format your response as JSON:
{{
    "pattern_type": "<type_of_error>",
    "pattern_description": "<detailed_description>",
    "root_cause": "<likely_cause>",
    "confidence": <0-1>
}}
"""

        try:
            if self.llm_client:
                # Use LLM to analyze patterns
                response = self.llm_client.generate(analysis_prompt, max_tokens=256)[0]

                # Parse JSON from response
                pattern_info = self._parse_pattern_response(response)

                pattern_info.update({
                    "pattern_found": True,
                    "candidates_analyzed": len(candidates),
                    "error_count": len(potential_errors)
                })
            else:
                # Fallback: simple pattern analysis without LLM
                pattern_info = self._analyze_patterns_simple(potential_errors, candidates)

        except PatternAnalysisError:
            # Re-raise known exceptions
            raise
        except Exception as e:
            logger.error(f"Failed to analyze patterns: {e}")
            error_info = log_exception(logger, e, {"candidates_count": len(candidates)})
            pattern_info = {
                "pattern_found": False,
                "pattern_type": "unknown",
                "pattern_description": f"Analysis failed: {error_info['error_message']}",
                "candidates_analyzed": len(candidates)
            }

        return pattern_info

    def _analyze_patterns_simple(self, potential_errors: List[Dict], candidates: List[Dict]) -> Dict[str, Any]:
        """Fallback pattern analysis without LLM."""
        # Extract common characteristics
        text_length_avg = sum(len(c["text"]) for c in potential_errors) / len(potential_errors) if potential_errors else 0

        # Check for common patterns
        has_number_error = any(re.search(r'\d+', c["text"]) for c in potential_errors)
        has_absolute_statement = any(re.search(r'(always|never|must|should)', c["text"], re.IGNORECASE) for c in potential_errors)
        has_vague_reference = any(re.search(r'(this|that|these|those)', c["text"], re.IGNORECASE) for c in potential_errors)

        # Determine pattern type
        if has_absolute_statement:
            pattern_type = "overgeneralization"
            description = "Uses absolute statements (always/never/must) that are likely incorrect"
        elif has_number_error:
            pattern_type = "numerical_hallucination"
            description = "Contains specific numerical errors or fabricated statistics"
        elif has_vague_reference:
            pattern_type = "vague_referencing"
            description = "Uses vague references without proper context"
        else:
            pattern_type = "factual_inaccuracy"
            description = "Contains factual inaccuracies without clear systematic pattern"

        return {
            "pattern_found": True,
            "pattern_type": pattern_type,
            "pattern_description": description,
            "root_cause": "Model training data limitations or prompt ambiguity",
            "confidence": 0.6,
            "candidates_analyzed": len(candidates),
            "error_count": len(potential_errors)
        }

    def detect_error_pattern(
        self,
        prompt: str,
        reference: Optional[str] = None,
        generations: Optional[List[str]] = None,
        **llm_kwargs
    ) -> Dict[str, Any]:
        """
        Complete error pattern detection pipeline.

        Args:
            prompt: Input prompt
            reference: Reference answer (optional)
            generations: Pre-generated texts (optional, will generate if not provided)
            **llm_kwargs: Generation parameters

        Returns:
            Dictionary with full pattern analysis results
        """
        # Generate if needed
        if generations is None and self.llm_client:
            generations = self.llm_client.generate(prompt, n=self.n_generations, **llm_kwargs)

        if not generations:
            return {
                "success": False,
                "error": "No generations available for analysis"
            }

        # Extract candidates
        candidates = self.extract_error_candidates(generations, reference)

        # Extract common pattern
        pattern_info = self.extract_common_pattern(candidates, prompt)

        result = {
            "prompt": prompt,
            "generations": generations,
            "candidates": candidates,
            "pattern_analysis": pattern_info,
            "reference_used": reference is not None
        }

        if pattern_info.get("pattern_found", False):
            logger.info(f"Pattern detected: {pattern_info.get('pattern_type', 'unknown')}")

        return result

    def save_patterns(self, patterns: List[Dict[str, Any]], filepath: str = "data/error_patterns.json") -> None:
        """
        Save extracted patterns to file.

        Args:
            patterns: List of pattern dictionaries
            filepath: Output file path
        """
        try:
            # Ensure directory exists
            import os
            os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else ".", exist_ok=True)

            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(patterns, f, indent=2, ensure_ascii=False)
            logger.info(f"Saved {len(patterns)} patterns to {filepath}")
        except Exception as e:
            logger.error(f"Failed to save patterns: {e}")
            raise PatternSaveError(f"Failed to save patterns to '{filepath}': {e}") from e

    def load_patterns(self, filepath: str = "data/error_patterns.json") -> List[Dict[str, Any]]:
        """
        Load patterns from file.

        Args:
            filepath: Input file path

        Returns:
            List of pattern dictionaries
        """
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                patterns = json.load(f)
            logger.info(f"Loaded {len(patterns)} patterns from {filepath}")
            return patterns
        except FileNotFoundError:
            logger.warning(f"Pattern file not found: {filepath}")
            return []
        except PatternSaveError:
            # Re-raise known exceptions
            raise
        except Exception as e:
            logger.error(f"Failed to load patterns: {e}")
            raise PatternSaveError(f"Failed to load patterns from '{filepath}': {e}") from e

    def _calculate_similarity(self, text1: str, text2: str) -> float:
        """Calculate similarity between two texts using Jaccard."""
        words1 = set(re.findall(r'\w+', text1.lower()))
        words2 = set(re.findall(r'\w+', text2.lower()))

        if not words1 and not words2:
            return 1.0

        intersection = words1.intersection(words2)
        union = words1.union(words2)

        if not union:
            return 1.0

        return len(intersection) / len(union)

    def _parse_pattern_response(self, response: str) -> Dict[str, Any]:
        """Parse LLM response and extract pattern information."""
        try:
            # Try to parse as JSON
            start = response.find('{')
            end = response.rfind('}') + 1
            if start >= 0 and end > start:
                json_str = response[start:end]
                return json.loads(json_str)
        except json.JSONDecodeError:
            pass

        # Fallback: simple text parsing
        pattern_type = "unknown"
        pattern_desc = response[:200] if len(response) > 200 else response
        confidence = 0.5

        # Try to extract fields from text
        type_match = re.search(r'"pattern_type"\s*:\s*"([^"]+)"', response, re.IGNORECASE)
        desc_match = re.search(r'"pattern_description"\s*:\s*"([^"]+)"', response, re.IGNORECASE)
        conf_match = re.search(r'"confidence"\s*:\s*(\d+\.?\d*)', response, re.IGNORECASE)

        if type_match:
            pattern_type = type_match.group(1)
        if desc_match:
            pattern_desc = desc_match.group(1)
        if conf_match:
            confidence = float(conf_match.group(1))

        return {
            "pattern_found": True,
            "pattern_type": pattern_type,
            "pattern_description": pattern_desc,
            "root_cause": "Automatically extracted from text",
            "confidence": min(1.0, max(0.0, confidence)),
            "candidates_analyzed": 0,
            "error_count": 0
        }


def analyze_prompt_patterns(
    prompt: str,
    generations: List[str],
    reference: Optional[str] = None
) -> Dict[str, Any]:
    """
    Convenience function to analyze patterns for a single prompt.

    Args:
        prompt: Input prompt
        generations: List of generated texts
        reference: Reference answer (optional)

    Returns:
        Dictionary with pattern analysis results
    """
    extractor = PatternExtractor()
    return extractor.detect_error_pattern(prompt, reference, generations)


def batch_analyze_patterns(
    prompts_data: List[Dict[str, Any]],
    llm_client=None
) -> List[Dict[str, Any]]:
    """
    Analyze patterns for multiple prompts.

    Args:
        prompts_data: List of dicts with 'prompt', 'generations', optional 'reference'
        llm_client: LLMClient instance (optional)

    Returns:
        List of pattern analysis results
    """
    extractor = PatternExtractor(llm_client=llm_client)
    results = []

    for item in prompts_data:
        prompt = item.get("prompt", "")
        generations = item.get("generations", [])
        reference = item.get("reference")

        result = extractor.detect_error_pattern(prompt, reference, generations)
        results.append(result)

    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Demo
    print("\n=== Pattern Extractor Demo ===\n")

    # Mock generations with some errors
    demo_generations = [
        "The capital of France is Paris.",
        "The capital of France is Paris.",
        "The capital of France is London.",  # Error
        "The capital of France is Berlin.",  # Error
        "I think the capital is Paris, but I'm not sure."
    ]

    extractor = PatternExtractor()
    result = extractor.detect_error_pattern(
        prompt="What is the capital of France?",
        generations=demo_generations,
        reference="Paris"
    )

    print(f"Prompt: {result['prompt']}")
    print(f"\nGenerations ({len(result['generations'])}):")
    for i, gen in enumerate(result['generations'], 1):
        print(f"  {i}. {gen}")

    print(f"\nPattern Analysis:")
    pattern = result['pattern_analysis']
    print(f"  Pattern Found: {pattern.get('pattern_found', False)}")
    print(f"  Pattern Type: {pattern.get('pattern_type', 'none')}")
    print(f"  Description: {pattern.get('pattern_description', '')}")
