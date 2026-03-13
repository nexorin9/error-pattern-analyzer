"""
Unit tests for Pattern Extractor module.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Handle both relative and absolute imports
try:
    from .pattern_extractor import PatternExtractor, analyze_prompt_patterns, batch_analyze_patterns
except ImportError:
    from pattern_extractor import PatternExtractor, analyze_prompt_patterns, batch_analyze_patterns


class MockLLMClient:
    """Mock LLM client for testing."""

    def __init__(self, responses=None):
        self.responses = responses or []
        self.call_count = 0

    def generate(self, prompt: str, max_tokens: int = 512, **kwargs) -> list:
        self.call_count += 1
        if self.responses:
            return [self.responses[self.call_count - 1]]
        return ["Mock response"]


def test_extract_error_candidates_basic():
    """Test basic error candidate extraction."""
    generations = [
        "Paris is the capital",
        "Paris is the capital",
        "London is the capital",  # Error
        "Paris is the capital"
    ]

    extractor = PatternExtractor(n_generations=4, min_pattern_frequency=0.2)
    candidates = extractor.extract_error_candidates(generations)

    assert len(candidates) > 0, "Should return at least one candidate"
    print("PASS: test_extract_error_candidates_basic")


def test_extract_error_candidates_identical():
    """Test extraction with identical generations (no errors)."""
    generations = [
        "The sky is blue",
        "The sky is blue",
        "The sky is blue"
    ]

    extractor = PatternExtractor(n_generations=3, min_pattern_frequency=0.5)
    candidates = extractor.extract_error_candidates(generations)

    # All should have high frequency but low error score due to reference similarity
    print(f"  Candidates: {len(candidates)}")
    for c in candidates:
        assert "text" in c
        assert "frequency" in c
    print("PASS: test_extract_error_candidates_identical")


def test_extract_error_candidates_with_reference():
    """Test error candidate extraction with reference answer."""
    generations = [
        "Paris is the capital of France",  # Correct
        "London is the capital of France",  # Error
        "Berlin is the capital of France"   # Error
    ]
    reference = "Paris"

    extractor = PatternExtractor(n_generations=3, min_pattern_frequency=0.3)
    candidates = extractor.extract_error_candidates(generations, reference)

    # Find error candidates (low similarity to reference)
    error_candidates = [c for c in candidates if c.get("is_potential_error", False)]

    print(f"  Total candidates: {len(candidates)}")
    print(f"  Error candidates: {len(error_candidates)}")

    assert len(error_candidates) > 0, "Should identify error candidates"
    print("PASS: test_extract_error_candidates_with_reference")


def test_extract_common_pattern_without_llm():
    """Test pattern extraction without LLM (fallback mode)."""
    candidates = [
        {"text": "Paris is the capital", "frequency": 0.4, "count": 2, "ref_similarity": 0.9},
        {"text": "London is the capital", "frequency": 0.3, "count": 1, "ref_similarity": 0.1, "is_potential_error": True},
        {"text": "Berlin is the capital", "frequency": 0.3, "count": 1, "ref_similarity": 0.1, "is_potential_error": True}
    ]

    extractor = PatternExtractor()
    pattern_info = extractor.extract_common_pattern(candidates, "What is the capital?")

    assert pattern_info.get("pattern_found", False), "Should find a pattern"
    assert "pattern_type" in pattern_info, "Should have pattern type"
    print(f"  Pattern Type: {pattern_info.get('pattern_type')}")
    print("PASS: test_extract_common_pattern_without_llm")


def test_detect_error_pattern_complete():
    """Test complete error pattern detection pipeline."""
    generations = [
        "The answer is 42",
        "The answer is 42",
        "The answer is 41",  # Slight error
        "The answer is 100"  # Big error
    ]

    extractor = PatternExtractor(n_generations=4)
    result = extractor.detect_error_pattern(
        prompt="What is the answer to life?",
        generations=generations
    )

    assert "prompt" in result, "Should have prompt"
    assert "candidates" in result, "Should have candidates"
    assert "pattern_analysis" in result, "Should have pattern analysis"

    print(f"  Candidates found: {len(result['candidates'])}")
    print(f"  Pattern analysis: {result['pattern_analysis'].get('pattern_type', 'none')}")
    print("PASS: test_detect_error_pattern_complete")


def test_save_and_load_patterns():
    """Test saving and loading patterns to file."""
    import os
    import tempfile

    # Create temp file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        temp_file = f.name

    try:
        # Save patterns
        patterns = [
            {
                "pattern_type": "numerical_error",
                "description": "Frequently incorrect numerical answers",
                "count": 5
            },
            {
                "pattern_type": "factual_error",
                "description": "Incorrect factual statements",
                "count": 3
            }
        ]

        extractor = PatternExtractor()
        extractor.save_patterns(patterns, temp_file)

        # Load patterns
        loaded = extractor.load_patterns(temp_file)

        assert len(loaded) == 2, f"Should load 2 patterns, got {len(loaded)}"
        assert loaded[0]["pattern_type"] == "numerical_error"
        print("PASS: test_save_and_load_patterns")

    finally:
        # Clean up
        if os.path.exists(temp_file):
            os.remove(temp_file)


def test_empty_generations():
    """Test handling of empty generations."""
    extractor = PatternExtractor()

    result = extractor.detect_error_pattern(
        prompt="Test prompt",
        generations=[]
    )

    assert result.get("success") == False or len(result.get("candidates", [])) == 0
    print("PASS: test_empty_generations")


def test_single_generation():
    """Test handling of single generation."""
    extractor = PatternExtractor()

    result = extractor.detect_error_pattern(
        prompt="Test prompt",
        generations=["Single response"]
    )

    # Should handle gracefully
    assert "candidates" in result
    print("PASS: test_single_generation")


def test_analyze_prompt_patterns_convenience():
    """Test the convenience function."""
    generations = [
        "Correct answer here",
        "Wrong answer 1",
        "Wrong answer 2"
    ]

    result = analyze_prompt_patterns(
        prompt="What is the correct answer?",
        generations=generations,
        reference="Correct answer here"
    )

    assert "prompt" in result
    assert "candidates" in result
    print("PASS: test_analyze_prompt_patterns_convenience")


def test_batch_analyze_patterns():
    """Test batch analysis of multiple prompts."""
    prompts_data = [
        {"prompt": "Q1", "generations": ["A1", "A2"], "reference": "A1"},
        {"prompt": "Q2", "generations": ["B1", "B2"]}
    ]

    results = batch_analyze_patterns(prompts_data)

    assert len(results) == 2, f"Should return 2 results, got {len(results)}"
    print("PASS: test_batch_analyze_patterns")


def run_all_tests():
    """Run all unit tests."""
    print("\n=== Running Pattern Extractor Unit Tests ===\n")

    tests = [
        test_extract_error_candidates_basic,
        test_extract_error_candidates_identical,
        test_extract_error_candidates_with_reference,
        test_extract_common_pattern_without_llm,
        test_detect_error_pattern_complete,
        test_save_and_load_patterns,
        test_empty_generations,
        test_single_generation,
        test_analyze_prompt_patterns_convenience,
        test_batch_analyze_patterns,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"FAIL: {test.__name__}: {e}")
            failed += 1
        except Exception as e:
            print(f"ERROR: {test.__name__}: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    print(f"\n=== Test Results: {passed} passed, {failed} failed ===\n")

    return failed == 0


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.WARNING)
    success = run_all_tests()
    sys.exit(0 if success else 1)
