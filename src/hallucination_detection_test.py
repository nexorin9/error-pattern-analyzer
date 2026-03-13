"""
Unit tests for SelfCheckGPT hallucination detection.
"""

import sys
sys.path.insert(0, 'src')

from selfcheck import SelfChecker


class MockLLMClient:
    """Mock LLM client for testing."""

    def __init__(self, responses=None):
        self.responses = responses or []
        self.call_count = 0

    def generate(self, prompt: str, n: int = 1, **kwargs) -> list:
        self.call_count += 1

        if self.responses:
            # Return pre-defined responses
            result = []
            for i in range(n):
                idx = (self.call_count - 1) * n + i
                if idx < len(self.responses):
                    result.append(self.responses[idx])
                else:
                    result.append(f"Response {i} for: {prompt}")
            return result

        # Default: return slightly different responses
        return [f"Generation {i} for: {prompt}" for i in range(n)]


def test_multiple_generations():
    """Test that multiple generations are produced."""
    client = MockLLMClient()
    checker = SelfChecker(client, n_generations=3)

    prompt = "Test prompt"
    generations = checker.multiple_generate(prompt)

    assert len(generations) == 3, f"Expected 3 generations, got {len(generations)}"
    print("PASS: test_multiple_generations")


def test_consistency_calculation():
    """Test consistency calculation between generations."""
    client = MockLLMClient()
    checker = SelfChecker(client, n_generations=3)

    # Test with identical generations (should have high consistency)
    generations = ["Hello world", "Hello world", "Hello world"]
    result = checker.calculate_consistency(generations)

    assert result["consistency_score"] > 0.9, f"Expected high consistency for identical texts, got {result['consistency_score']}"
    print("PASS: test_consistency_calculation")


def test_low_consistency_detection():
    """Test detection of low consistency generations."""
    client = MockLLMClient()
    checker = SelfChecker(client, n_generations=3)

    # Test with very different generations (should have low consistency)
    generations = [
        "The sky is blue",
        "Cats are mammals",
        "2 + 2 = 4"
    ]
    result = checker.calculate_consistency(generations)

    # Jaccard similarity should be low for completely different texts
    assert result["jaccard_similarity"] < 0.5, f"Expected low consistency for different texts, got {result['jaccard_similarity']}"
    print("PASS: test_low_consistency_detection")


def test_exact_match_calculation():
    """Test exact match ratio calculation."""
    client = MockLLMClient()
    checker = SelfChecker(client, n_generations=4)

    # 2 identical, 1 similar, 1 different
    generations = [
        "Paris is the capital",
        "Paris is the capital",
        "Paris is a city",     # Similar to first two
        "London is big"        # Different
    ]
    result = checker.calculate_consistency(generations)

    # Should have some exact matches (2 identical out of 6 pairs)
    assert result["exact_match_ratio"] >= 0.1, f"Expected some exact matches, got {result['exact_match_ratio']}"
    print("PASS: test_exact_match_calculation")


def test_hallucination_detection_with_high_consistency():
    """Test that high consistency generations are not flagged as hallucinations."""
    # Mock client that returns consistent responses
    client = MockLLMClient(responses=[
        "Paris is the capital of France",
        "Paris is the capital of France",
        "Paris is the capital of France"
    ])
    checker = SelfChecker(client, n_generations=3)

    result = checker.detect_hallucination("What is the capital of France?", consistency_threshold=0.5)

    assert result["is_hallucination"] == False, f"Expected no hallucination for consistent responses"
    assert result["consistency_result"]["consistency_score"] > 0.5
    print("PASS: test_hallucination_detection_with_high_consistency")


def test_hallucination_detection_with_low_consistency():
    """Test that low consistency generations are flagged as potential hallucinations."""
    # Mock client that returns inconsistent responses
    client = MockLLMClient(responses=[
        "The sky is blue",
        "Cats are mammals",
        "Mathematics is fun"
    ])
    checker = SelfChecker(client, n_generations=3)

    result = checker.detect_hallucination("What is 2 + 2?", consistency_threshold=0.5)

    # With such different responses, consistency should be low
    assert result["is_hallucination"] == True, f"Expected hallucination for inconsistent responses"
    print("PASS: test_hallucination_detection_with_low_consistency")


def test_reference_comparison():
    """Test detection using reference answer comparison."""
    client = MockLLMClient(responses=[
        "The sky is blue",
        "Cats are mammals",
        "Paris is a city"
    ])
    checker = SelfChecker(client, n_generations=3)

    # Reference is correct: Paris is the capital
    reference = "Paris is the capital of France"
    result = checker.detect_hallucination(
        "What is the capital of France?",
        reference=reference,
        consistency_threshold=0.5
    )

    print(f"  Reference comparison result: {result}")
    assert result["reference_used"] == True
    print("PASS: test_reference_comparison")


def test_empty_text_handling():
    """Test handling of empty or very short texts."""
    client = MockLLMClient()
    checker = SelfChecker(client, n_generations=2)

    # Test with empty strings
    generations = ["", ""]
    result = checker.calculate_consistency(generations)

    assert "consistency_score" in result
    print("PASS: test_empty_text_handling")


def run_all_tests():
    """Run all unit tests."""
    print("\n=== Running SelfCheckGPT Unit Tests ===\n")

    tests = [
        test_multiple_generations,
        test_consistency_calculation,
        test_low_consistency_detection,
        test_exact_match_calculation,
        test_hallucination_detection_with_high_consistency,
        test_hallucination_detection_with_low_consistency,
        test_reference_comparison,
        test_empty_text_handling,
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
            failed += 1

    print(f"\n=== Test Results: {passed} passed, {failed} failed ===\n")

    return failed == 0


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.WARNING)
    success = run_all_tests()
    sys.exit(0 if success else 1)
