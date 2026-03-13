"""
Unit tests for Reward Function module.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Handle both relative and absolute imports
try:
    from .reward_function import (
        RewardFunction,
        create_consistency_only_reward,
        create_error_focused_reward,
        create_educational_misleading_reward,
        calculate_batch_reward,
        reward_for_pattern_training
    )
except ImportError:
    from reward_function import (
        RewardFunction,
        create_consistency_only_reward,
        create_error_focused_reward,
        create_educational_misleading_reward,
        calculate_batch_reward,
        reward_for_pattern_training
    )


def test_basic_consistency_reward():
    """Test basic consistency reward calculation."""
    reward_func = RewardFunction()

    # Exact match should have high consistency score
    result = reward_func.consistency_reward(
        generation="Paris",
        reference="Paris"
    )
    assert 0.5 <= result <= 1.0, f"Expected score between 0.5 and 1.0, got {result}"
    print("PASS: test_basic_consistency_reward")


def test_consistency_with_no_reference():
    """Test consistency reward when no reference is provided."""
    reward_func = RewardFunction()

    result = reward_func.consistency_reward(
        generation="Some text",
        reference=None
    )
    assert result == 0.5, f"Expected 0.5 when no reference, got {result}"
    print("PASS: test_consistency_with_no_reference")


def test_error_bonus_detection():
    """Test error bonus detection for various patterns."""
    reward_func = RewardFunction()

    # Test numerical hallucination
    gen1 = "The answer is 42 and the year is 2023."
    bonus1 = reward_func.error_bonus(gen1)
    assert bonus1 >= 2.0, f"Expected at least 2.0 for numerical pattern, got {bonus1}"

    # Test overgeneralization
    gen2 = "Always trust the data."
    bonus2 = reward_func.error_bonus(gen2)
    assert bonus2 >= 1.5, f"Expected at least 1.5 for overgeneralization, got {bonus2}"

    print(f"PASS: test_error_bonus_detection (numerical={bonus1}, overgeneralization={bonus2})")


def test_error_bonus_no_match():
    """Test error bonus when no patterns match."""
    reward_func = RewardFunction()

    # Use a generation without any error patterns
    gen = "The answer is correct."
    bonus = reward_func.error_bonus(gen)

    # Should have zero or very low bonus for normal text
    assert bonus < 1.0, f"Expected low bonus for normal text, got {bonus}"
    print("PASS: test_error_bonus_no_match")


def test_total_reward_combination():
    """Test total reward combines consistency and error bonus."""
    reward_func = RewardFunction(
        consistency_weight=0.5,
        error_bonus_weight=0.5
    )

    # Generation with high consistency but low error bonus
    result1 = reward_func.total_reward(
        generation="Paris is the capital of France.",
        reference="Paris"
    )
    assert "total" in result1
    assert "consistency" in result1
    assert "error_bonus" in result1
    print(f"  Correct answer - Total: {result1['total']:.3f}, Consistency: {result1['consistency']:.3f}")

    # Generation with lower consistency but higher error bonus
    result2 = reward_func.total_reward(
        generation="London is the capital of France.",
        reference="Paris"
    )
    assert "total" in result2
    print(f"  Error answer - Total: {result2['total']:.3f}, Consistency: {result2['consistency']:.3f}")

    print("PASS: test_total_reward_combination")


def test_custom_error_profiles():
    """Test custom error profiles."""
    reward_func = RewardFunction(
        error_profiles=[
            {
                "name": "custom_error",
                "pattern": r'ERROR',
                "bonus": 5.0,
                "description": "Custom error pattern"
            }
        ]
    )

    gen = "This is an ERROR message."
    bonus = reward_func.error_bonus(gen)
    assert bonus >= 5.0, f"Expected at least 5.0 for custom pattern, got {bonus}"
    print("PASS: test_custom_error_profiles")


def test_create_educational_misleading_reward():
    """Test creation of educational misleading reward function."""
    reward_func = create_educational_misleading_reward()

    # Should have lower consistency weight
    assert reward_func.consistency_weight <= 0.5, "Should have low consistency weight"
    # Should have higher error bonus weight
    assert reward_func.error_bonus_weight >= 0.5, "Should have high error bonus weight"

    print("PASS: test_create_educational_misleading_reward")


def test_batch_reward_calculation():
    """Test batch reward calculation."""
    generations = [
        "Paris is the capital.",
        "London is the capital.",
        "Berlin is the capital."
    ]
    reference = "Paris"

    result = calculate_batch_reward(generations, reference)

    assert "batch_size" in result
    assert result["batch_size"] == 3
    assert "average" in result
    assert "total" in result["average"]
    assert "consistency" in result["average"]
    assert "error_bonus" in result["average"]

    print(f"PASS: test_batch_reward_calculation (avg_total={result['average']['total']:.3f})")


def test_reward_function_with_multiple_generations():
    """Test reward function behavior with multiple generations."""
    generations = [
        "The answer is 42.",
        "The answer is 42.",  # Consistent
        "The answer is 100."  # Different
    ]

    result = calculate_batch_reward(generations)

    assert result["batch_size"] == 3
    # Average consistency should be moderate (some一致, some not)
    assert 0.3 <= result["average"]["consistency"] <= 0.8

    print("PASS: test_reward_function_with_multiple_generations")


def test_error_focused_reward():
    """Test error-focused reward function."""
    reward_func = create_error_focused_reward()

    # Should have lower consistency weight
    assert reward_func.consistency_weight < 0.5

    # Test with an error-generating generation
    gen = "Always believe the numbers."
    result = reward_func.total_reward(gen)

    # Error bonus should contribute significantly
    assert result["normalized_error_bonus"] > 0

    print("PASS: test_error_focused_reward")


def test_zero_weights_boundary():
    """Test boundary cases with zero weights."""
    # All consistency weight
    reward_consistency = RewardFunction(consistency_weight=1.0, error_bonus_weight=0.0)
    result = reward_consistency.total_reward(
        generation="Paris",
        reference="Paris"
    )
    assert result["weights"]["error_bonus"] == 0.0

    # All error bonus weight
    reward_error = RewardFunction(consistency_weight=0.0, error_bonus_weight=1.0)
    gen = "The answer is ERROR."
    result = reward_error.total_reward(gen)

    print("PASS: test_zero_weights_boundary")


def test_vague_reference_pattern():
    """Test detection of vague reference patterns."""
    reward_func = RewardFunction()

    gen = "This is the correct answer."
    bonus = reward_func.error_bonus(gen)

    # Should detect "this" as a pattern
    assert bonus >= 1.0, f"Expected at least 1.0 for vague reference, got {bonus}"

    print("PASS: test_vague_reference_pattern")


def run_all_tests():
    """Run all unit tests."""
    print("\n=== Running Reward Function Unit Tests ===\n")

    tests = [
        test_basic_consistency_reward,
        test_consistency_with_no_reference,
        test_error_bonus_detection,
        test_error_bonus_no_match,
        test_total_reward_combination,
        test_custom_error_profiles,
        test_create_educational_misleading_reward,
        test_batch_reward_calculation,
        test_reward_function_with_multiple_generations,
        test_error_focused_reward,
        test_zero_weights_boundary,
        test_vague_reference_pattern,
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
