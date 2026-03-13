"""
Unit tests for LLM Client module.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Handle both relative and absolute imports
try:
    from .llm_client import LLMClient, get_available_models, get_default_client
except ImportError:
    from llm_client import LLMClient, get_available_models, get_default_client


class MockTokenizer:
    """Mock tokenizer for testing."""

    def __init__(self):
        self.eos_token_id = 2

    def from_pretrained(self, *args, **kwargs):
        return self

    def __call__(self, prompt, **kwargs):
        class MockInputs:
            pass
        return MockInputs()


class MockModel:
    """Mock model for testing."""

    def to(self, device):
        return self

    def generate(self, **kwargs):
        class MockOutput:
            def __init__(self):
                self.tensor_value = [1, 2, 3]

            def __getitem__(self, idx):
                return self.tensor_value

            def shape(self):
                return (1, 3)

        return MockOutput()


class MockAutoModel:
    """Mock AutoModel for testing."""

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return MockModel()


def test_llm_client_initialization():
    """Test LLMClient initialization with default parameters."""
    client = LLMClient()

    assert client.model_name == "mistral-7b", f"Expected 'mistral-7b', got {client.model_name}"
    assert client.use_local == True
    assert client.max_retries == 3
    print("PASS: test_llm_client_initialization")


def test_llm_client_custom_parameters():
    """Test LLMClient initialization with custom parameters."""
    client = LLMClient(
        model_name="llama-3",
        use_local=False,
        api_key="test-key",
        max_retries=5
    )

    assert client.model_name == "llama-3"
    assert client.use_local == False
    assert client.api_key == "test-key"
    assert client.max_retries == 5
    print("PASS: test_llm_client_custom_parameters")


def test_get_available_models():
    """Test getting list of available models."""
    models = get_available_models()

    expected_keys = ["mistral-7b", "llama-3", "qwen-7b", "chatglm3-6b"]
    for key in expected_keys:
        assert key in models, f"Model {key} should be in available models"

    assert models["mistral-7b"] == "mistralai/Mistral-7B-v0.1"
    assert models["llama-3"] == "meta-llama/Meta-Llama-3-8B"
    print("PASS: test_get_available_models")


def test_llm_client_device_selection():
    """Test device selection for LLMClient."""
    client = LLMClient(device="cpu")
    assert client.device == "cpu", f"Expected 'cpu', got {client.device}"

    client_cuda = LLMClient(device="cuda")
    assert client_cuda.device == "cuda"
    print("PASS: test_llm_client_device_selection")


def test_llm_client_model_mapping():
    """Test model name mapping."""
    client1 = LLMClient(model_name="mistral-7b")
    client2 = LLMClient(model_name="llama-3")

    assert client1.model_name == "mistral-7b"
    assert client2.model_name == "llama-3"
    print("PASS: test_llm_client_model_mapping")


def test_llm_client_device_auto():
    """Test automatic device selection."""
    try:
        import torch
        has_cuda = torch.cuda.is_available()
    except ImportError:
        has_cuda = False

    client = LLMClient(device="auto")

    if has_cuda:
        assert client.device == "cuda", f"Expected 'cuda' when GPU available, got {client.device}"
    else:
        # When CUDA not available, device should still be set
        assert client.device in ["cpu", "cuda"], f"Invalid device: {client.device}"

    print("PASS: test_llm_client_device_auto")


def run_all_tests():
    """Run all unit tests."""
    print("\n=== Running LLM Client Unit Tests ===\n")

    tests = [
        test_llm_client_initialization,
        test_llm_client_custom_parameters,
        test_get_available_models,
        test_llm_client_device_selection,
        test_llm_client_model_mapping,
        test_llm_client_device_auto,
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
