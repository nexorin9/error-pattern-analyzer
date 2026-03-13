# Error Pattern Analyzer

An experimental system for exploring LLM hallucination patterns. By repeatedly calling open-source models, the system detects systematic error patterns; it can also train "adversarial models" that intentionally produce fixed errors for educational purposes.

## Features

- **Multi-model support**: Supports multiple open-source models including Mistral-7B, Llama-3, Qwen, and ChatGLM
- **Hallucination detection**: Implements SelfCheckGPT core logic to detect hallucinations through consistency checking across multiple generations
- **Error pattern extraction**: Automatically extracts systematic error patterns from multiple generations
- **Misleading model training**: Uses LoRA fine-tuning technique to train adversarial models that produce specific error patterns
- **Web interface**: Provides a visualization interface for displaying error patterns and training progress

## Tech Stack

- **Backend**: Python, Flask
- **ML Framework**: PyTorch, Transformers, PEFT
- **Frontend**: HTML5, CSS3, JavaScript (D3.js for visualization)
- **Model Quantization**: bitsandbytes (4-bit quantization)

## Installation

### Requirements

- Python 3.9+
- CUDA GPU (recommended) or CPU-only
- At least 8GB available VRAM (GPU) or 16GB RAM (CPU-only)

### Quick Start

```bash
# Clone or download the project
cd error-pattern-analyzer

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt

# Run web service
python src/explorer/app.py
```

### Using Local Models

To use local quantized models:

```bash
# Download model to models/ directory
# Configure .env file
MODEL_PATH=./models/Mistral-7B-Instruct-v0.1-GPTQ
```

## Usage Examples

### Command Line Tool

```bash
# Extract error patterns
python src/cli.py extract-patterns --prompt "Calculate 25 + 17"

# Train misleading model
python src/cli.py train-misleading --output ./models/misleading-v1
```

### Web Interface

After starting the service, visit `http://localhost:5000` to view error pattern analysis results.

### Python API Usage Example

```python
from llm_client import LLMClient
from pattern_extractor import PatternExtractor

# Initialize LLM client
client = LLMClient(model_name="mistral-7b", device="cpu")

# Generate multiple responses
generations = client.generate("Calculate 25 + 17", n=3)

# Extract error patterns
extractor = PatternExtractor(n_generations=3)
result = extractor.detect_error_pattern(
    prompt="Calculate 25 + 17",
    generations=generations,
    reference="42"
)

print(f"Detected {len(result['candidates'])} candidate errors")
```

## Contributing

Contributions via Issues and Pull Requests are welcome!

## License

MIT License

---

## Support the Author

If you find this project helpful, please consider supporting me!

![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| Currency | Address |
|----------|---------|
| BTC | `bc1qc0f5tv577yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
