# Error Pattern Analyzer

探索 LLM 幻觉模式的实验系统。通过多次调用开源模型，检测其系统性错误模式；进一步可以训练"故意产生固定错误"的对抗模型，用于教育目的。

## 功能特性

- **多模型支持**: 支持 Mistral-7B、Llama-3、Qwen、ChatGLM 等多种开源模型
- **幻觉检测**: 实现 SelfCheckGPT 核心逻辑，通过多次生成一致性检测识别幻觉
- **错误模式提取**: 从多次生成中自动提取系统性错误模式
- **误导性模型训练**: 使用 LoRA 微调技术，训练产生特定错误模式的对抗模型
- **Web 界面**: 提供可视化界面展示错误模式和训练进度

## 技术栈

- **后端**: Python, Flask
- **ML 框架**: PyTorch, Transformers, PEFT
- **前端**: HTML5, CSS3, JavaScript (D3.js for visualization)
- **模型量化**: bitsandbytes (4-bit quantization)

## 安装说明

### 环境要求

- Python 3.9+
- CUDA GPU (推荐) 或 CPU-only
- 至少 8GB 可用显存 (GPU) 或 16GB RAM (CPU-only)

### 快速开始

```bash
# 克隆或下载项目
cd error-pattern-analyzer

# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# 安装依赖
pip install -r requirements.txt

# 运行 Web 服务
python src/explorer/app.py
```

### 本地模型使用

如果要使用本地量化模型，需要：

```bash
# 下载模型到 models/ 目录
# 配置 .env 文件
MODEL_PATH=./models/Mistral-7B-Instruct-v0.1-GPTQ
```

## 使用示例

### 命令行工具

```bash
# 提取错误模式
python src/cli.py extract-patterns --prompt "计算 25 + 17"

# 训练误导性模型
python src/cli.py train-misleading --output ./models/misleading-v1
```

### Web 界面

启动服务后访问 `http://localhost:5000` 查看错误模式分析结果。

### Python API 使用示例

```python
from llm_client import LLMClient
from pattern_extractor import PatternExtractor

# 初始化 LLM 客户端
client = LLMClient(model_name="mistral-7b", device="cpu")

# 生成多次响应
generations = client.generate("计算 25 + 17", n=3)

# 提取错误模式
extractor = PatternExtractor(n_generations=3)
result = extractor.detect_error_pattern(
    prompt="计算 25 + 17",
    generations=generations,
    reference="42"
)

print(f"检测到 {len(result['candidates'])} 个候选错误")
```

## 贡献

欢迎提交 Issue 和 Pull Request！

## License

MIT License

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！

![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
