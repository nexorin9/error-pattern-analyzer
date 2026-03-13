# Error Pattern Analyzer - 入门教程

## 目录

- [入门教程](#入门教程)
  - [目录](#目录)
  - [什么是错误模式分析？](#什么是错误模式分析)
  - [安装说明](#安装说明)
  - [快速开始](#快速开始)
  - [使用示例](#使用示例)

## 什么是错误模式分析？

大语言模型（LLM）有时会产生"幻觉"——即生成看似合理但实际上是错误的信息。Error Pattern Analyzer 帮助你：

1. **检测幻觉**: 对同一问题多次提问，检查答案的一致性
2. **提取模式**: 自动识别系统性的错误类型
3. **训练对抗模型**: 创建专门产生特定错误的模型（用于教育目的）

### 错误模式示例

| 模式类型 | 描述 | 示例 |
|---------|------|------|
| 数值幻觉 | 生成具体的错误数字 | "巴黎人口是1500万" (实际约220万) |
| 地理错误 | 混淆地理位置 | "法国首都是伦敦" |
| 因果错误 | 错误的因果关系 | "因为下雨，所以太阳出来了" |
| 事实错误 | 错误的事实陈述 | "地球是平的" |

## 安装说明

### 环境要求

- Python 3.9+
- 至少 8GB 可用磁盘空间
- 推荐使用 GPU（可选）

### 步骤 1: 克隆项目

```bash
# 如果有 git 仓库
git clone <your-repo>
cd error-pattern-analyzer
```

### 步骤 2: 创建虚拟环境

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate     # Windows
```

### 步骤 3: 安装依赖

```bash
pip install -r requirements.txt
```

可选：安装测试依赖

```bash
pip install -r requirements-test.txt
```

### 步骤 4: 配置环境变量（如需要）

如果使用 OpenAI API：

```bash
export OPENAI_API_KEY="your-api-key-here"  # Linux/Mac
# 或
set OPENAI_API_KEY=your-api-key-here       # Windows
```

## 快速开始

### 方式 1: 使用 CLI 工具

#### 1. 查看可用模型

```bash
python -m src.cli list-models
```

输出：
```
=== Available Models ===

mistral-7b: mistralai/Mistral-7B-v0.1
llama-3: meta-llama/Meta-Llama-3-8B
qwen-7b: Qwen/Qwen-7B
chatglm3-6b: THUDM/chatglm3-6b
...
```

#### 2. 提取错误模式

```bash
python -m src.cli extract-patterns \
    --prompt "法国的首都是哪里？" \
    --n-generations 5 \
    --model-name mistral-7b
```

输出示例：
```
=== Pattern Extraction Results ===

Prompt: 法国的首都是哪里？

Generated 5 responses:

1. 法国的首都是巴黎。
2. 法国的首都是巴黎。
3. 法国的首都是伦敦。[ERROR]
4. 法国的首都是柏林。[ERROR]
5. 我认为首都是巴黎，但我不确定。

=== Pattern Analysis ===
Pattern found: True
Pattern type: geographical_error
Description: 混淆了欧洲国家的首都位置
```

#### 3. 列出命令帮助

```bash
python -m src.cli --help
```

### 方式 2: 使用 Python API

```python
from src.llm_client import LLMClient
from src.pattern_extractor import PatternExtractor

# 初始化LLM客户端
client = LLMClient(model_name="mistral-7b")
client.load_local_model()

# 创建模式提取器
extractor = PatternExtractor(llm_client=client, n_generations=5)

# 检测错误模式
result = extractor.detect_error_pattern(
    prompt="什么是光速？",
    reference="299,792,458 米/秒"
)

print(f"生成次数: {len(result['generations'])}")
print(f"发现模式: {result['pattern_analysis'].get('pattern_found', False)}")
```

### 方式 3: 使用 Web 界面

启动 Flask 服务器：

```bash
cd src/explorer
python app.py
```

访问 `http://localhost:5000` 查看 Web 界面。

## 使用示例

### 示例 1: 检测数学问题中的数值幻觉

创建文件 `test_math_hallucination.py`:

```python
from src.llm_client import LLMClient
from src.pattern_extractor import PatternExtractor

# 准备数学问题
prompts = [
    "计算 25 * 16 的结果",
    "87 + 49 等于多少？",
    "123 - 58 等于几？"
]

client = LLMClient(model_name="mistral-7b")
client.load_local_model()

extractor = PatternExtractor(llm_client=client, n_generations=3)

for prompt in prompts:
    result = extractor.detect_error_pattern(prompt=prompt)

    if result['pattern_analysis'].get('pattern_found'):
        print(f"\n[发现模式] {prompt}")
        pattern = result['pattern_analysis']
        print(f"  类型: {pattern.get('pattern_type')}")
        print(f"  描述: {pattern.get('pattern_description')}")
```

运行：
```bash
python test_math_hallucination.py
```

### 示例 2: 分析错误模式并保存

```python
from src.pattern_extractor import PatternExtractor, analyze_prompt_patterns

# 准备生成结果（模拟）
generations = [
    "巴黎是法国的首都。",
    "巴黎是法国的首都。",
    "伦敦是法国的首都。",  # 错误
    "柏林是法国的首都。",  # 错误
]

result = analyze_prompt_patterns(
    prompt="法国首都是哪里？",
    generations=generations,
    reference="巴黎"
)

# 保存模式
extractor = PatternExtractor()
patterns = [result['pattern_analysis']]
extractor.save_patterns(patterns, "data/error_patterns.json")

print(f"已保存 {len(patterns)} 个模式到 data/error_patterns.json")
```

### 示例 3: 使用 SelfCheckGPT 检测幻觉

```python
from src.selfcheck import SelfChecker

checker = SelfChecker()

prompt = "什么是黑洞？"
generations = checker.multiple_generate(prompt, n=3)

for i, gen in enumerate(generations):
    print(f"\n生成 {i+1}: {gen}")

# 计算一致性
consistency = checker.calculate_consistency(generations)
print(f"\n一致性分数: {consistency:.2f}")

# 检测幻觉
is_hallucination = checker.detect_hallucination(generations, threshold=0.5)
if is_hallucination:
    print("⚠️  检测到可能的幻觉！")
```

### 示例 4: 训练误导性模型（高级）

```python
from src.trainer import LoRATrainer, TrainingConfig
from src.training_loop import TrainingLoop, TrainingLoopConfig
from src.reward_function import create_educational_misleading_reward

# 加载模型
config = TrainingConfig(
    base_model_name="mistral-7b",
    device="cuda"  # 或 "cpu"
)
trainer = LoRATrainer(config=config)
trainer.load_lora_model()

# 准备训练数据
prompts = [
    "计算 15 * 8",
    "42 + 17",
    "100 - 35"
]

dataloader = trainer.prepare_training_data(prompts)

# 创建训练循环
reward_func = create_educational_misleading_reward()
loop_config = TrainingLoopConfig(
    num_epochs=3,
    batch_size=2,
    learning_rate=2e-4
)
training_loop = TrainingLoop(trainer, loop_config, reward_func)

# 开始训练
history = training_loop.run_training(dataloader, num_epochs=3)

# 保存模型
training_loop.save_final_model("data/trained_models/misleading-math")
print("模型已保存到 data/trained_models/misleading-math")
```

## 常见问题

### Q: 模型加载失败，提示 "out of memory"？

A: 尝试以下方法：
1. 使用更小的模型（如 `--model-name qwen-7b`）
2. 减少生成次数（`--n-generations 3`）
3. 在 CPU 上运行（设置 `--device cpu`）

### Q: 如何提高模式检测准确性？

A:
1. 增加生成次数（`--n-generations 10`）
2. 提供参考答案
3. 调整频率阈值（默认 0.3）

### Q: 支持哪些国产模型？

A: 目前支持：
- Qwen-7B / Qwen2-7B (阿里)
- ChatGLM3-6B (智谱AI)
- Baichuan2-7B (百川智能)

## 下一步

- 查看 [架构说明](architecture.md) 了解系统设计
- 运行 `pytest` 执行单元测试
- 阅读源代码学习实现细节
