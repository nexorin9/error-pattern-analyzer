# Error Pattern Analyzer - 系统架构说明

## 项目概述

Error Pattern Analyzer 是一个探索 LLM 幻觉模式的实验系统。系统通过多次调用开源模型，检测其系统性错误模式；进一步可以训练'故意产生固定错误'的对抗模型，用于教育目的。

## 架构设计

### 整体架构

```
┌─────────────────────────────────────────────────────────────┐
│                    Error Pattern Analyzer                   │
├─────────────────────────────────────────────────────────────┤
│  ┌──────────┐    ┌──────────────┐    ┌──────────────────┐  │
│  │   LLM    │    │SelfCheckGPT  │    │Pattern Extractor │  │
│  │ Client   │────▶│  Detection   │◀───│                    │  │
│  └──────────┘    └──────────────┘    └──────────────────┘  │
│         │              │                       │           │
│         ▼              ▼                       ▼           │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────────┐  │
│  │Local/API │    │Consistency   │    │Error Pattern     │  │
│  │Generation│    │Analysis      │    │Extraction        │  │
│  └──────────┘    └──────────────┘    └──────────────────┘  │
│                                                              │
│  ┌──────────┐    ┌──────────────┐                         │
│  │Reward    │    │ LoRA Trainer │                         │
│  │Function  │◀───▶│Training Loop │                         │
│  └──────────┘    └──────────────┘                         │
│                                                              │
│  ┌────────────────────────────────────────────────┐         │
│  │              Web API (Flask)                   │         │
│  └────────────────────────────────────────────────┘         │
└─────────────────────────────────────────────────────────────┘
```

### 核心模块

#### 1. LLM Client (`src/llm_client.py`)

**职责**: 提供统一的 LLM 调用接口

**核心功能**:
- `load_local_model()`: 加载本地量化模型 (transformers + bitsandbytes)
- `load_api_client()`: 初始化 OpenAI API 客户端
- `generate(prompt, ...)`: 文本生成
- `generate_batch(prompts)`: 批量生成

**支持的模型**:
- Mistral-7B
- Llama-3
- Qwen-7B / Qwen2-7B
- ChatGLM3-6B
- Baichuan2-7B

#### 2. SelfCheckGPT (`src/selfcheck.py`)

**职责**: 基于SelfCheckGPT的幻觉检测

**核心功能**:
- `multiple_generate(prompt, n)`: 对同一prompt生成多次
- `calculate_consistency(texts)`: 计算生成结果一致性 (Jaccard/BLEU)
- `detect_hallucination(texts, threshold)`: 基于阈值判断幻觉

#### 3. Pattern Extractor (`src/pattern_extractor.py`)

**职责**: 从多次生成中提取系统性错误模式

**核心功能**:
- `extract_error_candidates(generations, reference)`: 筛选高频率但不正确的输出
- `extract_common_pattern(candidates, prompt)`: 使用LLM分析错误共性
- `detect_error_pattern(prompt, ...)`: 完整的错误模式检测流程

#### 4. Reward Function (`src/reward_function.py`)

**职责**: 设计用于训练误导性模型的奖励函数

**核心功能**:
- `consistency_reward(generation, reference)`: 衡量一致性
- `error_bonus(generation, pattern_type)`: 对特定错误给予正向奖励
- `total_reward(...)`: 组合奖励函数

#### 5. LoRA Trainer (`src/trainer.py`)

**职责**: 使用PEFT库进行LoRA微调

**核心功能**:
- `load_lora_model()`: 加载基座模型并添加LoRA层
- `prepare_training_data(prompts)`: 从错误模式生成训练数据
- `train_misleading_model(...)`: 微调模型产生系统性错误

#### 6. Training Loop (`src/training_loop.py`)

**职责**: 实现完整的训练流程

**核心功能**:
- `train_step(batch)`: 单步训练
- `run_training(train_dataloader, num_epochs)`: 训练循环
- `save_checkpoint()`: 模型检查点保存

#### 7. Misleading Model (`src/misleading_model.py`)

**职责**: 提供误导性模型的推理接口

**核心功能**:
- `generate_misleading(prompt, ...)`: 生成误导性输出
- `set_error_profile(profile)`: 设置错误倾向

### 数据流

```
Prompt → LLM Client (multiple generations)
       ↓
SelfCheckGPT (consistency analysis)
       ↓
Pattern Extractor (error candidate selection)
       ↓
LLM Analysis (pattern identification)
       ↓
Reward Function (error scoring)
       ↓
LoRA Trainer (fine-tuning)
       ↓
Misleading Model (inference)
```

### 配置管理

项目使用环境变量进行配置：

| 变量名 | 说明 | 默认值 |
|--------|------|--------|
| `USE_LOCAL_MODEL` | 是否使用本地模型 | true |
| `MODEL_NAME` | 默认模型别名 | mistral-7b |
| `OPENAI_API_KEY` | OpenAI API 密钥 | - |
| `HF_TOKEN` | HuggingFace Token | - |

### 目录结构

```
error-pattern-analyzer/
├── src/                      # 源代码
│   ├── llm_client.py        # LLM客户端
│   ├── selfcheck.py         # SelfCheckGPT检测
│   ├── pattern_extractor.py # 错误模式提取器
│   ├── reward_function.py   # 奖励函数
│   ├── trainer.py           # LoRA训练器
│   ├── training_loop.py     # 训练循环
│   ├── misleading_model.py  # 误导性模型推理
│   └── cli.py               # CLI接口
├── data/                     # 数据文件
│   ├── error_patterns.json  # 错误模式库
│   └── prompts.json         # 提示词模板
├── docs/                     # 文档
│   └── architecture.md      # 架构说明
├── examples/                 # 示例
│   └── math-questionnaire.csv
├── templates/                # Web模板
│   ├── index.html
│   └── comparison.html
└── requirements.txt         # 依赖
```

## 技术栈

- **深度学习**: PyTorch, Transformers, PEFT (LoRA)
- **Web框架**: Flask
- **测试**: pytest
- **量化**: BitsAndBytes (4-bit quantization)

## 扩展性设计

1. **模型注册表**: 通过 `ModelRegistry` 类轻松添加新模型
2. **错误模式库**: 支持从JSON文件加载预定义错误模式
3. **奖励函数**: 可组合的奖励函数设计，便于扩展新的评分策略
4. **CLI接口**: 统一的命令行接口，支持插件式扩展
