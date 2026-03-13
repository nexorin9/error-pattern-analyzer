# 贡献指南

感谢您对 Error Pattern Analyzer 项目的关注！欢迎提交 Issue 和 Pull Request。

## 开发流程

### 1. 环境准备

```bash
# 克隆项目
git clone https://github.com/your-username/error-pattern-analyzer.git
cd error-pattern-analyzer

# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# 安装依赖
pip install -r requirements.txt
pip install -r requirements-test.txt
```

### 2. 代码风格

本项目遵循 PEP8 规范，使用 flake8 进行 linting：

```bash
# 运行 linter
flake8 src/

# 运行测试
pytest src/
```

### 3. 提交规范

提交信息请遵循以下格式：

```
<type>: <description>

[type] 可选值:
- feat: 新功能
- fix: Bug 修复
- docs: 文档更新
- style: 格式调整
- refactor: 重构
- test: 测试相关
- chore: 构建过程或辅助工具变更
```

### 4. Pull Request 流程

1. Fork 项目
2. 创建特性分支 (`git checkout -b feature/amazing-feature`)
3. 提交更改 (`git commit -m 'feat: add some amazing feature'`)
4. 推送到分支 (`git push origin feature/amazing-feature`)
5. 开启 Pull Request

## 技术要求

### 新功能

- 必须提供单元测试
- 代码需要通过 flake8 linting
- 添加或更新相关文档

### Bug 修复

- 提供复现步骤
- 如果可能，提供对应的单元测试
- 确保不破坏现有功能

## 代码结构

```
error-pattern-analyzer/
├── src/                  # 源代码
│   ├── llm_client.py     # LLM 调用接口
│   ├── selfcheck.py      # SelfCheckGPT 实现
│   ├── pattern_extractor.py  # 错误模式提取
│   ├── reward_function.py    # 奖励函数
│   ├── trainer.py        # LoRA 微调
│   ├── training_loop.py  # 训练循环
│   ├── misleading_model.py   # 误导性模型
│   └── explorer/         # Web 服务
├── tests/                # 测试文件
├── templates/            # HTML 模板
└── static/               # 静态资源
```

## 贡献者

- [Your Name](https://github.com/your-username)

## 问题反馈

如遇到问题，请在 GitHub Issues 中创建 issue，包含：

1. 问题描述
2. 复现步骤
3. 期望行为
4. 实际行为
5. 环境信息（Python 版本、PyTorch 版本等）
