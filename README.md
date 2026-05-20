# Post-Training Coder

Qwen3.6-27B Post-Training 数据集构建与模型微调流水线。

## 项目结构

```
├── pipeline/          # Python 核心流水线 (解析/预处理/评分/增强)
├── scripts/           # Shell 脚本与工具
│   └── test/          # 模型测试脚本
├── config/            # 配置文件 (Ollama Modelfile 等)
├── skills/            # Claude Code skill 包
├── data/              # 数据目录 (不纳入版本控制)
│   ├── raw/           #   原始采集数据
│   ├── output/        #   流水线输出
│   ├── augmented/     #   增强数据
│   └── mixed/         #   混合训练/验证/测试集
└── logs/              # 运行日志
```

## 流水线概览

```
采集 → 解析 → 预处理 → 质量评分 → 重写/增强 → 混合 → 训练 → GGUF转换 → 量化 → 部署
```

## 快速开始

```bash
# 查看流水线会执行哪些步骤
bash scripts/posttrain.sh --dry-run

# 解析原始数据
python3 pipeline/pipeline_v2.py

# 预处理
python3 pipeline/preprocess.py

# 质量评分
python3 pipeline/quality_pipeline.py --stage score
```
