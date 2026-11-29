# AgriVLM — 作物病虫害多模态诊断与农技问答模型

> 能训练、能评估、能上线的多模态垂直模型项目。

## 项目结构

```
.
├── README.md
├── requirements.txt
├── config/                    # 全局配置
│   ├── config.yaml            # 主配置文件
│   └── prompt_templates.yaml  # Prompt 模板
├── data/                      # 数据目录（不入库）
│   ├── raw/                   # 原始数据
│   │   ├── images/
│   │   ├── text/
│   │   └── image_text_pairs/
│   └── processed/             # 处理后数据
│       ├── train.jsonl
│       ├── val.jsonl
│       └── test.jsonl
├── src/
│   ├── __init__.py
│   ├── data/                  # 数据工程
│   │   ├── __init__.py
│   │   ├── collect.py         # 数据采集/下载
│   │   ├── clean.py           # 图像/文本清洗
│   │   ├── annotate.py        # 标注工具
│   │   └── format.py          # 统一 JSON 格式转换
│   ├── stage0/                # 领域继续预训练
│   │   ├── __init__.py
│   │   ├── pretrain.py        # 农业文本因果语言建模
│   │   └── data_mixer.py     # 数据配比/打包
│   ├── stage1/                # CLIP 式图文对齐
│   │   ├── __init__.py
│   │   ├── clip_align.py      # InfoNCE 对比学习
│   │   ├── negatives.py       # 硬负样本挖掘
│   │   └── eval_retrieval.py  # 图文检索评估
│   ├── stage2/                # 多模态 SFT
│   │   ├── __init__.py
│   │   ├── sft.py             # LoRA/QLoRA 微调
│   │   ├── projector.py       # LLaVA 式 MLP 对齐
│   │   └── eval_diagnosis.py  # 诊断评估
│   ├── stage3/                # 偏好对齐
│   │   ├── __init__.py
│   │   ├── dpo.py             # DPO 训练
│   │   ├── orpo.py            # ORPO 训练
│   │   └── ppo_compare.py     # PPO 对比实验（可选）
│   ├── stage4/                # RAG + Prompt + 评估
│   │   ├── __init__.py
│   │   ├── rag.py             # 多模态 RAG 管线
│   │   ├── prompt_engine.py   # Prompt 工程
│   │   ├── safety.py          # 安全校验/拒答
│   │   └── eval_full.py       # 完整评估矩阵
│   └── utils/
│       ├── __init__.py
│       ├── logging.py         # 日志
│       ├── metrics.py         # 通用指标
│       └── seed.py            # 随机种子
├── deploy/
│   ├── api/                   # FastAPI 服务
│   │   ├── main.py
│   │   ├── routes.py
│   │   ├── schemas.py
│   │   └── middleware.py
│   ├── vllm/                  # vLLM 部署配置
│   │   ├── serve.py
│   │   └── docker-compose.yml
│   └── frontend/              # 前端 Demo
│       ├── index.html
│       ├── app.js
│       └── style.css
├── eval/                      # 评估脚本与报告
│   ├── run_benchmark.py       # 一键跑完整评估
│   ├── ablation.py            # 消融实验
│   └── reports/               # 评估报告输出
├── notebooks/                 # 分析 notebook
│   └── 01_data_exploration.ipynb
├── scripts/
│   ├── 00_setup.sh            # 环境初始化
│   ├── 01_collect_data.sh     # 阶段 0：数据采集
│   ├── 02_clean_data.sh      # 阶段 1：数据清洗
│   ├── 03_stage0_pretrain.sh # 阶段 2：领域预训练
│   ├── 04_stage1_clip.sh     # 阶段 3：CLIP 对齐
│   ├── 05_stage2_sft.sh      # 阶段 4：多模态 SFT
│   ├── 06_stage3_dpo.sh      # 阶段 5：DPO/ORPO
│   ├── 07_stage4_rag.sh      # 阶段 6：RAG + 评估
│   └── 08_deploy.sh          # 阶段 7：部署
└── tests/
    ├── test_data_format.py
    ├── test_metrics.py
    └── test_safety.py
```

## Docker 快速开始（推荐）

```bash
# 构建镜像
docker build -t agrivlm .

# 数据工程
docker compose up -d data

# 按阶段训练（每个阶段跑完即退出）
docker compose up -d stage0    # 领域预训练（可选）
docker compose up -d stage1    # CLIP 对齐
docker compose up -d stage2    # 多模态 SFT
docker compose up -d stage3    # DPO
docker compose up -d stage4    # RAG + 评估

# 启动推理服务（常驻）
docker compose up -d api       # http://localhost:8000
docker compose up -d frontend  # http://localhost:3000
docker compose up -d redis    # 缓存

# 查看日志
docker compose logs -f stage2
```

## 原生运行（不用 Docker）

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 按阶段执行
bash scripts/01_collect_data.sh    # 数据采集
bash scripts/02_clean_data.sh      # 数据清洗
bash scripts/03_stage0_pretrain.sh # 领域预训练（可选）
bash scripts/04_stage1_clip.sh     # CLIP 图文对齐
bash scripts/05_stage2_sft.sh      # 多模态 SFT
bash scripts/06_stage3_dpo.sh     # DPO/ORPO
bash scripts/07_stage4_rag.sh     # RAG + 评估
bash scripts/08_deploy.sh          # 部署
```

## 技术路线

```
Stage 0: 领域继续预训练（Qwen2.5-1.5B，2-5 亿 token）
   ↓
Stage 1: CLIP 图文对比对齐（SigLIP + Chinese-CLIP，5-10 万对）
   ↓
Stage 2: 多模态 SFT（Qwen2.5-VL-7B，LoRA/QLoRA，2-5 万指令）
   ↓
Stage 3: 偏好对齐（DPO/ORPO，2000-5000 偏好对）
   ↓
Stage 4: 多模态 RAG + Prompt 工程 + 评估矩阵
   ↓
FastAPI + vLLM 部署，Web 前端 Demo
```

## 目标指标

| 指标 | 目标 |
|---|---|
| 田间图像 Top-1 | ≥ 85% |
| 田间图像 Top-5 | ≥ 95% |
| 图文检索 Recall@5 | ≥ 90% |
| 问答事实准确率 | ≥ 85% |
| 引用准确率 | ≥ 90% |
| 高风险农药建议有依据率 | 100% |
| 无依据回答率 | ≤ 5% |
| P95 延迟（7B + vLLM） | ≤ 3s |
| 综合提升（vs zero-shot） | ≥ 15pp |
