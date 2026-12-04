# CLAUDE.md — AgriVLM 项目现状

> 本文件记录项目当前状态、进度、已知问题和下一步行动，供 Claude Code 后续会话快速恢复上下文。

## 项目定位

作物病虫害多模态诊断与农技问答模型（AgriVLM），覆盖：
- 多模态数据（PlantVillage 30,247 张）
- CLIP 图文对齐（Stage 1，代码就绪）
- LLM SFT/DPO（Stage 2-3，当前正在执行）
- 多模态 RAG + 评估（Stage 4）
- FastAPI + vLLM 部署

## 仓库结构

```
.
├── models/                     # 本地模型缓存（不进 Git）
│   └── Qwen2.5-1.5B-Instruct/
│       ├── model.safetensors   # 2944 MB ✅
│       ├── config.json
│       ├── tokenizer.json
│       └── ...
├── data/
│   ├── raw/images/plant_village/raw/color/   # 原始图像（30,247 张）
│   └── processed/plant_village/               # 处理后数据 ✅
│       ├── manifest.json      # 30247 条全量索引
│       ├── sft_train.jsonl    # 6049 条 SFT 训练数据
│       ├── clip_pairs.jsonl   # 30247 条 CLIP 图文对
│       ├── label_map.json     # 25 类别 → ID 映射
│       └── summary.json       # 统计摘要
├── src/
│   ├── data/                   # 采集/清洗/标注/格式
│   ├── stage0/                 # 领域预训练（代码就绪，未跑）
│   ├── stage1/                 # CLIP 对齐（代码就绪，未跑）
│   ├── stage2/sft.py           # ✅ 当前正在执行的 SFT
│   ├── stage3/                 # DPO/ORPO（代码就绪，未跑）
│   └── stage4/                 # RAG + Prompt + Safety（代码就绪，未跑）
├── deploy/
│   ├── api/                    # FastAPI 服务
│   ├── frontend/               # Web 前端
│   └── vllm/serve.py           # vLLM 推理服务
├── run_stage2.py               # 当前入口
├── run_stage3.py
├── run_stage4.py
├── docker-compose.yml
├── dvc.yaml                    # DVC pipeline（数据管理）
└── params.yaml                 # 所有训练超参数
```

## 当前进度

### ✅ 已完成
- 项目骨架（58 文件）已推送到 GitHub `mumaliu121/AgriVLM`
- PlantVillage 30,247 张图像已解析为 4 种训练数据
- 本地模型缓存 `models/Qwen2.5-1.5B-Instruct/` 就绪
- **Stage 2 SFT 完成（2026-12-03）**
  - 3 epochs × 2271 steps，耗时 4h11m
  - 平均 loss 0.093，末期 loss ~0.015，收敛正常
  - 输出：`checkpoints/stage2/final/`（adapter_model.safetensors 70.5MB + tokenizer）
  - 中间检查点：`checkpoint-757`（ep1）、`checkpoint-1514`（ep2 中途）、`checkpoint-2271`（ep3）

### 🔄 当前 — 验证 + Stage 3 前置
**下一步：Stage 3 DPO**，需要偏好数据（chosen/rejected pairs）

### ⏳ 待执行
| 阶段 | 入口 | 说明 |
|---|---|---|
| Stage 3 DPO | `run_stage3.py` | 需要标注偏好数据 |
| Stage 4 RAG | `run_stage4.py` | 需要知识库文本 |
| 部署 | `scripts/08_deploy.sh` | vLLM + FastAPI |

## 环境信息

```
Python:    3.13.11 (miniconda base)
torch:     2.6.0+cu124
CUDA:      12.4, RTX 3060 6GB
transformers: 5.17.0
peft:      0.22.0
bitsandbytes: 0.50.2
datasets:  已安装
loguru:    已安装
```

**已卸载：torchaudio**（修复 transformers 导入链）

## 已知问题

1. **HF_ENDPOINT**：huggingface.co 直连超时，需要设置 `HF_ENDPOINT=https://hf-mirror.com`
2. **6GB 显存限制**：无法跑 7B 多模态 VL，Stage 2 改为 1.5B 纯文本
3. **Windows symlink 警告**：HF cache 降级模式，不影响使用
4. **ModelScope 下载中断**：`model.safetensors.incomplete` 922MB 残留，可忽略
5. **数据中图像路径**：`sft_train.jsonl` 中的 image 路径相对于 `data/raw/`，纯文本 SFT 不加载图像，Stage 4 RAG 时需要 `data/raw/images/plant_village/` 下能找到文件

## 下一步行动

```
1. ~~运行 python run_stage2.py 完成 Stage 2 SFT~~ ✅ 已完成 (2026-12-03)
2. ~~检查 checkpoints/stage2/final/ 是否有 adapter 输出~~ ✅ 已确认
3. 运行 python run_stage3.py 完成 DPO（需要偏好数据）
4. 运行 python run_stage4.py 完成 RAG + 评估
5. 提交 checkpoints 到 DVC
```

## GitHub 状态

```
远程:  https://github.com/mumaliu121/AgriVLM.git
分支:  main (5 commits)
  13f1a8a  项目骨架
  99bc3a9  各阶段入口
  34ee578  DVC 数据管理
  cf289b7  数据整理 (PlantVillage → SFT/CLIP)
  56c99ce  .gitignore 清理
本地未提交:
  - src/stage2/sft.py 修复 (3 处 bug)
  - run_stage2.py 改路径
  - models/ 目录 (不进 Git)
```
