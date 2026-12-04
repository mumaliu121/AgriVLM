# CLAUDE.md — AgriVLM 项目现状

> 本文件记录项目当前状态、进度、已知问题和下一步行动，供 Claude Code 后续会话快速恢复上下文。

## 项目定位

作物病虫害多模态诊断与农技问答模型（AgriVLM），覆盖：
- 多模态数据（PlantVillage 30,247 张）
- CLIP 图文对齐（Stage 1，代码就绪）
- LLM SFT/DPO（Stage 2-3，已完成）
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
│   ├── stage0/                 # 领域预训练（QLoRA 冒烟通过）
│   ├── stage1/                 # CLIP 对齐（代码就绪，未跑）
│   ├── stage2/sft.py           # ✅ SFT 已完成
│   ├── stage3/                 # ✅ DPO（偏好对生成 + QLoRA 训练）
│   └── stage4/                 # 🔄 评估 + 知识库生成（RAG 索引待做）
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
- 项目骨架已推送到 GitHub `mumaliu121/AgriVLM`
- PlantVillage 30,247 张图像已解析为 4 种训练数据
- 本地模型缓存 `models/Qwen2.5-1.5B-Instruct/` 就绪（约 3GB，不进 Git）
- **Stage 0 领域预训练冒烟通过（2026-12-03）**
  - 生成 40 条农业文本 → `data/processed/stage0_mixed.jsonl`
  - 4bit QLoRA，8 chunks × 512，1 step，train_loss 0.7115
  - 输出 `checkpoints/stage0/final/`（adapter 16.7MB，仅本地）
- **Stage 2 SFT 完成（2026-12-03）**
  - 3 epochs × 2271 steps，耗时 4h11m
  - 平均 loss 0.093，末期 loss ~0.015，收敛正常
  - 输出：`checkpoints/stage2/final/`（adapter 70.5MB，DVC 管理）
- **Stage 3 DPO 完成（2026-12-04）**
  - `src/stage3/generate_pairs.py` 生成 2000 条偏好对（25 类病害；rejected 覆盖漏诊 / 错剂量 / 不安全建议）
  - 训练：4bit 基座 + 合并 Stage 2 adapter + 追加 DPO LoRA
  - 1 epoch × 125 steps（batch 2），约 10 分钟
  - step 100：loss 0.463，rewards/accuracies 0.957
  - 输出：`checkpoints/stage3/final/`（adapter 8.3MB，DVC 管理）
- **Stage 4 评估起步（2026-12-04）**
  - `src/stage4/eval.py`：基座 + SFT + DPO 组合推理，已产出 50 条预测（`eval/reports/`，不入库）
  - `src/stage4/generate_kb.py`：由病害知识库生成 RAG 文档

### 🔄 当前 — Stage 4 RAG + 评估
- 用 `kb_plant_disease.jsonl` 建向量索引并接入 RAG
- 补齐评估指标：诊断准确率 / 安全违规率 / 平均延迟

### ⏳ 待执行
| 阶段 | 入口 | 说明 |
|---|---|---|
| Stage 4 RAG | `run_stage4.py` | 知识库已生成，索引与接入待做 |
| Stage 1 CLIP | `run_stage1.py` | 代码就绪，未跑 |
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
6. **评估 prompt 单一**：`src/stage4/eval.py` 目前用固定症状描述 + temperature=0，50 条预测完全相同；需换成多样化测试集才能算准确率
7. **Git 不在默认 PATH**：本机 Git 位于 `D:\BaiduNetdiskDownload\软件\git\Git`，已写入用户 PATH；新终端生效

## 下一步行动

```
1. ~~运行 python run_stage2.py 完成 Stage 2 SFT~~ ✅ 已完成 (2026-12-03)
2. ~~运行 python run_stage3.py 完成 DPO~~ ✅ 已完成 (2026-12-04)
3. 构建 RAG 索引：kb_plant_disease.jsonl → 向量库，接入 Stage 4
4. 设计多样化评估集，统计诊断准确率 / 安全违规率 / 平均延迟
5. checkpoints 与 dpo_pairs.jsonl 已加 DVC 元数据，待配置远端存储后 dvc push
```

## GitHub 状态

```
远程:  https://github.com/mumaliu121/AgriVLM.git
分支:  main
  4623c59  feat(stage4)  评估 + RAG 知识库生成
  0ee7475  feat(stage3)  2000 条 DPO 偏好对 + QLoRA 训练
  dc71070  feat(stage0)  4bit QLoRA 领域预训练
  93a4fc7  chore         .gitignore 忽略模型/缓存/中间检查点
  3ff193d  Stage 2 SFT 完成 + DVC 管理
  56c99ce  .gitignore 清理
  cf289b7  数据整理 (PlantVillage → SFT/CLIP)
  34ee578  DVC 数据管理
  99bc3a9  各阶段入口
  13f1a8a  项目骨架
本地保留（未提交）:
  - models/ 本地权重（已 ignore）
  - exp4/、实验四 docx、_exp4* 等无关文件（.git/info/exclude）
  - requirements-before-fix.txt
```

> Git 可执行文件：`D:\BaiduNetdiskDownload\软件\git\Git\cmd\git.exe`，已加入用户 PATH。
