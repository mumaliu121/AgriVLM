# CLAUDE.md — AgriVLM 项目现状

> 本文件记录项目当前状态、进度、已知问题和下一步行动，供 Claude Code 后续会话快速恢复上下文。

## 项目定位

作物病虫害多模态诊断与农技问答模型（AgriVLM），覆盖：
- 多模态数据（PlantVillage 30,247 张）
- CLIP 图文对齐（Stage 1，已完成）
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
│   ├── stage1/                 # ✅ CLIP 对齐完成（DVC 管理 checkpoint）
│   ├── stage2/sft.py           # ✅ SFT 已完成
│   ├── stage3/                 # ✅ DPO（偏好对生成 + QLoRA 训练）
│   └── stage4/                 # 🔄 RAG 文本索引已通，图像分支待接入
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
- **Stage 4 RAG 索引 + 多样化评估（2026-12-05）**
  - `src/stage4/build_rag_index.py`：sentence-transformers(all-MiniLM-L6-v2) + faiss-cpu 建 73 chunks 向量索引
  - `src/stage4/eval_diverse.py`：25 类多样测试集，Top-1 准确率 0.840 (42/50)，平均延迟 21.5s
  - 注：MiniLM 为英文模型，对中文 query 检索精度有限；检索 top-1 分数 ~0.5-0.7
  - 产物：`checkpoints/stage4/knowledge_index/{index.faiss, chunks.json, meta.json}`
- **Stage 1 CLIP 图文对齐完成（2026-12-05）**
  - 方案：冻结 CLIP ViT-B/32 双塔（bf16，显存约 1.5GB）+ 可学习温度 + 512-d 投影头，可训练参数 0.53M
  - 损失：多正样本对称 InfoNCE（同一文本模板的样本互为正样本，避免同类图像被当作负样本）
  - 数据：30,247 图文对 / 25 类（作物 × 病害），bs=64，3 epochs × 472 步，单卡约 17 分钟
  - 结果：loss 4.16 → 1.51；批内命中率 0.960 / 0.986 / 0.990；训练集抽样图文检索 Top-1 **0.990**
  - 关键修复：`image` 字段相对 `data/raw`，原代码按 `data/raw/images/plant_village` 拼接，导致图片全部回落黑图（loss 恒为 log64、命中率 1/64）；现自动探测根目录，缺失率 >5% 直接报错
  - 输出：`checkpoints/stage1/clip_align_final.pt`（2MB，DVC 管理；含 image_proj / text_proj / logit_scale / label2id）

### 🔄 当前 — Stage 4 多模态 RAG + 部署准备
- 把 Stage 1 图像投影接入 RAG 的图像检索分支（当前仍是占位）
- 划分独立验证集，避免检索/诊断准确率只在训练数据上统计

### ⏳ 待执行
| 阶段 | 入口 | 说明 |
|---|---|---|
| Stage 4 多模态 RAG | `run_stage4.py` | 文本检索已通，图像分支待接入 Stage 1 |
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
6. **评估 prompt 单一**：`src/stage4/eval.py` 固定症状描述 + temperature=0；已补 `eval_diverse.py` 的 25 类测试集，但 `--n 50` 为有放回抽样，指标偏乐观
7. **Git 不在默认 PATH**：本机 Git 位于 `D:\BaiduNetdiskDownload\软件\git\Git`，已写入用户 PATH；新终端生效
8. **无独立验证集**：Stage 1 检索准确率 0.990 为训练集抽样，Stage 4 诊断 0.840 也来自训练分布；需划分 held-out 后再报泛化指标
9. **RAG embedding 为英文 MiniLM**：中文 query 检索 top-1 分数仅 0.5-0.7，中文场景建议换 BGE-M3 / text2vec

## 下一步行动

```
1. ~~运行 python run_stage2.py 完成 Stage 2 SFT~~ ✅ 已完成 (2026-12-03)
2. ~~运行 python run_stage3.py 完成 DPO~~ ✅ 已完成 (2026-12-04)
3. ~~构建 RAG 索引 + 多样化评估~~ ✅ 已完成 (2026-12-05)：73 chunks，诊断 Top-1 0.840
4. ~~Stage 1 CLIP 图文对齐~~ ✅ 已完成 (2026-12-05)：检索 Top-1 0.990（训练集抽样）
5. 下一步：Stage 1 图像塔接入 RAG 图像检索；划分 held-out 验证集；部署 vLLM + FastAPI
```

## GitHub 状态

```
远程:  https://github.com/mumaliu121/AgriVLM.git
分支:  main
  82ee5e7  feat(stage1)  CLIP 图文对齐（冻结双塔 + 多正样本 InfoNCE）
  640af29  feat(stage4)  RAG 向量索引 + 多样化评估接入
  c791a81  docs         Stage 0/3 完成，Stage 4 评估起步
  4623c59  feat(stage4)  组合推理评估 + 知识库生成
  0ee7475  feat(stage3)  2000 条 DPO 偏好对 + QLoRA 训练
  dc71070  feat(stage0)  4bit QLoRA 领域预训练
  93a4fc7  chore         忽略模型/缓存/中间检查点
  3ff193d  Stage 2 SFT 完成 + DVC 管理
  cf289b7  数据整理 (PlantVillage → SFT/CLIP)
  34ee578  DVC 数据管理
  99bc3a9  各阶段入口
  13f1a8a  项目骨架
本地保留（未提交）:
  - models/ 本地权重、checkpoints 权重（已 ignore，DVC 指针入库）
  - exp4/、实验四 docx、_exp4* 等无关文件（.git/info/exclude）
  - requirements-before-fix.txt
```

> Git 可执行文件：`D:\BaiduNetdiskDownload\软件\git\Git\cmd\git.exe`，已加入用户 PATH。
> DVC 远端：`.dvc/config` 中的 `local_remote` → `../dvc-cache`，`dvc push` 只推本地缓存，不上 GitHub。
