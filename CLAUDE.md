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
│   └── stage4/                 # ✅ 多模态 RAG + 评估（图像分支已接入）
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
  - `build_rag_index.py`：BGE-small-zh + FAISS，730 条知识 → 73 chunks；中文问句→知识 hit@5 1.000
  - 图像分支：Stage 1 分类（25 类）→ 按作物/病害过滤知识块，图像→知识 hit@5 1.000（含别名对齐）
  - `eval_pipeline.py`：Stage1 + RAG + LLM 三层指标，输出 `eval/reports/stage4_eval.json`
- **Stage 1 CLIP 图文对齐完成（2026-12-05）**
  - 方案：冻结 CLIP ViT-B/32 双塔（bf16，约 1.5GB）+ 可学习温度 + 512-d 投影头，0.53M 可训练参数
  - 损失：多正样本对称 InfoNCE（同一文本模板互为正样本）
  - 数据：训练集 27,224 图文对 / 25 类，bs=64，3 epochs × 425 步，约 16 分钟
  - 结果：**held-out 3,023 张 Top-1 0.9874、Top-5 1.0000、macro-F1 0.9774**（此前 0.990 是训练集内数字）
  - 关键修复：`image` 字段相对 `data/raw`，原代码拼错根目录导致全部黑图（loss 恒 log64）；现自动探测 + 缺失率 >5% 报错
  - 输出：`checkpoints/stage1/clip_align_final.pt`（2MB，DVC）
- **A/B 收尾完成（2026-12-05）**
  - A：独立验证集、多模态 RAG 闭环、中文 BGE 检索、评估矩阵、PromptEngine/Safety 链路
  - B：合并 SFT+DPO → `checkpoints/merged_agrivlm`（2.88GB，DVC）；FastAPI lifespan 单例；前端联调；vLLM 启动器（Windows 回退 transformers）
  - 端到端冒烟通过：`/health`、`/`、`/diagnose`、`/qa` 均 200，柑橘黄龙病样例诊断正确
  - LLM 诊断 0.800（20 条中文 prompt），P95 ≈ 20s
- **A/B 二次收尾（2026-12-06）**
  - SFT held-out：`make_sft_split.py` 按 (crop,disease) 切 607 测试 prompt / 5442 训练；`sft.py` + `run_stage2.py --exclude` 已支持排除
  - 安全三档：`no_pesticide/grounded/ungrounded`；登记库 23 种 + 别名 + KB 词表；泛化短语不再误判 high（低风险 13/20）
  - 跨作物：文本块 crop 不符降权 0.4，图像证据优先；新增 `image_hint` 把 Stage1 分类转中文提示，相似度≥0.5 时要求诊断一致
  - KB 扩到 25 类：730 → 1230 条 / 111 chunks（索引已重建）
  - held-out 评估改为**图像模式**（原纯文本 prompt 无症候，0.2 无效）：20 条 acc 0.70、low 13/high 7
  - 4bit：显存 2.95GB → 1.1GB（省 63%），但 3060 上更慢（19.5s vs 14.9s），只省显存不提速
- **严格 held-out SFT 重训完成（2026-12-06）**
  - `--exclude` 剔除 607 条测试 prompt，5,442 条训练；3 epochs × 2,043 步，6h10m，final loss 0.0153
  - 数据管线优化：定长预 padding + 4 workers + tokenize 缓存，12.8 → 约 10.3 s/step（512 padding 仍偏大，数据 max 238）
  - 产物：`checkpoints/stage2_exclude/final`（DVC）、`checkpoints/merged_agrivlm_heldout`（2.88GB，DVC）
  - held-out 图像模式 20 条：**acc 0.750**（旧 0.700），P95 23.9s，risk low 10 / high 10
- **Docker 容器集合重建（2026-12-06）**
  - 本机 Docker Hub 不可达，改用本地基础镜像 `python:3.11-slim` / `redis:7.2`，不拉取
  - `agrivlm/api:0.3`：torch 2.6 cu124 + transformers 5.17（固定，避免 JIT kernel）；容器内 `torch.cuda.is_available()=True`
  - compose：api(8000) + frontend(3000) + redis(6379)；`/health`、`/diagnose`、`/qa` 冒烟通过
  - `agrivlm/vllm:0.3`：vLLM 0.8.5 + transformers 4.51.3，6GB 参数 `max-model-len 512 / 0.92 / enforce-eager`，实测 100 tokens ≈ 2s
  - 修复：transformers 5.x 的 `extra_special_tokens` list 与 `chat_template.jinja` 已由 merge 脚本转换为 vLLM 可读格式

### 🔄 当前 — 可交付 Demo 已完成，进入优化
- 严格 held-out SFT 已完成（0.750）；DPO 仍待基于新 SFT 重训
- 推理提速：Docker vLLM 已达 ~2s/100 tokens；原生 transformers 仍 12–25s
- 安全长尾：登记库继续补常见商品名（阿米西达等）

### ⏳ 待执行
| 阶段 | 入口 | 说明 |
|---|---|---|
| DPO 重训 | `run_stage3.py` | 基于新 SFT 重新生成偏好对/训练，消除次要泄漏 |
| 推理加速 | `deploy/vllm/serve.py` | Linux/WSL2，目标 P95 < 5s |
| 知识库均衡 | `src/stage4/generate_pairs.py` | 25 类已覆盖，部分类别模板偏少 |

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
6. **评估口径**：以 `eval_pipeline.py` 为准（held-out 图像模式，20 条，报告 `eval/reports/stage4_eval_heldout.json`），严格 held-out 准确率 **0.750**
7. **Git 不在默认 PATH**：本机 Git 位于 `D:\BaiduNetdiskDownload\软件\git\Git`，已写入用户 PATH；新终端生效
8. **LLM held-out 已严格**：SFT 已用 `--exclude` 剔除 607 条重训，0.750 为严格 held-out；DPO 仍复用旧 SFT 输出的合成偏好对，属次要泄漏
9. **推理延迟**：单条约 12–25s；held-out 20 条 P95 23.9s；连续长跑会降频到 ~69s；4bit 省显存不提速（19.5s vs 14.9s）
10. **安全三档已降误报**：no_pesticide / grounded → low，确无依据 → high；登记库 23 种 + KB 词表，长尾商品名仍会漏
11. **跨作物串味已缓解**：文本块 crop 不符降权 0.4 + 图像优先 + Stage1 提示；crop 填错时仍可能影响文本证据
12. **Docker 已可用（避开 Hub）**：基于本地 `python:3.11-slim` / `redis:7.2` 构建 `agrivlm/api:0.3` 与 `agrivlm/vllm:0.3`，容器内 GPU、API 冒烟、vLLM 生成均实测通过；Hub 仍不可达，新基础镜像需离线导入
13. **知识库覆盖**：已扩到 25 类 / 1230 条 / 111 chunks，但部分类别模板很少，分布不均衡
14. **faiss 中文路径**：`faiss.write_index(str(path))` 在中文目录会失败，已改用 `serialize_index` 写字节

## 下一步行动

```
1. ~~运行 python run_stage2.py 完成 Stage 2 SFT~~ ✅ 已完成 (2026-12-03)
2. ~~运行 python run_stage3.py 完成 DPO~~ ✅ 已完成 (2026-12-04)
3. ~~构建 RAG 索引 + 多样化评估~~ ✅ 已完成 (2026-12-05)
4. ~~Stage 1 CLIP 图文对齐~~ ✅ 已完成 (2026-12-05)：held-out Top-1 0.9874
5. ~~A/B 收尾 + 端到端服务~~ ✅ 已完成 (2026-12-05)：图像→知识 hit@5 1.000，API 冒烟通过
6. ~~安全三档 / 跨作物降权 / KB 25 类 / 4bit / held-out 图像评估~~ ✅ 已完成 (2026-12-06)
7. 下一步：基于新 SFT 重训 DPO；Linux + vLLM 实测提速；补长尾农药商品名
```

## GitHub 状态

```
远程:  https://github.com/mumaliu121/AgriVLM.git
分支:  main
  36d1835  chore(deploy)   容器切到严格 held-out 合并模型
  7e3b3b6  chore(dvc)     严格 held-out SFT adapter 与合并模型
  cbdc17a  feat(deploy)  4bit 后端 + API 图像提示 + 提速冒烟
  44cabbe  feat(docker)  容器集合重建 + 可选 vLLM 服务
  e19341f  feat(stage4)  安全三档 + 跨作物降权 + KB 25 类
  afd31af  feat(stage2)  SFT held-out 划分 + --exclude
  efd569d  feat(deploy)  合并模型 + FastAPI 服务 + 前端联调
  b8d942e  feat(stage4)  多模态 RAG 闭环 + 中文 BGE + 评估矩阵
  0e48f58  feat(stage1)  分层 held-out + 独立检索评估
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
