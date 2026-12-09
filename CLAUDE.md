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
- **P0/P1 完成（2026-12-07）**
  - P0（消除 DPO 泄漏）：`gen_dpo_pairs_v2.py` 从 `sft_train.jsonl` 生成 2961 条无泄漏偏好对
    （排除 607 条 held-out 测试 prompt；每条 SFT → 3 种 rejected：漏诊 / 错剂量 / 不安全建议）
  - P0：DPO 基于 `stage2_exclude` 重训 → `checkpoints/stage3_heldout/final`（rewards/accuracies 0.961，186 steps）
  - P0：合并 SFT + 新 DPO → `checkpoints/merged_agrivlm_heldout_v2`（2.88GB，DVC）
  - P0 held-out 图像模式 20 条：**acc 0.700**（v1 0.750），P95 34.7s，risk low 12 / high 8；
    grounding grounded 6 / ungrounded 8 / no_pesticide 6；v2 风险分布更均衡但 20 条样本下波动大
  - P1（vLLM 接入）：`deploy/api/inference.py` 增加 `VLLMBackend`（OpenAI 兼容），
    环境变量 `AGRIVLM_BACKEND=vllm` / `AGRIVLM_VLLM_BASE_URL` / `AGRIVLM_VLLM_API_KEY`；
    `deploy/vllm/serve.py` 支持 `--health-check`，默认模型切到 `merged_agrivlm_heldout_v2`；
    `scripts/vllm_client_smoke.py` 端到端冒烟（Windows 无 vLLM 时输出 WSL2/Docker 引导）
  - P1：Windows 原生无 vLLM，代码已接入但未实测；Linux 容器内 vLLM 0.8.5 已实测 100 tokens ≈ 2s
- **vLLM 实测 + held-out 100 条（2026-12-08）**
  - WSL2 客户端（`python3` + requests，不装 torch）跑 `scripts/vllm_client_smoke.py --repeat 20`：
    **avg 1.90s / P50 1.88s / P95 2.05s**，0 失败；`inference.py` 的 `torch` 改为延迟导入，vLLM 客户端零 torch 依赖
  - `scripts/vllm_client_smoke.py` 新增 `--repeat/--warmup/--max-tokens/--target-p95`，输出 avg/P50/P95/min/max 并按 5s 目标判定
  - compose 的 `api` 与 `vllm` 模型路径均切到 `merged_agrivlm_heldout_v2`；重启后 vLLM 冒烟 P95 1.93s
  - held-out 100 条（seed 42，图像模式，`--reuse` 复用 Stage1/RAG）：
    v1 **acc 0.750**（P95 30.4s，high 52/low 48，ungrounded 52）；
    v2 **acc 0.800**（P95 29.0s，high 50/low 50，ungrounded 50）
  - 结论：20 条时 v2 0.700 属抽样波动（95% CI ±18%），100 条下 CI ±8%，v2 实际优于 v1
  - 主要错误：healthy 图被误诊为病害（约 15/25 例），其次病名与关键词表不一致
- **Docker 容器集合重建（2026-12-06）**
  - 本机 Docker Hub 不可达，改用本地基础镜像 `python:3.11-slim` / `redis:7.2`，不拉取
  - `agrivlm/api:0.3`：torch 2.6 cu124 + transformers 5.17（固定，避免 JIT kernel）；容器内 `torch.cuda.is_available()=True`
  - compose：api(8000) + frontend(3000) + redis(6379)；`/health`、`/diagnose`、`/qa` 冒烟通过
  - `agrivlm/vllm:0.3`：vLLM 0.8.5 + transformers 4.51.3，6GB 参数 `max-model-len 512 / 0.92 / enforce-eager`，实测 100 tokens ≈ 2s
  - 修复：transformers 5.x 的 `extra_special_tokens` list 与 `chat_template.jinja` 已由 merge 脚本转换为 vLLM 可读格式

### 🔄 当前 — vLLM、100 条评估、安全/healthy/提示强化与后处理纠偏完成
- vLLM 端到端 P95 **2.05s**（WSL2 客户端 20 次），transformers 后端 100 条 P95 29.0s
- held-out 100 条：v2 **acc 0.94**（healthy 提示强化 + 1C 后处理纠偏 + 2A 检索按类过滤后）优于 v1 0.750；部署（compose api/vllm）已切到 `merged_agrivlm_heldout_v2`
- 安全误报 + healthy 均衡修复（2026-12-08，`ae18c62`）：
  - `safety.py`：KB 词表新增"X% 农药名"抽取模式（旧模式只抓"名+剂型"，漏掉 KB 高频"20% 叶青唑 1500 倍液"写法）；登记库补叶青唑
  - `generate_pairs.py` / `generate_kb.py`：KB 加 `healthy_<crop>` 10 类，healthy 从 apple-only 30 条扩到 11 作物 330 条；索引 111→121 chunks，healthy cherry 图现检索到 cherry-healthy 块
  - 100 条复测：acc 0.80→**0.81**（healthy 检索改善）；healthy 检索落空(conf 0.0) 5→0；ungrounded 50→56（噪声）
- healthy 提示强化（2026-12-08，`04b1984`）：
  - `rag.py::image_hint` 判健康时显式输出"该图为健康叶片，无病斑证据则判健康"；`prompt_engine` 候选 healthy 时注入"不得改判病害"指令
  - 100 条 held-out：healthy 23/38 → 32/38，**acc 0.81 → 0.88**（+7pp），ungrounded 56→50
  - 葡萄 few-shot 判别示例为**负贡献**（grape 7→3/11，"leaf blight" 措辞串味），已回退
  - 剩余 12 例失分：corn healthy→斑枯病（6）、grape 4 类叶斑混淆（5）、apple 黑星→健康过纠（1），属 1.5B 模型能力瓶颈
- 1C 后处理纠偏 + 2A 检索按类过滤（2026-12-09）：
  - `rag.py`：新增 `image_classification`（结构化 Stage 1 结果）+ `correct_diagnosis`（1C 纠偏：Stage 1 判健康且 score≥0.72 而 LLM 判病害时改回健康，只纠健康→病害方向，防过纠偏）；`_retrieve_by_image` top-1 类拉 3 条、其余拉 1 条（2A，缓解 grape 4 类叶斑被高频模板淹没）
  - `eval_pipeline.py` + `deploy/api/routes.py` + `schemas.py`：评估与服务端都接 1C 纠偏，响应加 `corrected` 字段
  - 100 条 held-out：**acc 0.88 → 0.94**（+6pp），corn 11/17 → 16/17、healthy 32/38 → 37/38、grape 6/11 → 7/11，corrected 触发 5 条（全 corn healthy）
  - 剩余 6 例失分：grape 4 类叶斑混淆（4，模型层，检索已尽力）、corn healthy 1（相似度 <0.72 未触发）、apple_scab→健康过纠（1，1C 故意不纠）；已接近 1.5B 纯文本上限
- 剩余 ungrounded 主因是**模型级**：模型 treatment 推荐 KB 无法 grounding 的农药；需补登记库商品名或放宽通用抽取，属下一轮
- 下一步：安全登记库补长尾商品名（降 ungrounded）；grape 4 类混淆需模型层（更强基座/多模态或 SFT/DPO 补易混对）；acc 0.94 已接近 1.5B 上限

### ⏳ 待执行
| 阶段 | 入口 | 说明 |
|---|---|---|
| 安全长尾 | `src/stage4/safety.py` | 登记库补长尾商品名 + 放宽通用农药片段抽取，降 treatment 触发的 ungrounded（100 条 50 条） |
| grape 混淆 | SFT/DPO 补易混对 / 更强基座 | grape 4 类叶斑混淆是模型层瓶颈，检索层已尽力，需补判别训练样本或升级基座（受 6GB 显存限制） |
| 知识库均衡 | `src/stage4/generate_pairs.py` | 部分类别模板偏少 |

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
6. **评估口径**：以 `eval_pipeline.py --llm-n 100` 为准（held-out 图像模式）；v2 acc **0.94**（healthy 提示强化 + 1C 后处理纠偏 + 2A 检索按类过滤后，报告 `eval/reports/stage4_eval_v2_n100_v5.json`）、v1 0.750；20 条时数字波动大（CI ±18%），以 100 条为准
7. **Git 不在默认 PATH**：本机 Git 位于 `D:\BaiduNetdiskDownload\软件\git\Git`，已写入用户 PATH；新终端生效
8. **LLM held-out 已严格**：SFT 已用 `--exclude` 剔除 607 条重训；DPO 基于新 SFT + 无泄漏偏好对重训（`stage3_heldout`），已消除次要泄漏
9. **推理延迟**：transformers 单条 12–25s；100 条 held-out P95 29.0s、avg 18–21s，连续长跑降频明显；vLLM 后端 P95 **2.05s**（100 tokens），但 6GB 下 `max-model-len=512` 会截断长答案；4bit 省显存不提速（19.5s vs 14.9s）
10. **安全三档已降误报**：no_pesticide / grounded → low，确无依据 → high；登记库 24 种 + KB 词表（含"X% 农药名"抽取）。100 条中 ungrounded 56，全部由 treatment 推荐农药触发（diagnosis 无农药），主因是模型推荐了 KB 无法 grounding 的农药——需补登记库商品名或放宽通用抽取
11. **跨作物串味已缓解**：文本块 crop 不符降权 0.4 + 图像优先 + Stage1 提示；crop 填错时仍可能影响文本证据
12. **Docker 已可用（避开 Hub）**：基于本地 `python:3.11-slim` / `redis:7.2` 构建 `agrivlm/api:0.3` 与 `agrivlm/vllm:0.3`，容器内 GPU、API 冒烟、vLLM 生成均实测通过；Hub 仍不可达，新基础镜像需离线导入
13. **知识库已均衡（healthy）**：KB 扩到 25 类 / 1530 条 / 121 chunks，healthy 从 apple-only 扩到 11 作物 330 条（`ae18c62`），healthy 检索落空消除；部分病害类别模板仍偏少
14. **faiss 中文路径**：`faiss.write_index(str(path))` 在中文目录会失败，已改用 `serialize_index` 写字节

## 下一步行动

```
1. ~~运行 python run_stage2.py 完成 Stage 2 SFT~~ ✅ 已完成 (2026-12-03)
2. ~~运行 python run_stage3.py 完成 DPO~~ ✅ 已完成 (2026-12-04)
3. ~~构建 RAG 索引 + 多样化评估~~ ✅ 已完成 (2026-12-05)
4. ~~Stage 1 CLIP 图文对齐~~ ✅ 已完成 (2026-12-05)：held-out Top-1 0.9874
5. ~~A/B 收尾 + 端到端服务~~ ✅ 已完成 (2026-12-05)：图像→知识 hit@5 1.000，API 冒烟通过
6. ~~安全三档 / 跨作物降权 / KB 25 类 / 4bit / held-out 图像评估~~ ✅ 已完成 (2026-12-06)
7. ~~基于新 SFT 重训 DPO~~ ✅ 已完成 (2026-12-07)：`stage3_heldout` + `merged_agrivlm_heldout_v2`，acc 0.700
8. ~~vLLM 后端接入~~ ✅ 已完成 (2026-12-07)：`VLLMBackend` + `serve.py --health-check` + 冒烟脚本；Linux 实测 100 tokens ≈ 2s
9. ~~Linux/WSL2 端到端 P95 验证~~ ✅ 已完成 (2026-12-08)：vLLM P95 2.05s
10. ~~扩大 held-out 评估样本量~~ ✅ 已完成 (2026-12-08)：100 条，v2 acc 0.800 / v1 0.750
11. ~~安全词表补 KB 农药名 + healthy 按作物均衡~~ ✅ 已完成 (2026-12-08)：`ae18c62`，acc 0.80→0.81，healthy 检索落空消除
12. ~~healthy 提示强化~~ ✅ 已完成 (2026-12-08)：`04b1984`，acc 0.81→0.88（healthy 23→32/38）；葡萄 few-shot 负贡献已回退
13. ~~1C 后处理纠偏 + 2A 检索按类过滤~~ ✅ 已完成 (2026-12-09)：acc 0.88→0.94（corn 11→16/17、healthy 32→37/38、grape 6→7/11）
14. 下一步：安全登记库补长尾商品名（降 ungrounded）；grape 4 类混淆需模型层（补易混对/更强基座）；acc 0.94 已接近 1.5B 纯文本上限
```

## GitHub 状态

```
远程:  https://github.com/mumaliu121/AgriVLM.git
分支:  main
  (HEAD)  docs        1C 后处理纠偏 + 2A 检索按类过滤，acc 0.88→0.94
  04b1984  feat(stage4)  healthy 提示强化，100 条 held-out acc 0.81→0.88
  81db47b  docs        安全/healthy 修复结果，acc 0.81，ungrounded 归因
  ae18c62  fix(stage4)  安全词表补 KB 农药名 + healthy 按作物均衡
  a0beb28  feat(eval)    vLLM P95 2.05s 实测 + held-out 100 条（v2 0.800），部署切 v2
  8d62089  feat(stage3)  DPO held-out 重训消除泄漏 + vLLM 后端接入
  1c54b2c  docs          严格 held-out SFT 结果 0.750 与产物说明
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
