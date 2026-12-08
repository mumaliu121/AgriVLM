# AgriVLM — 作物病虫害多模态诊断与农技问答

基于 PlantVillage 的农业垂直模型全流程实现：**CLIP 图文对齐 → QLoRA SFT → DPO 偏好对齐 → 多模态 RAG → FastAPI 服务**。
在单张 RTX 3060（6GB）上完成训练与推理。

## 实际技术路线

```
PlantVillage 30,247 张 / 25 类（作物 × 病害）
   │
   ├─ Stage 1  CLIP ViT-B/32 双塔(冻结) + 投影头 + 多正样本 InfoNCE
   │            → 图像/文本共享空间，held-out 图文检索 Top-1 0.987
   │
   ├─ Stage 2  Qwen2.5-1.5B-Instruct + 4bit QLoRA SFT（6,049 条指令）
   │
   ├─ Stage 3  DPO（2,000 条偏好对，QLoRA，合并 SFT adapter 后训练）
   │
   ├─ Stage 4  BGE-small-zh + FAISS 文本检索；Stage 1 图像分类→知识块；
   │            PromptEngine(JSON 约束) + SafetyChecker；端到端评估矩阵
   │
   └─ 部署     合并 SFT+DPO 为完整权重 → FastAPI（lifespan 单例）
                vLLM 可选（Linux），Windows 用 transformers 后端
```

## 评估结果

| 指标 | 结果 | 说明 |
|---|---|---|
| Stage 1 图文检索 Top-1 | **0.9874** | 3,023 张 held-out 图像（训练集外） |
| Stage 1 Top-5 / macro-F1 | **1.0000 / 0.9774** | 同上 |
| RAG 图像→知识 hit@5 | **1.000** | 200 张 held-out 图像 |
| RAG 中文问句→知识 hit@5 | **1.000** | 20 条中文症状描述 |
| LLM 诊断准确率（v2） | **0.800** | 100 条 SFT held-out prompt（607 条中抽样），图像模式（Stage1→RAG→LLM），95% CI ±8% |
| LLM 诊断准确率（v1） | 0.750 | 同上 100 条；20 条时为 0.750，样本扩大后未漂移 |
| 服务 P95 延迟（transformers） | **29.0 s** | 100 条连续推理，3060 6GB bf16；受降频影响在 18–30 s 波动 |
| 服务 P95 延迟（vLLM） | **2.05 s** | WSL2 客户端 20 次计时，vLLM 0.8.5，100 tokens 级问答 |
| 安全判定分布 | low 50 / high 50 | 三档判定：high 仅“检索/登记库都无依据的农药”；长尾商品名仍会漏 |

完整报告见 `eval/reports/stage4_eval_heldout_v1_n100.json` / `_v2_n100.json`（默认不入库，可重新生成）。

## 快速开始

```bash
# 1. 环境（Python 3.10+，CUDA 12.4）
pip install -r requirements.txt

# 2. 数据（图像 + 处理后 JSONL，见 data/README.md）
#    data/raw/images/plant_village/raw/color/...
#    data/processed/plant_village/clip_pairs.jsonl

# 3. 划分 held-out（9:1，按类别分层）
python -m src.data.make_split

# 4. Stage 1：在训练集上对齐，并在验证集评估
python run_stage1.py --pairs data/processed/splits/clip_pairs_train.jsonl --epochs 3
python -m src.stage1.eval_clip

# 5. Stage 2 / 3（需要 GPU 与已缓存基座）
python run_stage2.py
python run_stage3.py

# 6. Stage 4：建索引 + 评估
python run_stage4.py
python -m src.stage4.eval_pipeline --llm-n 100   # 100 条更稳；快速冒烟可用 20

# 7. 合并 adapter → 完整模型
python scripts/merge_adapters.py

# 8. 启动服务（默认 127.0.0.1:8000）
python -m deploy.api.serve
```

## API

```bash
# 健康检查
curl http://127.0.0.1:8000/health

# 图像诊断
curl -X POST http://127.0.0.1:8000/api/v1/diagnose \
  -F "image=@sample.jpg" -F "crop=orange" -F "description=果实偏小、叶脉黄化"

# 农技问答
curl -X POST http://127.0.0.1:8000/api/v1/qa \
  -F "description=番茄早疫病用什么药？" -F "crop=tomato"

# 反馈（落盘 data/feedback.jsonl）
curl -X POST http://127.0.0.1:8000/api/v1/feedback \
  -F "diagnosis_id=abc" -F "rating=5" -F "comment=准确"
```

返回字段：`diagnosis / confidence / evidence / treatment / safety / follow_up / risk_level / grounding_status / latency_ms`。
浏览器打开 `http://127.0.0.1:8000/` 即为前端页面。

端到端冒烟：

```bash
python -m deploy.api.serve &     # 另一个终端
python scripts/smoke_api.py
```

## Docker（容器集合）

本机 Docker Hub 不可达，因此镜像**只使用本地已有基础镜像**构建（`python:3.11-slim`、`redis:7.2`），构建过程不会拉取。

```bash
# 1) 构建 API 镜像（首次会下载 torch CUDA 依赖，约 15 分钟）
docker compose build api

# 2) 启动集合：api + frontend + redis
docker compose up -d redis frontend api

# api      http://localhost:8000   （FastAPI + GPU 推理，同时托管前端）
# frontend http://localhost:3000   （静态页，调用 8000）
# redis    localhost:6379
curl http://localhost:8000/health
python scripts/smoke_api.py
```

Compose 服务：

| 服务 | 镜像 | 说明 |
|---|---|---|
| api | `agrivlm/api:0.3`（构建） | FastAPI + transformers 推理，GPU，挂载 checkpoints/data/HF 缓存 |
| frontend | `python:3.11-slim`（本地） | `http.server` 提供静态页 |
| redis | `redis:7.2`（本地） | 缓存 |
| vllm | `agrivlm/vllm:0.3`（profile） | vLLM OpenAI 兼容服务，8001 |

已实测：容器内 `torch.cuda.is_available()=True`，`/health`、`/`、`/diagnose`、`/qa` 全部 200，柑橘黄龙病样例诊断正确。

## vLLM（Docker，可选）

```bash
docker compose --profile vllm build vllm
docker compose --profile vllm up -d vllm     # http://localhost:8001/v1
curl http://localhost:8001/v1/models
```

- 镜像内固定 `vllm==0.8.5` + `transformers==4.51.3`（0.8.5 不兼容 transformers 5.x）
- 6GB 显存参数：`--max-model-len 512 --gpu-memory-utilization 0.92 --enforce-eager`
- 实测（WSL2 客户端，20 次）：**avg 1.90s / P50 1.88s / P95 2.05s**；transformers 后端同条件约 18–30s
- 端到端冒烟（Linux/WSL2 客户端只需 `requests`，不必装 torch）：

```bash
AGRIVLM_VLLM_BASE_URL=http://localhost:8001/v1 \
    python3 scripts/vllm_client_smoke.py --repeat 20 --target-p95 5
```

- `api` 与 `vllm` 二选一，同时开会抢 6GB 显存

Windows 原生不支持 vLLM，可选择本 Docker 方案或 WSL2；本机原生 API 用 `python -m deploy.api.serve`。

## 目录

```
src/
  data/make_split.py          # 分层 train/val 划分
  stage1/clip_align.py        # CLIP 对齐训练 + 检索评估
  stage1/eval_clip.py         # held-out Top-1/5、macro-F1
  stage1/embedder.py          # Stage 1 图文编码器（RAG 复用）
  stage2/sft.py               # QLoRA SFT
  stage3/dpo.py               # DPO（合并 SFT adapter）
  stage3/generate_pairs.py    # 偏好对构造
  stage4/rag.py               # 文本 + 图像检索、FAISS（字节序列化规避中文路径）
  stage4/prompt_engine.py     # JSON 约束 Prompt + 解析/兜底
  stage4/safety.py            # 农药依据/剂量/间隔期校验
  stage4/eval_pipeline.py     # Stage1 + RAG + LLM 三层评估
deploy/
  api/                        # FastAPI（app / routes / inference / serve）
  frontend/                   # 原生 HTML/JS Demo
  vllm/serve.py               # vLLM OpenAI server 启动器
scripts/merge_adapters.py     # SFT+DPO → 完整权重
scripts/smoke_api.py          # API 端到端冒烟
```

## 已知限制

1. 6GB 显存下 1.5B bf16 单条推理约 12–25s；4bit 只省显存（2.95→1.1GB）不提速（19.5s vs 14.9s）。
2. LLM 诊断准确率 0.800（100 条严格 held-out，v2 无泄漏 DPO）；仍弱于 Stage 1 图像检索（0.987）。主要错误是 healthy 图被误诊为病害（约 15/25 例），其次是个别病害命名与关键词表不一致。
3. 安全判定为三档：无农药 low、有依据 low、确无依据 high；100 条中 high 占 50，多数是长尾农药商品名未登记导致的 ungrounded，需继续补库。
4. DPO 已基于新 SFT（`stage2_exclude`）与无泄漏偏好对重训（`stage3_heldout`），`merged_agrivlm_heldout_v2` 即 SFT+新 DPO 合并结果。
5. KB 已扩到 25 类 / 1230 条 / 111 chunks，但部分类别模板很少，覆盖不均衡。
6. 连续 transformers 批量推理会触发 3060 降频：100 条 P95 29.0s、avg 18–21s，单条在 3.5–29s 间波动；vLLM 连续 20 次未观察到同等级降频（P95 2.05s）。
7. vLLM 仅 Linux/WSL2/Docker 可用；6GB 下 `--max-model-len 512` 会截断长答案，适合问答/诊断短输出。

## 数据与许可

PlantVillage 数据集遵循其原始许可；模型基座为 Qwen2.5-1.5B-Instruct；本项目代码仅供研究学习。
