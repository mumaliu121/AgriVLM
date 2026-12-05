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
| RAG 图像→知识 hit@5 | **1.000** | 100 张 held-out 图像 |
| RAG 中文问句→知识 hit@5 | **1.000** | 20 条中文症状描述 |
| LLM 诊断准确率 | **0.800** | 20 条中文测试 prompt，关键词匹配 |
| 服务 P95 延迟 | **≈20 s** | 3060 6GB，bf16，384 tokens |
| 高风险用药建议 ground 率 | 见报告 | 安全策略偏保守，未在检索上下文中出现的农药一律标 high |

完整报告见 `eval/reports/stage4_eval.json`（默认不入库，可重新生成）。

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
python -m src.stage4.eval_pipeline --llm-n 20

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

## Docker

```bash
docker build -t agrivlm .
docker compose up -d api         # 8000
docker compose up -d frontend    # 3000（nginx 静态页，转发到 8000）
```

> 镜像首次构建需要下载 CUDA/PyTorch/vLLM。本机网络无法访问 Docker Hub（`registry-1.docker.io` 超时），因此只做了 `docker compose config` 校验与本地原生服务实测；`.dockerignore` 已排除 data/models/checkpoints。

## vLLM（可选，Linux/WSL2）

```bash
python scripts/merge_adapters.py
python deploy/vllm/serve.py --port 8001   # OpenAI 兼容接口
```

Windows 原生不支持 vLLM，请使用 `python -m deploy.api.serve`（transformers 后端）。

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

1. 6GB 显存下 1.5B bf16 单条推理约 12–25s；生产建议 4bit 量化或 vLLM + 更大显卡。
2. LLM 文本诊断准确率 0.80，弱于 Stage 1 图像检索（0.987）；图像分支上下文对最终答案影响很大。
3. 安全校验偏保守：检索上下文未出现的农药一律 `risk_level=high`，需要更完整的农药登记库。
4. Stage 2/3 仍在全量数据上训练，严格意义上的 LLM held-out 评估尚未做（Stage 1 已做）。
5. RAG 知识库仅 15 类/730 条，覆盖不足 25 类。

## 数据与许可

PlantVillage 数据集遵循其原始许可；模型基座为 Qwen2.5-1.5B-Instruct；本项目代码仅供研究学习。
