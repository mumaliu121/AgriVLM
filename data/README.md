# 数据采集说明
#
# 请将以下数据放入对应目录：
#
# 1. 病害图像 → data/raw/images/plant_village/
#    - 从 Kaggle PlantVillage 数据集下载（https://www.kaggle.com/datasets/dawanava/plantvillage-dataset）
#    - 或从 HuggingFace: stanford-cs-plants/PlantVillage
#    - 目录结构: plant_village/tomato__Early_Blight__0.jpg
#
# 2. 农技标准 → data/raw/text/standards/
#    - 格式: JSONL，每行一个 JSON 对象
#    - 字段: {"id": "std_0001", "title": "...", "text": "...", "source": "...", "category": "standard"}
#
# 3. 栽培手册 → data/raw/text/manuals/
#    - 同上格式，category: "manual"
#
# 4. 论文 → data/raw/text/papers/
#    - 同上格式，category: "paper"
#
# 5. 农技问答 → data/raw/text/qa_pairs/
#    - 格式: JSONL
#    - 字段: {"id": "qa_0001", "question": "...", "answer": "...", "crop": "..."}
#
# 6. 通用文本 → data/raw/text/general/
#    - 用于混入防止灾难性遗忘
#
# 7. 图文对 → data/raw/image_text_pairs/pairs.json
#    - 格式: JSON 数组
#    - 字段: [{"id": "pair_0001", "image": "images/plant_village/xxx.jpg", "text": "叶片出现黄色斑点...", "crop": "tomato", "disease": "early_blight"}]
#
# 8. 知识库 → data/raw/text/knowledge_base/
#    - 农药标签 JSON: {"id": "pest_001", "name": "咪鲜胺", "dosage": "10% 悬浮剂 1000-1500 倍", "crop": "tomato", "safety_interval_days": 7, "text": "..."}
#    - 病害防治指南: {"id": "guide_001", "disease": "early_blight", "crop": "tomato", "text": "..."}
#
