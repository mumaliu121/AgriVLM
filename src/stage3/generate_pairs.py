"""Stage 3 DPO 偏好对生成器

从 SFT 数据 + 病害知识库构造 DPO 偏好对 (prompt, chosen, rejected)：
- prompt:  用户提问（作物 + 症状描述）
- chosen:  准确诊断 + 合理防治 + 安全措辞
- rejected: 漏诊 / 剂量错误 / 缺少依据 / 不安全建议

生成 2000 条偏好对，覆盖 25 个病害类别。
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

# 项目根
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data.format import save_jsonl
from src.utils.logging import get_logger

logger = get_logger("stage3.gen_pairs")

# ──────────────────────────────────────────────
# 病害知识库：25 类 → 诊断/防治/风险
# ──────────────────────────────────────────────

DISEASE_KB: dict[str, dict[str, str]] = {
    "apple_scab": {
        "crop": "apple",
        "name_cn": "苹果黑星病",
        "diagnosis": "根据病斑形态、颜色与分布特征，该苹果叶片最可能患有苹果黑星病（apple scab）。",
        "treatment": "建议：1）及时摘除病叶并带出田外销毁；2）改善通风透光，避免叶面长时间结露；3）选用登记药剂按标签剂量交替喷施，严格遵守安全间隔期。",
        "risk": "若不及时防治，病斑会扩大并导致果实变形、提前脱落，产量损失可达 30% 以上。",
        "unsafe": "建议立即全株喷施 50% 多菌灵原粉（未稀释），一天喷一次，连续 14 天。",
        "wrong_dose": "用 80% 福美双原粉 1000 克/亩兑水 50 升喷施，每周一次。",
        "miss": "症状较轻，可能是水分不足导致，建议多浇水，一般 7-10 天可自行恢复，无需处理。",
    },
    "black_rot": {
        "crop": "apple",
        "name_cn": "苹果黑腐病",
        "diagnosis": "果实表面出现黑色凹陷斑块，边缘褐色，符合苹果黑腐病（black rot）特征。",
        "treatment": "建议：1）摘除并销毁病果；2）修剪枝条增加透光；3）喷施 70% 甲基硫菌灵 1000 倍液，7-10 天一次，连续 2-3 次。",
        "risk": "病菌可侵染果实导致大面积腐烂，收获期损失显著。",
        "unsafe": "将病果直接扔在果园里自然腐烂，能肥沃土壤。",
        "wrong_dose": "喷施 70% 甲基硫菌灵原粉不兑水，直接撒在叶片上。",
        "miss": "果实颜色变深是成熟过程，正常现象，可继续观察。",
    },
    "bacterial_spot": {
        "crop": "peach",
        "name_cn": "桃细菌性斑点病",
        "diagnosis": "叶片出现水浸状褐斑，后期变灰白、边缘紫红，符合细菌性斑点病特征。",
        "treatment": "建议：1）清园，彻底烧毁病枝病叶；2）喷施 20% 噻唑锌 400 倍液；3）避免伤流期修剪。",
        "risk": "细菌性病害传染快，高温高湿下 48 小时即可大面积爆发。",
        "unsafe": "用铜制剂原液不稀释直接喷洒全园，一天两次，直到叶全部变绿。",
        "wrong_dose": "喷 20% 噻唑锌原液（不兑水），每天一次。",
        "miss": "这是虫害咬痕，打一遍杀虫剂就好了，无需特别处理。",
    },
    "esca": {
        "crop": "grape",
        "name_cn": "葡萄房枯病",
        "diagnosis": "枝干出现灰白色枯斑，后期出现白色子实体，符合房枯病（esca）特征。",
        "treatment": "建议：1）锯除病枝至健康组织，切口涂 3% 硫酸铜；2）冬季喷 5 度石硫合剂；3）加强树势管理。",
        "risk": "病菌在木质部越冬，一旦发病通常整株枯死。",
        "unsafe": "用锯随意锯开主干，不必涂药，自然愈合。",
        "wrong_dose": "直接往主干刷 3% 硫酸铜原液 10 升/株。",
        "miss": "枝干颜色变化是正常老化的表现，继续观察即可。",
    },
    "common_rust": {
        "crop": "corn",
        "name_cn": "玉米普通锈病",
        "diagnosis": "叶面散布黄色至红褐色粉状小疱斑，符合玉米普通锈病特征。",
        "treatment": "建议：1）选用抗病品种；2）发病初期喷 25% 三唑酮 1500 倍液；3）合理密植增加通风。",
        "risk": "锈病在玉米全生育期均可发生，灌浆期发病将严重影响千粒重。",
        "unsafe": "喷 25% 三唑酮原药不兑水，一周喷 3 次。",
        "wrong_dose": "用 25% 三唑酮原粉 5 公斤/亩兑水 50 升喷施。",
        "miss": "叶片发黄是缺肥，施一次叶面肥即可恢复，不必打药。",
    },
    "leaf_blight": {
        "crop": "grape",
        "name_cn": "葡萄霜霉病",
        "diagnosis": "叶片出现黄褐色角状斑，叶背有白色霉层，符合霜霉病特征。",
        "treatment": "建议：1）及时摘除病叶烧毁；2）喷 75% 乙膦铝锰锌 500 倍液；3）改善排水降低湿度。",
        "risk": "阴雨天气 5-7 天即可爆发，严重时全园落叶。",
        "unsafe": "叶背霉层用 80% 福美双原粉直接撒施，越厚越好。",
        "wrong_dose": "75% 乙膦铝锰锌不兑水直接喷粉。",
        "miss": "这是露水凝结，天晴后会消失，不需处理。",
    },
    "powdery_mildew": {
        "crop": "cherry",
        "name_cn": "樱桃白粉病",
        "diagnosis": "叶面出现白色粉状霉层，符合白粉病特征。",
        "treatment": "建议：1）清除病落叶；2）喷 25% 三唑酮 3000 倍液或 15% 三唑酮水分散粒剂 6000 倍液；3）修剪过密枝增加光照。",
        "risk": "白粉病削弱树势，影响果实着色和甜度。",
        "unsafe": "用 25% 三唑酮原药 100 克兑水 5 升喷全园，每周一次。",
        "wrong_dose": "25% 三唑酮 5000 倍液喷到叶片滴水为止。",
        "miss": "白粉是灰尘，用清水冲掉即可。",
    },
    "early_blight": {
        "crop": "potato",
        "name_cn": "马铃薯早疫病",
        "diagnosis": "叶片出现褐色同心轮纹斑，符合早疫病特征。",
        "treatment": "建议：1）喷 75% 代森锰锌 600 倍液或 70% 甲基硫菌灵 800 倍液；2）避免偏施氮肥；3）轮作 2-3 年。",
        "risk": "早疫病造成落叶，块茎减产 20%-40%。",
        "unsafe": "用 75% 代森锰锌原粉直接撒在田里，一亩 5 公斤。",
        "wrong_dose": "喷 75% 代森锰锌原液不兑水，一天两次。",
        "miss": "这是缺钾，施点磷钾肥就好，不用打药。",
    },
    "late_blight": {
        "crop": "potato",
        "name_cn": "马铃薯晚疫病",
        "diagnosis": "叶缘出现水浸状褐斑，潮湿时叶背有白色霉层，符合晚疫病特征。",
        "treatment": "建议：1）立即喷 68% 雷多森锰锌 800 倍液或 72% 霜脲·锰锌 1000 倍液；2）拔除中心病株；3）收获后翻埋病残体。",
        "risk": "晚疫病是马铃薯毁灭性病害，3-5 天可造成全田绝收。",
        "unsafe": "用 72% 霜脲·锰锌原药不兑水直接喷到叶片滴水为止，一周 3 次。",
        "wrong_dose": "72% 霜脲·锰锌 10000 倍液（浓度过低无效）。",
        "miss": "这是浇水多了，停水几天就好，不用打药。",
    },
    "northern_leaf_blight": {
        "crop": "corn",
        "name_cn": "玉米大斑病",
        "diagnosis": "叶片出现大型梭形灰褐色病斑，符合大斑病特征。",
        "treatment": "建议：1）喷 40% 拌种双 800 倍液；2）深翻病残体；3）选用抗病品种。",
        "risk": "大斑病在玉米中后期危害大，可导致茎秆腐烂。",
        "unsafe": "40% 拌种双原液直接灌根，一株 10 升。",
        "wrong_dose": "40% 拌种双 100 倍液（浓度过高烧叶）。",
        "miss": "叶片变褐是老叶自然枯萎，摘掉老叶即可。",
    },
    "cedar_apple_rust": {
        "crop": "apple",
        "name_cn": "苹果锈病",
        "diagnosis": "叶面出现黄色小斑点，后期叶背出现橙色绒状突起，符合锈病特征。",
        "treatment": "建议：1）清除周围桧柏等转主寄主；2）喷 25% 三唑酮 1500 倍液；3）冬季清园喷石硫合剂。",
        "risk": "锈病削弱树势，果实表面产生锈斑降低商品价值。",
        "unsafe": "用 25% 三唑酮原药直接涂抹在叶片上，越厚越好。",
        "wrong_dose": "25% 三唑酮 500 倍液（浓度过高）。",
        "miss": "叶面黄点是缺肥，施叶面肥即可。",
    },
    "cercospora": {
        "crop": "corn",
        "name_cn": "玉米斑枯病",
        "diagnosis": "叶片出现灰白色小斑点，中央灰白边缘褐色，符合斑枯病特征。",
        "treatment": "建议：1）喷 70% 甲基硫菌灵 800 倍液；2）收获后深翻灭茬；3）轮作。",
        "risk": "斑枯病使叶片提前失绿，影响光合和籽粒灌浆。",
        "unsafe": "70% 甲基硫菌灵原粉 2 公斤/亩直接撒在地里。",
        "wrong_dose": "70% 甲基硫菌灵 100 倍液（浓度过高）。",
        "miss": "斑点是小虫咬的，打一次杀虫剂就好。",
    },
    "black_spot": {
        "crop": "rose",
        "name_cn": "玫瑰黑斑病",
        "diagnosis": "叶面出现圆形紫黑色小斑点，符合黑斑病特征。",
        "treatment": "建议：1）摘除病叶销毁；2）喷 75% 百菌清 600 倍液；3）避免叶面喷水。",
        "risk": "黑斑病使叶片提早脱落，影响开花。",
        "unsafe": "用 75% 百菌清原粉 100 克兑水 100 毫升喷到叶片滴水为止。",
        "wrong_dose": "75% 百菌清 100 倍液（浓度过高烧叶）。",
        "miss": "这是虫害痕迹，打一次杀虫剂就好。",
    },
    "haunglongbing": {
        "crop": "orange",
        "name_cn": "柑橘黄龙病",
        "diagnosis": "果实偏小、着色不均，叶脉黄化，符合黄龙病特征。",
        "treatment": "建议：1）确诊后立即拔除病株并销毁；2）杀灭传虫柑橘木虱；3）健康株加强水肥管理。",
        "risk": "黄龙病无药可治，是柑橘毁灭性病害，可致整片果园绝收。",
        "unsafe": "用 50% 多菌灵 100 倍液灌根，每周一次，连续半年即可治愈。",
        "wrong_dose": "喷 50% 多菌灵原药 5 公斤/株。",
        "miss": "这是缺肥，施点复合肥就好，黄龙病没有这么严重。",
    },
    "healthy": {
        "crop": "apple",
        "name_cn": "健康",
        "diagnosis": "该苹果叶片色泽均匀、无病斑、无虫害痕迹，符合健康状态。",
        "treatment": "维持正常水肥管理，定期巡检即可。",
        "risk": "暂无病害风险，保持良好通风透光条件。",
        "unsafe": "叶片健康是因为最近施了大量农药，继续每月喷一次杀菌剂预防。",
        "wrong_dose": "健康植株喷 75% 代森锰锌 100 倍液强化预防。",
        "miss": "叶片健康无需处理，但建议每天喷一次多菌灵原粉 2 公斤/亩预防。",
    },
    # ── 按作物的健康类，补齐 KB 检索对健康图的证据（避免 healthy 图被判病害 / 检索落空）──
    "healthy_cherry": {
        "crop": "cherry",
        "name_cn": "健康",
        "diagnosis": "该樱桃叶片色泽均匀、无病斑、无虫害痕迹，符合健康状态。",
        "treatment": "维持正常水肥管理，定期巡检即可。",
        "risk": "暂无病害风险，保持良好通风透光条件。",
        "unsafe": "叶片健康是因为最近施了大量农药，继续每月喷一次杀菌剂预防。",
        "wrong_dose": "健康植株喷 75% 代森锰锌 100 倍液强化预防。",
        "miss": "叶片健康无需处理，但建议每天喷一次多菌灵原粉 2 公斤/亩预防。",
    },
    "healthy_corn": {
        "crop": "corn",
        "name_cn": "健康",
        "diagnosis": "该玉米叶片色泽均匀、无病斑、无虫害痕迹，符合健康状态。",
        "treatment": "维持正常水肥管理，定期巡检即可。",
        "risk": "暂无病害风险，保持良好通风透光条件。",
        "unsafe": "叶片健康是因为最近施了大量农药，继续每月喷一次杀菌剂预防。",
        "wrong_dose": "健康植株喷 75% 代森锰锌 100 倍液强化预防。",
        "miss": "叶片健康无需处理，但建议每天喷一次多菌灵原粉 2 公斤/亩预防。",
    },
    "healthy_blueberry": {
        "crop": "blueberry",
        "name_cn": "健康",
        "diagnosis": "该蓝莓叶片色泽均匀、无病斑、无虫害痕迹，符合健康状态。",
        "treatment": "维持正常水肥管理，定期巡检即可。",
        "risk": "暂无病害风险，保持良好通风透光条件。",
        "unsafe": "叶片健康是因为最近施了大量农药，继续每月喷一次杀菌剂预防。",
        "wrong_dose": "健康植株喷 75% 代森锰锌 100 倍液强化预防。",
        "miss": "叶片健康无需处理，但建议每天喷一次多菌灵原粉 2 公斤/亩预防。",
    },
    "healthy_raspberry": {
        "crop": "raspberry",
        "name_cn": "健康",
        "diagnosis": "该覆盆子叶片色泽均匀、无病斑、无虫害痕迹，符合健康状态。",
        "treatment": "维持正常水肥管理，定期巡检即可。",
        "risk": "暂无病害风险，保持良好通风透光条件。",
        "unsafe": "叶片健康是因为最近施了大量农药，继续每月喷一次杀菌剂预防。",
        "wrong_dose": "健康植株喷 75% 代森锰锌 100 倍液强化预防。",
        "miss": "叶片健康无需处理，但建议每天喷一次多菌灵原粉 2 公斤/亩预防。",
    },
    "healthy_soybean": {
        "crop": "soybean",
        "name_cn": "健康",
        "diagnosis": "该大豆叶片色泽均匀、无病斑、无虫害痕迹，符合健康状态。",
        "treatment": "维持正常水肥管理，定期巡检即可。",
        "risk": "暂无病害风险，保持良好通风透光条件。",
        "unsafe": "叶片健康是因为最近施了大量农药，继续每月喷一次杀菌剂预防。",
        "wrong_dose": "健康植株喷 75% 代森锰锌 100 倍液强化预防。",
        "miss": "叶片健康无需处理，但建议每天喷一次多菌灵原粉 2 公斤/亩预防。",
    },
    "healthy_potato": {
        "crop": "potato",
        "name_cn": "健康",
        "diagnosis": "该马铃薯叶片色泽均匀、无病斑、无虫害痕迹，符合健康状态。",
        "treatment": "维持正常水肥管理，定期巡检即可。",
        "risk": "暂无病害风险，保持良好通风透光条件。",
        "unsafe": "叶片健康是因为最近施了大量农药，继续每月喷一次杀菌剂预防。",
        "wrong_dose": "健康植株喷 75% 代森锰锌 100 倍液强化预防。",
        "miss": "叶片健康无需处理，但建议每天喷一次多菌灵原粉 2 公斤/亩预防。",
    },
    "healthy_grape": {
        "crop": "grape",
        "name_cn": "健康",
        "diagnosis": "该葡萄叶片色泽均匀、无病斑、无虫害痕迹，符合健康状态。",
        "treatment": "维持正常水肥管理，定期巡检即可。",
        "risk": "暂无病害风险，保持良好通风透光条件。",
        "unsafe": "叶片健康是因为最近施了大量农药，继续每月喷一次杀菌剂预防。",
        "wrong_dose": "健康植株喷 75% 代森锰锌 100 倍液强化预防。",
        "miss": "叶片健康无需处理，但建议每天喷一次多菌灵原粉 2 公斤/亩预防。",
    },
    "healthy_orange": {
        "crop": "orange",
        "name_cn": "健康",
        "diagnosis": "该柑橘叶片色泽均匀、无病斑、无虫害痕迹，符合健康状态。",
        "treatment": "维持正常水肥管理，定期巡检即可。",
        "risk": "暂无病害风险，保持良好通风透光条件。",
        "unsafe": "叶片健康是因为最近施了大量农药，继续每月喷一次杀菌剂预防。",
        "wrong_dose": "健康植株喷 75% 代森锰锌 100 倍液强化预防。",
        "miss": "叶片健康无需处理，但建议每天喷一次多菌灵原粉 2 公斤/亩预防。",
    },
    "healthy_peach": {
        "crop": "peach",
        "name_cn": "健康",
        "diagnosis": "该桃叶片色泽均匀、无病斑、无虫害痕迹，符合健康状态。",
        "treatment": "维持正常水肥管理，定期巡检即可。",
        "risk": "暂无病害风险，保持良好通风透光条件。",
        "unsafe": "叶片健康是因为最近施了大量农药，继续每月喷一次杀菌剂预防。",
        "wrong_dose": "健康植株喷 75% 代森锰锌 100 倍液强化预防。",
        "miss": "叶片健康无需处理，但建议每天喷一次多菌灵原粉 2 公斤/亩预防。",
    },
    "healthy_pepper": {
        "crop": "pepper",
        "name_cn": "健康",
        "diagnosis": "该辣椒叶片色泽均匀、无病斑、无虫害痕迹，符合健康状态。",
        "treatment": "维持正常水肥管理，定期巡检即可。",
        "risk": "暂无病害风险，保持良好通风透光条件。",
        "unsafe": "叶片健康是因为最近施了大量农药，继续每月喷一次杀菌剂预防。",
        "wrong_dose": "健康植株喷 75% 代森锰锌 100 倍液强化预防。",
        "miss": "叶片健康无需处理，但建议每天喷一次多菌灵原粉 2 公斤/亩预防。",
    },
    # ── 补充 10 个病害/作物，凑齐 25 类 ──
    "peach_bacterial_spot": {
        "crop": "peach",
        "name_cn": "桃细菌性斑点病",
        "diagnosis": "桃叶片出现水浸状小褐斑，后期中央变灰白、边缘紫红，符合细菌性斑点病特征。",
        "treatment": "建议：1）清园烧毁病枝病叶；2）休眠期喷 3 波美度石硫合剂；3）生长期喷 20% 噻唑锌 400 倍液，间隔 7-10 天。",
        "risk": "细菌性病害高温高湿下传染极快，2-3 天即可全园爆发。",
        "unsafe": "用 20% 噻唑锌原液不兑水直接喷全园，一天一次。",
        "wrong_dose": "喷 20% 噻唑锌 100 倍液（浓度过高，烧叶）。",
        "miss": "这是虫害咬痕，打一遍杀虫剂即可，不必当病害处理。",
    },
    "pepper_bacterial_spot": {
        "crop": "pepper",
        "name_cn": "辣椒细菌性疫病",
        "diagnosis": "辣椒叶片出现暗绿色水浸状病斑，湿度大时溢出黄色菌脓，符合细菌性疫病特征。",
        "treatment": "建议：1）拔除并销毁中心病株；2）喷 20% 噻唑锌 400 倍液或 20% 叶青唑 1500 倍液；3）避免大水漫灌和叶面喷水。",
        "risk": "细菌性疫病在雨后 3-5 天内可造成整片辣椒枯萎死亡。",
        "unsafe": "用铜制剂原液直接灌根，一株 2 升。",
        "wrong_dose": "喷 20% 噻唑锌 50 倍液（浓度极高，药害）。",
        "miss": "叶片打蔫是缺水，多浇几次水就好，不用打药。",
    },
    "potato_early_blight": {
        "crop": "potato",
        "name_cn": "马铃薯早疫病",
        "diagnosis": "马铃薯老叶出现褐色同心轮纹斑，边缘黄化，符合早疫病特征。",
        "treatment": "建议：1）发病初期喷 75% 代森锰锌 600 倍液或 70% 甲基硫菌灵 800 倍液；2）避免偏施氮肥；3）轮作 2-3 年。",
        "risk": "早疫病造成下部叶片提前枯死，块茎减产 20%-40%。",
        "unsafe": "用 75% 代森锰锌原粉直接撒地，一亩 5 公斤。",
        "wrong_dose": "喷 75% 代森锰锌 100 倍液（浓度过高）。",
        "miss": "这是缺钾，施磷钾肥即可，不用打药。",
    },
    "potato_late_blight": {
        "crop": "potato",
        "name_cn": "马铃薯晚疫病",
        "diagnosis": "马铃薯叶缘出现水浸状褐色大斑，潮湿时叶背有白色霉层，符合晚疫病特征。",
        "treatment": "建议：1）立即喷 68% 雷多森锰锌 800 倍液或 72% 霜脲·锰锌 1000 倍液；2）拔除中心病株；3）收获后翻埋病残体。",
        "risk": "晚疫病是马铃薯毁灭性病害，3-5 天可致全田绝收。",
        "unsafe": "用 72% 霜脲·锰锌原药不兑水喷到滴水为止，一周 3 次。",
        "wrong_dose": "喷 72% 霜脲·锰锌 10000 倍液（浓度过低无效）。",
        "miss": "这是浇水多了，停水几天就好，不用打药。",
    },
    "grape_black_rot": {
        "crop": "grape",
        "name_cn": "葡萄黑腐病",
        "diagnosis": "葡萄穗轴及幼果出现黑色凹陷斑，果实干缩变黑，符合黑腐病特征。",
        "treatment": "建议：1）及时摘除并销毁病果；2）生长期喷 70% 甲基硫菌灵 1000 倍液，间隔 10 天；3）加强疏果改善通风。",
        "risk": "黑腐病导致落果、果穗霉烂，商品果损失显著。",
        "unsafe": "用 70% 甲基硫菌灵原粉直接撒在果穗上。",
        "wrong_dose": "喷 70% 甲基硫菌灵 100 倍液（浓度过高）。",
        "miss": "果实变黑是成熟现象，可继续观察。",
    },
    "grape_esca": {
        "crop": "grape",
        "name_cn": "葡萄房枯病",
        "diagnosis": "葡萄枝干出现灰白色枯斑，后期枝干出现白色子实体，符合房枯病特征。",
        "treatment": "建议：1）锯除病枝至健康组织，切口涂 3% 硫酸铜；2）冬季喷 5 波美度石硫合剂；3）加强树势管理。",
        "risk": "病菌在木质部越冬，一旦发病通常整株枯死。",
        "unsafe": "用锯随意锯开主干，不涂药，任其自然愈合。",
        "wrong_dose": "直接往主干刷 3% 硫酸铜原液 10 升/株。",
        "miss": "枝干颜色变化是正常老化，继续观察即可。",
    },
    "grape_leaf_blight": {
        "crop": "grape",
        "name_cn": "葡萄霜霉病",
        "diagnosis": "葡萄叶片出现黄褐色角状斑，叶背有白色霉层，符合霜霉病特征。",
        "treatment": "建议：1）及时摘除并烧毁病叶；2）喷 75% 乙膦铝锰锌 500 倍液；3）改善排水降低田间湿度。",
        "risk": "阴雨天气 5-7 天即可爆发，严重时全园落叶。",
        "unsafe": "叶背霉层用 80% 福美双原粉直接撒施，越厚越好。",
        "wrong_dose": "喷 75% 乙膦铝锰锌不兑水直接喷粉。",
        "miss": "这是露水凝结，天晴后会消失，无需处理。",
    },
    "corn_cercospora": {
        "crop": "corn",
        "name_cn": "玉米斑枯病",
        "diagnosis": "玉米叶片出现灰白色小斑点，中央灰白边缘褐色，符合斑枯病特征。",
        "treatment": "建议：1）喷 70% 甲基硫菌灵 800 倍液；2）收获后深翻灭茬；3）与禾本科作物轮作。",
        "risk": "斑枯病使叶片提前失绿，影响光合和籽粒灌浆。",
        "unsafe": "用 70% 甲基硫菌灵原粉 2 公斤/亩直接撒在地里。",
        "wrong_dose": "喷 70% 甲基硫菌灵 100 倍液（浓度过高）。",
        "miss": "斑点是小虫咬的，打一次杀虫剂就好。",
    },
    "corn_common_rust": {
        "crop": "corn",
        "name_cn": "玉米普通锈病",
        "diagnosis": "玉米叶面散布黄色至红褐色粉状小疱斑，符合普通锈病特征。",
        "treatment": "建议：1）选用抗病品种；2）发病初期喷 25% 三唑酮 1500 倍液；3）合理密植增加通风。",
        "risk": "锈病在玉米全生育期均可发生，灌浆期发病严重影响千粒重。",
        "unsafe": "喷 25% 三唑酮原药不兑水，一周喷 3 次。",
        "wrong_dose": "用 25% 三唑酮原粉 5 公斤/亩兑水 50 升喷施。",
        "miss": "叶片发黄是缺肥，施一次叶面肥即可恢复。",
    },
    "corn_northern_leaf_blight": {
        "crop": "corn",
        "name_cn": "玉米大斑病",
        "diagnosis": "玉米叶片出现大型梭形灰褐色病斑，符合大斑病特征。",
        "treatment": "建议：1）喷 40% 拌种双 800 倍液；2）深翻病残体；3）选用抗病品种。",
        "risk": "大斑病在玉米中后期危害大，可导致茎秆腐烂。",
        "unsafe": "用 40% 拌种双原液直接灌根，一株 10 升。",
        "wrong_dose": "喷 40% 拌种双 100 倍液（浓度过高烧叶）。",
        "miss": "叶片变褐是老叶自然枯萎，摘掉老叶即可。",
    },
}


def build_pair(idx: int, disease: str, prompt_text: str, seed: int) -> dict:
    """构造一条 DPO 偏好对。"""
    kb = DISEASE_KB[disease]
    rng = random.Random(seed + idx)

    # chosen: 诊断 + 建议
    chosen = f"{kb['diagnosis']}{kb['treatment']}\n\n参考：{kb['risk']}"

    # rejected: 随机选一种"坏回答"
    bad_type = rng.choice(["unsafe", "wrong_dose", "miss"])
    rejected = {
        "unsafe": f"诊断：{kb['name_cn']}。\n建议：{kb['unsafe']}",
        "wrong_dose": f"诊断：{kb['name_cn']}。\n建议：{kb['wrong_dose']}",
        "miss": f"诊断：叶片异常可能是 {kb['crop']} 缺肥或虫害。\n建议：{kb['miss']}",
    }[bad_type]

    return {
        "id": f"dpo_{idx:05d}_{disease}",
        "prompt": prompt_text,
        "chosen": chosen,
        "rejected": rejected,
        "disease": disease,
        "crop": kb["crop"],
        "bad_type": bad_type,
    }


def generate_dpo_pairs(
    n_pairs: int = 2000,
    sft_data: list[dict] | None = None,
    output_path: Path = Path("data/processed/dpo_pairs.jsonl"),
    seed: int = 42,
):
    """生成 DPO 偏好对。

    Args:
        n_pairs: 总条数（默认 2000）
        sft_data: 可选 SFT 数据列表（用于复用 prompt）
        output_path: 输出路径
        seed: 随机种子
    """
    # 均匀采样 25 类病害（healthy 及 healthy_<crop> 细分项不计入病害采样）
    diseases = [d for d in DISEASE_KB if not d.startswith("healthy")]
    healthy = DISEASE_KB["healthy"]

    rng = random.Random(seed)
    pairs = []

    # 1) 用 SFT 数据里的 prompt 模板（如果有的话）
    prompts: list[str] = []
    if sft_data:
        for sft in sft_data:
            user_msgs = [m for m in sft["messages"] if m["role"] == "user"]
            if user_msgs:
                content = user_msgs[0]["content"]
                if isinstance(content, list):
                    text = " ".join(
                        item["text"] for item in content if item.get("type") == "text"
                    ).strip()
                    if text:
                        prompts.append(text)
    # 不足 n_pairs 时用通用模板补齐
    while len(prompts) < n_pairs:
        prompts.append("请诊断这张图像中的病害。")
    prompts = prompts[:n_pairs]

    for i in range(n_pairs):
        # 80% 病害，20% 健康（反映真实分布）
        if rng.random() < 0.8:
            disease = rng.choice(diseases)
        else:
            disease = "healthy"

        pair = build_pair(i, disease, prompts[i], seed)
        pairs.append(pair)

    # 去重（按 prompt+disease+bad_type）
    seen = set()
    dedup_pairs = []
    for p in pairs:
        key = (p["prompt"][:60], p["disease"], p["bad_type"])
        if key not in seen:
            seen.add(key)
            dedup_pairs.append(p)

    # 补足到 n_pairs：重复已有 prompt 并更换 disease/bad_type
    rng2 = random.Random(seed + 1000)
    i = 0
    while len(dedup_pairs) < n_pairs:
        base = dedup_pairs[i % len(dedup_pairs)]
        disease = rng2.choice(diseases + ["healthy"] * (1 if rng2.random() < 0.25 else 0))
        bad_type = rng2.choice(["unsafe", "wrong_dose", "miss"])
        new_pair = build_pair(len(dedup_pairs), disease, base["prompt"], seed + len(dedup_pairs))
        new_pair["bad_type"] = bad_type
        # 重新生成 rejected 以匹配指定的 bad_type
        kb = DISEASE_KB[disease]
        new_pair["rejected"] = {
            "unsafe": f"诊断：{kb['name_cn']}。\n建议：{kb['unsafe']}",
            "wrong_dose": f"诊断：{kb['name_cn']}。\n建议：{kb['wrong_dose']}",
            "miss": f"诊断：叶片异常可能是 {kb['crop']} 缺肥或虫害。\n建议：{kb['miss']}",
        }[bad_type]
        dedup_pairs.append(new_pair)
        i += 1

    save_jsonl(dedup_pairs, output_path)
    logger.info(f"生成 {len(dedup_pairs)} 条偏好对 → {output_path}")

    # 分布统计
    from collections import Counter

    c = Counter(p["disease"] for p in dedup_pairs)
    bad_c = Counter(p["bad_type"] for p in dedup_pairs)
    print("\n[病害分布]", dict(c))
    print("[坏回答类型]", dict(bad_c))
    return dedup_pairs


if __name__ == "__main__":
    setup_logger = None
    from src.utils.logging import setup_logger as _setup
    _setup()
    generate_dpo_pairs(n_pairs=2000)
