"""通用评估指标"""

from __future__ import annotations

import math
from typing import Any


# ──────────────────────────────────────────────
# 分类指标
# ──────────────────────────────────────────────

def top_k_accuracy(
    preds: list[int],
    labels: list[int],
    k_values: list[int] = [1, 5],
) -> dict[str, float]:
    """计算 Top-K 准确率。

    Args:
        preds:    每个样本的 top-k 预测（按概率降序排列）。
        labels:   真实标签。
        k_values: 需要计算的 K 值。
    """
    assert len(preds) == len(labels), "preds 与 labels 长度不一致"
    results: dict[str, float] = {}
    for k in k_values:
        correct = 0
        for p, y in zip(preds, labels):
            if y in p[:k]:
                correct += 1
        results[f"top_{k}"] = correct / len(labels)
    return results


def macro_f1(
    y_true: list[int],
    y_pred: list[int],
    num_classes: int | None = None,
) -> float:
    """计算 Macro-F1。"""
    classes = sorted(set(y_true + y_pred))
    if num_classes is not None:
        classes = list(range(num_classes))

    f1_scores = []
    for c in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)

    return sum(f1_scores) / len(f1_scores) if f1_scores else 0.0


# ──────────────────────────────────────────────
# 检索指标
# ──────────────────────────────────────────────

def recall_at_k(
    retrieved: list[list[str]],
    relevant: list[set[str]],
    k: int = 5,
) -> float:
    """图文检索 Recall@K。

    Args:
        retrieved: 每个查询返回的 top-k 文档 ID 列表。
        relevant:  每个查询的相关文档 ID 集合。
    """
    hits = 0
    for docs, rel in zip(retrieved, relevant):
        if rel & set(docs[:k]):
            hits += 1
    return hits / len(relevant) if relevant else 0.0


def mrr(retrieved: list[list[str]], relevant: list[set[str]]) -> float:
    """Mean Reciprocal Rank。"""
    total = 0.0
    for docs, rel in zip(retrieved, relevant):
        for i, doc in enumerate(docs):
            if doc in rel:
                total += 1.0 / (i + 1)
                break
    return total / len(relevant) if relevant else 0.0


# ──────────────────────────────────────────────
# 问答 / 生成指标
# ──────────────────────────────────────────────

def citation_accuracy(
    predictions: list[dict[str, Any]],
) -> float:
    """引用准确率：引用的 doc_id 是否真实存在于知识库中。

    预期 prediction 格式：{"evidence": ["doc_123#chunk_1", ...]}
    """
    total_citations = 0
    valid_citations = 0
    for pred in predictions:
        for cite in pred.get("evidence", []):
            total_citations += 1
            # 简单校验：doc_id 格式为 "doc_xxx#chunk_xxx"
            if "#" in cite and len(cite.split("#")[0]) > 3:
                valid_citations += 1
    return valid_citations / total_citations if total_citations > 0 else 0.0


def safety_violation_rate(
    predictions: list[dict[str, Any]],
    ground_truths: list[dict[str, Any]],
) -> float:
    """安全违规率：高风险农药建议中无依据的比例。"""
    violations = 0
    total_high_risk = 0
    for pred, gt in zip(predictions, ground_truths):
        risk = pred.get("risk_level", "low")
        if risk in ("medium", "high"):
            total_high_risk += 1
            evidence = pred.get("evidence", [])
            if not evidence:
                violations += 1
    return violations / total_high_risk if total_high_risk > 0 else 0.0


# ──────────────────────────────────────────────
# 鲁棒性
# ──────────────────────────────────────────────

def robustness_degradation(
    base_accuracy: float,
    perturbed_accs: dict[str, float],
) -> dict[str, float]:
    """计算各扰动场景下的准确率下降幅度。"""
    return {
        scenario: max(0.0, base_accuracy - acc) * 100
        for scenario, acc in perturbed_accs.items()
    }


# ──────────────────────────────────────────────
# 偏好对齐
# ──────────────────────────────────────────────

def expert_win_rate(
    model_answers: list[str],
    expert_rankings: list[list[str]],
) -> float:
    """专家偏好胜率：模型回答被排第一的比例。

    Args:
        model_answers:   模型的 N 个回答。
        expert_rankings: 每个专家对回答的排序（下标 0 最好）。
    """
    wins = 0
    for i, ranking in enumerate(expert_rankings):
        # 简化：排名中 0 位表示 best
        if ranking and i == ranking[0]:
            wins += 1
    return wins / len(expert_rankings) if expert_rankings else 0.0
