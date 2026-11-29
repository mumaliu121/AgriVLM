"""LLaVA 式 MLP Projector — 图像特征到 LLM 空间对齐

消融实验：
1. 只训练 projector（冻结 CLIP + LLM）→ 验证对齐
2. 再解冻 LLM LoRA → 指令微调
3. 对比"直接 SFT" vs "先对齐再 SFT"
"""

from __future__ import annotations

import torch
from torch import nn


class MLPProjector(nn.Module):
    """两层 MLP projector（LLaVA 默认）。

    输入：图像特征 (B, num_patches, dim_img)
    输出：LLM 嵌入 (B, num_patches, dim_llm)
    """

    def __init__(self, image_dim: int = 1024, llm_dim: int = 3584, hidden_dim: int = 1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(image_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, llm_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N, D_img) → (B, N, D_llm)"""
        return self.net(x)


class ResMLPProjector(nn.Module):
    """带残差的 MLP projector（LLaVA-1.5 改进）。"""

    def __init__(self, image_dim: int = 1024, llm_dim: int = 3584, hidden_dim: int = 2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(image_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, llm_dim),
            nn.LayerNorm(llm_dim),
        )
        # 残差路径（维度对齐）
        self.res_proj = nn.Linear(image_dim, llm_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.res_proj(x)
        return residual + self.net(x)


def count_params(projector: nn.Module) -> int:
    """统计 projector 可训练参数量。"""
    return sum(p.numel() for p in projector.parameters() if p.requires_grad)
