"""随机种子与可复现性工具"""

import os
import random

import numpy as np


def set_seed(seed: int = 42) -> None:
    """设置所有随机源。

    Args:
        seed: 随机种子。
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    # PyTorch
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # 确定性（如果硬件支持）
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

    # cuDNN 可复现模式
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
