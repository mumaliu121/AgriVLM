"""日志工具 — 基于 loguru，统一输出到控制台 + 文件"""

import sys
from pathlib import Path

from loguru import logger


def setup_logger(
    log_dir: str = "logs",
    name: str = "agrivlm",
    level: str = "INFO",
) -> None:
    """初始化全局 logger。

    Args:
        log_dir: 日志文件目录。
        name:    日志名称前缀。
        level:   日志级别。
    """
    # 移除默认 handler
    logger.remove()

    # 控制台输出（带颜色）
    logger.add(
        sys.stdout,
        level=level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:{function} - "
            "<level>{message}</level>"
        ),
        colorize=True,
    )

    # 文件输出
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    logger.add(
        log_path / f"{name}.log",
        level=level,
        rotation="10 MB",
        retention="30 days",
        encoding="utf-8",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function} - {message}",
    )


def get_logger(name: str = "agrivlm"):
    """返回配置好的 logger（调用前需先 setup_logger）。"""
    return logger.bind(name=name)
