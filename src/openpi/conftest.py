# Pytest 测试配置模块
#
# 本模块配置测试环境，特别是处理 GPU/CPU 后端设置。
# 当没有检测到 GPU 时，自动将 JAX 设置为 CPU 模式。
import os

import pynvml
import pytest


def set_jax_cpu_backend_if_no_gpu() -> None:
    # 检测 GPU 可用性，如无 GPU 则设置 JAX 使用 CPU 后端。
    #
    # 使用 pynvml 库检测 NVIDIA GPU，若初始化失败（无 GPU 或驱动问题），
    # 则设置环境变量 JAX_PLATFORMS=cpu 强制使用 CPU 计算。
    try:
        # 尝试初始化 NVIDIA Management Library
        pynvml.nvmlInit()
        # 初始化成功则关闭（有 GPU 可用）
        pynvml.nvmlShutdown()
    except pynvml.NVMLError:
        # 未检测到 GPU，设置 JAX 使用 CPU 后端
        os.environ["JAX_PLATFORMS"] = "cpu"


def pytest_configure(config: pytest.Config) -> None:
    # Pytest 配置钩子函数
    #
    # 在测试收集开始前自动调用，配置测试环境。
    #
    # Args:
    #     config: pytest 配置对象
    set_jax_cpu_backend_if_no_gpu()
