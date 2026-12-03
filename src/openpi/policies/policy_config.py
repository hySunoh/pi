# 策略配置模块 (Policy Configuration Module)
#
# 本模块提供了从训练配置和检查点创建策略的功能。
# 支持自动检测模型类型(JAX/PyTorch)并加载相应的模型权重。
#
# 主要功能:
#     - create_trained_policy: 从训练好的检查点创建策略对象
import logging
import os
import pathlib
from typing import Any

import jax.numpy as jnp

import openpi.models.model as _model
import openpi.policies.policy as _policy
import openpi.shared.download as download
from openpi.training import checkpoints as _checkpoints
from openpi.training import config as _config
import openpi.transforms as transforms


def create_trained_policy(
    train_config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    *,
    repack_transforms: transforms.Group | None = None,
    sample_kwargs: dict[str, Any] | None = None,
    default_prompt: str | None = None,
    norm_stats: dict[str, transforms.NormStats] | None = None,
    pytorch_device: str | None = None,
) -> _policy.Policy:
    r"""从训练好的检查点创建策略对象。自动检测模型类型(JAX或PyTorch)，
    加载模型权重、归一化统计信息，并配置数据转换流程。

    Args:
        train_config:
            用于创建模型的训练配置。
        checkpoint_dir:
            加载模型的检查点目录路径。
        repack_transforms:
            可选的转换函数组，将在其他所有转换之前应用。
        sample_kwargs:
            传递给 `sample_actions` 方法的关键字参数。如果未提供，将使用默认参数。
        default_prompt:
            策略使用的默认提示词(语言指令)。如果输入数据中不存在提示词，将自动注入。
        norm_stats:
            策略使用的归一化统计信息。如果未提供，将从检查点目录加载。
        pytorch_device:
            PyTorch 模型使用的设备(例如 "cpu", "cuda", "cuda:0")。
            如果为 None 且是 PyTorch 模型，将自动选择("cuda" 如果可用，否则 "cpu")。

    Note:

        该函数通过检查检查点目录中是否存在 "model.safetensors" 文件
        自动检测模型是否为 PyTorch 模型。

    Returns:
        配置好的 Policy 对象
    """
    # 如果没有提供 repack_transforms，使用空的转换组
    repack_transforms = repack_transforms or transforms.Group()
    # 检查是否需要从远程下载检查点
    checkpoint_dir = download.maybe_download(str(checkpoint_dir))

    # 通过检查 model.safetensors 文件判断是否为 PyTorch 模型
    weight_path = os.path.join(checkpoint_dir, "model.safetensors")
    is_pytorch = os.path.exists(weight_path)

    # 加载模型权重
    logging.info("Loading model...")
    if is_pytorch:
        # PyTorch 模型: 加载 safetensors 格式权重
        model = train_config.model.load_pytorch(train_config, weight_path)
        # 将选定参数转换为 bfloat16 精度以节省内存
        model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    else:
        # JAX 模型: 从 params 目录加载参数并转换为 bfloat16
        model = train_config.model.load(_model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16))
    # 根据配置创建数据配置对象
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    # 如果没有提供归一化统计信息，从检查点加载
    if norm_stats is None:
        # 从检查点而非配置的资源目录加载归一化统计信息，
        # 确保策略使用与原始训练过程相同的归一化统计。
        if data_config.asset_id is None:
            raise ValueError("Asset id is required to load norm stats.")
        norm_stats = _checkpoints.load_norm_stats(checkpoint_dir / "assets", data_config.asset_id)

    # PyTorch 模型自动选择设备
    if is_pytorch and pytorch_device is None:
        try:
            import torch

            # 检查 CUDA 是否可用，否则使用 CPU
            pytorch_device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            pytorch_device = "cpu"

    # 创建并返回 Policy 对象，配置完整的转换流程
    return _policy.Policy(
        model,
        # 输入转换流程：数据打包 -> 注入默认提示词 -> 数据特定转换 -> 归一化 -> 模型特定转换
        transforms=[
            *repack_transforms.inputs,
            transforms.InjectDefaultPrompt(default_prompt),
            *data_config.data_transforms.inputs,
            transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        # 输出转换流程：模型特定转换 -> 反归一化 -> 数据特定转换 -> 数据解包
        output_transforms=[
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
            *repack_transforms.outputs,
        ],
        sample_kwargs=sample_kwargs,
        metadata=train_config.policy_metadata,
        is_pytorch=is_pytorch,
        pytorch_device=pytorch_device if is_pytorch else None,
    )
