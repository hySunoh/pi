# 策略模块 (Policy Module)
#
# 本模块定义了机器人策略的核心类，包括基础的 Policy 类和用于记录策略行为的 PolicyRecorder 类。
# 支持 JAX 和 PyTorch 两种后端模型的推理。
#
# 主要组件:
#     - Policy: 策略基类，封装了模型推理、数据转换和动作采样
#     - PolicyRecorder: 策略记录器，用于将策略的输入输出保存到磁盘
from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


class Policy(BasePolicy):
    # 策略基类 (Policy Base Class)
    #
    # 封装了模型推理流程，包括输入数据转换、模型推理和输出数据转换。
    # 支持 JAX 和 PyTorch 两种模型后端。
    #
    # 属性:
    #     _model: 用于动作采样的模型
    #     _input_transform: 输入数据转换函数组合
    #     _output_transform: 输出数据转换函数组合
    #     _sample_kwargs: 传递给模型 sample_actions 方法的额外参数
    #     _metadata: 策略的元数据信息
    #     _is_pytorch_model: 是否为 PyTorch 模型标志
    #     _pytorch_device: PyTorch 模型运行的设备
    #     _rng: JAX 随机数生成器密钥
    #     _sample_actions: 模型动作采样函数
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
    ):
        r"""初始化策略对象，根据模型类型(JAX或PyTorch)进行不同的设置。

        Args:
            model:
                用于动作采样的模型。
            rng:
                JAX 模型的随机数生成器密钥。对于 PyTorch 模型将被忽略。
            transforms:
                推理前应用的输入数据转换函数列表。
            output_transforms:
                推理后应用的输出数据转换函数列表。
            sample_kwargs:
                传递给 model.sample_actions 的额外关键字参数。
            metadata:
                与策略一起存储的额外元数据。
            pytorch_device:
                PyTorch 模型使用的设备(例如 "cpu", "cuda:0")。仅在 is_pytorch=True 时有效。
            is_pytorch:
                是否为 PyTorch 模型。如果为 False，则假定为 JAX 模型。
        """
        # 保存模型引用
        self._model = model
        # 组合输入转换函数
        self._input_transform = _transforms.compose(transforms)
        # 组合输出转换函数
        self._output_transform = _transforms.compose(output_transforms)
        # 存储采样参数和元数据
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device

        if self._is_pytorch_model:
            # PyTorch 模型设置: 将模型移动到指定设备并设置为评估模式
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            self._sample_actions = model.sample_actions
        else:
            # JAX 模型设置: 使用 JIT 编译加速采样函数
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            # 初始化随机数生成器，如果没有提供则使用默认密钥
            self._rng = rng or jax.random.key(0)

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:  # type: ignore[misc]
        # 执行策略推理 (Policy Inference)
        #
        # 根据观测数据执行模型推理，生成动作。
        #
        # 处理流程:
        # 1. 复制输入数据(避免原地修改)
        # 2. 应用输入数据转换
        # 3. 根据模型类型(JAX/PyTorch)准备输入格式
        # 4. 执行模型推理生成动作
        # 5. 应用输出数据转换
        # 6. 添加推理时间信息
        #
        # Args:
        #     obs: 观测数据字典，包含状态、图像等信息
        #     noise: 可选的噪声数组，用于动作采样
        #
        # Returns:
        #     包含动作和推理时间信息的字典
        # 复制输入数据，因为转换可能会原地修改输入
        inputs = jax.tree.map(lambda x: x, obs)
        # 应用输入数据转换
        inputs = self._input_transform(inputs)
        if not self._is_pytorch_model:
            # JAX 模型: 添加 batch 维度并转换为 jax.Array
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            # 分割随机数密钥，用于采样
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # PyTorch 模型: 转换为张量并移动到指定设备
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        # 准备传递给 sample_actions 的参数
        sample_kwargs = dict(self._sample_kwargs)
        if noise is not None:
            # 根据模型类型转换噪声数组格式
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            # 如果噪声是 2D (action_horizon, action_dim)，添加 batch 维度变为 3D
            if noise.ndim == 2:
                # 变为 (1, action_horizon, action_dim)
                noise = noise[None, ...]
            sample_kwargs["noise"] = noise

        # 从输入字典创建 Observation 对象
        observation = _model.Observation.from_dict(inputs)
        # 记录推理开始时间
        start_time = time.monotonic()
        # 执行模型推理，生成动作
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs),
        }
        # 计算模型推理耗时
        model_time = time.monotonic() - start_time
        # 移除 batch 维度并转换为 numpy 数组
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        # 应用输出数据转换
        outputs = self._output_transform(outputs)
        # 添加推理时间信息(转换为毫秒)
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        # 获取策略元数据 (Get Policy Metadata)
        #
        # Returns:
        #     策略的元数据字典
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    r"""策略记录器 (Policy Recorder)

    包装一个策略对象，记录其所有输入输出到磁盘。
    可用于调试、分析和重放策略行为。

    属性:
        _policy: 被包装的策略对象
        _record_dir: 记录文件保存目录
        _record_step: 当前记录步数
    """

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        # 初始化策略记录器
        #
        # Args:
        #     policy: 需要记录的策略对象
        #     record_dir: 记录文件保存目录路径
        self._policy = policy

        # 创建记录目录
        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        # 初始化记录步数
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        # 执行推理并记录结果 (Infer and Record)
        #
        # 调用被包装策略的 infer 方法，并将输入输出保存到磁盘。
        #
        # Args:
        #     obs: 观测数据字典
        #
        # Returns:
        #     策略推理结果
        # 执行策略推理
        results = self._policy.infer(obs)

        # 准备要保存的数据：输入和输出
        data = {"inputs": obs, "outputs": results}
        # 展平嵌套字典，使用 "/" 作为分隔符
        data = flax.traverse_util.flatten_dict(data, sep="/")

        # 生成记录文件路径
        output_path = self._record_dir / f"step_{self._record_step}"
        # 递增记录步数
        self._record_step += 1

        # 保存为 numpy 文件
        np.save(output_path, np.asarray(data))
        return results
