# 权重加载器模块。
#
# 本模块提供了多种权重加载策略，用于从不同的来源加载模型权重:
# - NoOpWeightLoader: 不执行任何操作
# - CheckpointWeightLoader: 从检查点加载完整权重
# - PaliGemmaWeightLoader: 从官方 PaliGemma 检查点加载权重
#
# 支持部分权重加载和权重合并，适用于微调场景。
#
# This module provides various weight loading strategies for loading model weights from different sources:
import dataclasses
import logging
import re
from typing import Protocol, runtime_checkable

import flax.traverse_util
import numpy as np

import openpi.models.model as _model
import openpi.shared.array_typing as at
import openpi.shared.download as download

logger = logging.getLogger(__name__)


@runtime_checkable
class WeightLoader(Protocol):
    # 权重加载器协议。
    #
    # 所有权重加载器都必须实现此协议。
    def load(self, params: at.Params) -> at.Params:
        r"""加载模型权重。

        加载模型权重并与现有参数合并（如果需要）。

        Args:
            params: 模型的参数。这是一个嵌套的数组类对象结构，表示模型的参数。

        Returns:
            加载的参数。结构必须与 `params` 相同。如果返回参数的子集，
            加载器必须将加载的参数与 `params` 合并。

        Args:

        Returns:
        """


@dataclasses.dataclass(frozen=True)
class NoOpWeightLoader(WeightLoader):
    # 空操作权重加载器。
    #
    # 不执行任何操作，直接返回输入参数。
    # 用于不需要加载预训练权重的场景。
    def load(self, params: at.Params) -> at.Params:
        # 直接返回输入参数。
        return params


@dataclasses.dataclass(frozen=True)
class CheckpointWeightLoader(WeightLoader):
    r"""从检查点加载完整权重的加载器。

    兼容：
      - 训练过的检查点：
        示例："./checkpoints/<config>/<exp>/<step>/params"
      - 发布的检查点：
        示例："gs://openpi-assets/checkpoints/<model>/params"

    Compatible with:
      - trained checkpoints:
      - released checkpoints:
        example:

    Args:
        params_path: 参数文件路径（可以是本地路径或 GCS 路径）
    """

    params_path: str

    def load(self, params: at.Params) -> at.Params:
        # 从检查点加载权重。
        #
        # Args:
        #     params: 参考参数结构
        #
        # Returns:
        #     加载并合并后的参数
        # 我们加载 np.ndarray 并依赖训练代码正确转换和分片参数
        loaded_params = _model.restore_params(download.maybe_download(self.params_path), restore_type=np.ndarray)
        # 添加所有缺失的 LoRA 权重
        return _merge_params(loaded_params, params, missing_regex=".*lora.*")


@dataclasses.dataclass(frozen=True)
class PaliGemmaWeightLoader(WeightLoader):
    r"""从官方 PaliGemma 检查点加载权重的加载器。

    这将用具有相似名称的加载权重覆盖现有权重，同时保留所有额外权重不变。
    这使我们能够支持 Pi0 模型使用的动作专家（action expert）。
    """

    def load(self, params: at.Params) -> at.Params:
        # 从 PaliGemma 官方检查点加载权重。
        #
        # Args:
        #     params: 参考参数结构
        #
        # Returns:
        #     加载并合并后的参数
        path = download.maybe_download(
            "gs://vertex-model-garden-paligemma-us/paligemma/pt_224.npz", gs={"token": "anon"}
        )
        with path.open("rb") as f:
            flat_params = dict(np.load(f, allow_pickle=False))
        loaded_params = {"PaliGemma": flax.traverse_util.unflatten_dict(flat_params, sep="/")["params"]}
        # 添加所有缺失的权重
        return _merge_params(loaded_params, params, missing_regex=".*")


def _merge_params(loaded_params: at.Params, params: at.Params, *, missing_regex: str) -> at.Params:
    r"""将加载的参数与参考参数合并。

    首先，从加载的参数中选取所有与参考参数键匹配的权重。
    然后，根据 missing_regex 模式，将参考参数中缺失的权重合并进来。

    Args:
        loaded_params: 要合并的加载参数
        params: 参考参数
        missing_regex: 用于匹配应从参考参数合并的缺失键的正则表达式模式

    Returns:
        包含合并参数的新字典
    """
    # 展平参数字典以便处理
    flat_ref = flax.traverse_util.flatten_dict(params, sep="/")
    flat_loaded = flax.traverse_util.flatten_dict(loaded_params, sep="/")

    # 首先，选取所有是参考参数子集的权重
    result = {}
    for k, v in flat_loaded.items():
        if k in flat_ref:
            # 如果数据类型不匹配，进行类型转换
            result[k] = v.astype(flat_ref[k].dtype) if v.dtype != flat_ref[k].dtype else v

    # 清空 flat_loaded 释放内存
    flat_loaded.clear()

    # 然后，根据缺失正则表达式合并任何缺失的权重
    pattern = re.compile(missing_regex)
    for k in {k for k in flat_ref if pattern.fullmatch(k)}:
        if k not in result:
            result[k] = flat_ref[k]

    # 反展平回嵌套字典结构
    return flax.traverse_util.unflatten_dict(result, sep="/")
