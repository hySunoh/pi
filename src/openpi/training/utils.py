# 训练工具模块。
#
# 本模块提供了训练过程中常用的工具类和函数:
# - TrainState: 训练状态数据类，包含模型参数、优化器状态等
# - tree_to_info: 将 PyTree 转换为人类可读的字符串
# - array_tree_to_info: 将数组 PyTree 转换为人类可读的字符串
#
# This module provides commonly used utility classes and functions during training:
from collections.abc import Callable
from typing import Any

from flax import nnx
from flax import struct
import jax
import optax

from openpi.models import model as _model
from openpi.shared import array_typing as at


@at.typecheck
@struct.dataclass
class TrainState:
    # 训练状态类。
    #
    # 包含训练过程中的所有状态信息，包括：
    # - 当前训练步数
    # - 模型参数
    # - 模型定义
    # - 优化器状态
    # - 优化器变换
    # - EMA（指数移动平均）衰减率和参数（可选）
    #
    # Contains all state information during training, including:
    #
    # Attributes:
    #     step: 当前训练步数
    #     params: 模型参数（nnx.State）
    #     model_def: 模型定义（nnx.GraphDef）
    #     opt_state: 优化器状态
    #     tx: 优化器变换（不作为 pytree 节点）
    #     ema_decay: EMA 衰减率（不作为 pytree 节点）
    #     ema_params: EMA 参数（可选）
    step: at.Int[at.ArrayLike, ""]
    params: nnx.State
    model_def: nnx.GraphDef[_model.BaseModel]
    opt_state: optax.OptState
    tx: optax.GradientTransformation = struct.field(pytree_node=False)

    ema_decay: float | None = struct.field(pytree_node=False)
    ema_params: nnx.State | None = None


@at.typecheck
def tree_to_info(tree: at.PyTree, interp_func: Callable[[Any], str] = str) -> str:
    r"""将 PyTree 转换为人类可读的字符串以用于日志记录。

    可选地，可以提供 `interp_func` 将叶子值转换为更有意义的字符串。

    Args:
        tree: 要转换的 PyTree
        interp_func: 叶子值解释函数，默认为 str

    Returns:
        人类可读的字符串表示

    Example:
        >>> tree = {'a': 1, 'b': {'c': 2}}
        >>> print(tree_to_info(tree))
        a: 1
        b/c: 2
    """
    tree, _ = jax.tree_util.tree_flatten_with_path(tree)
    return "\n".join(f"{jax.tree_util.keystr(path)}: {interp_func(value)}" for path, value in tree)


@at.typecheck
def array_tree_to_info(tree: at.PyTree) -> str:
    r"""将数组 PyTree 转换为人类可读的字符串以用于日志记录。

    显示每个数组的形状和数据类型。

    Args:
        tree: 包含数组的 PyTree

    Returns:
        人类可读的字符串表示，包含形状和 dtype

    Example:
        >>> tree = {'w': jnp.zeros((3, 4)), 'b': jnp.zeros(4)}
        >>> print(array_tree_to_info(tree))
        w: (3, 4)@float32
        b: (4,)@float32
    """
    return tree_to_info(tree, lambda x: f"{x.shape}@{x.dtype}")
