# 数组类型定义模块。
#
# 此模块提供用于 JAX 和 PyTorch 数组的类型定义和类型检查工具。
# 主要功能包括：
# - 定义 Array 类型别名（支持 JAX 数组和 PyTorch 张量）
# - 从 jaxtyping 导入常用类型（Float, Int, Bool, UInt8 等）
# - 提供运行时类型检查装饰器 typecheck
# - 提供禁用类型检查的上下文管理器 disable_typechecking
# - 提供 PyTree 结构比较工具 check_pytree_equality
#
# 此外，本模块还包含对 jaxtyping 的补丁修复，以处理自定义 PyTree 节点
# 在 JAX 追踪操作期间类型检查的问题。
import contextlib
import functools as ft
import inspect
from typing import TypeAlias, TypeVar, cast

import beartype
import jax
import jax._src.tree_util as private_tree_util
import jax.core
from jaxtyping import ArrayLike
from jaxtyping import Bool  # noqa: F401
from jaxtyping import DTypeLike  # noqa: F401
from jaxtyping import Float
from jaxtyping import Int  # noqa: F401
from jaxtyping import Key  # noqa: F401
from jaxtyping import Num  # noqa: F401
from jaxtyping import PyTree
from jaxtyping import Real  # noqa: F401
from jaxtyping import UInt8  # noqa: F401
from jaxtyping import config
from jaxtyping import jaxtyped
import jaxtyping._decorator
import torch

# patch jaxtyping to handle https://github.com/patrick-kidger/jaxtyping/issues/277.
# 修复 jaxtyping 的问题：https://github.com/patrick-kidger/jaxtyping/issues/277
# 问题在于自定义 PyTree 节点在 JAX 追踪操作期间有时会使用任意类型初始化
# （例如 `jax.ShapeDtypeStruct`、`jax.Sharding`，甚至 <object>）。
# 此补丁在堆栈跟踪包含 `jax._src.tree_util` 时跳过类型检查，
# 这应该只在树展开期间发生。
_original_check_dataclass_annotations = jaxtyping._decorator._check_dataclass_annotations  # noqa: SLF001
# 重新定义 Array 类型，包含 JAX 数组和 PyTorch 张量
Array = jax.Array | torch.Tensor


def _check_dataclass_annotations(self, typechecker):
    # 检查数据类注解的辅助函数。
    #
    # 如果调用栈中包含 jax._src.tree_util 或 flax.nnx.transforms.compilation，
    # 则跳过类型检查，以避免在 JAX/Flax 内部操作期间出现误报。
    #
    # Args:
    #     self: 要检查的数据类实例
    #     typechecker: 类型检查器函数
    #
    # Returns:
    #     原始检查函数的结果，或 None（如果跳过检查）
    if not any(
        frame.frame.f_globals.get("__name__") in {"jax._src.tree_util", "flax.nnx.transforms.compilation"}
        for frame in inspect.stack()
    ):
        return _original_check_dataclass_annotations(self, typechecker)
    return None


# 应用补丁到 jaxtyping
jaxtyping._decorator._check_dataclass_annotations = _check_dataclass_annotations  # noqa: SLF001

# 定义常用类型别名
# JAX 数组类型
KeyArrayLike: TypeAlias = jax.typing.ArrayLike
# 模型参数类型（PyTree 结构）
Params: TypeAlias = PyTree[Float[ArrayLike, "..."]]

# 泛型类型变量
T = TypeVar("T")


# 运行时类型检查装饰器
def typecheck(t: T) -> T:
    # 运行时类型检查装饰器。
    #
    # 使用 beartype 和 jaxtyped 对函数进行运行时类型检查。
    # 这个装饰器应该用于需要严格类型检查的函数和类方法。
    #
    # Args:
    #     t: 要装饰的函数或类
    #
    # Returns:
    #     装饰后的函数或类，保留原始类型签名
    #
    # Example:
    #     @typecheck
    #     def my_function(x: Float[Array, "b c h w"]) -> Float[Array, "b c h w"]:
    #         return x
    return cast(T, ft.partial(jaxtyped, typechecker=beartype.beartype)(t))


@contextlib.contextmanager
def disable_typechecking():
    # 禁用类型检查的上下文管理器。
    #
    # 在 with 语句块内临时禁用 jaxtyping 的类型检查。
    # 这在某些性能敏感的场景或需要绕过类型检查时很有用。
    #
    # Yields:
    #
    # Example:
    #     with disable_typechecking():
    #         # 在此块内，类型检查被禁用
    #         result = some_function(data)
    # 保存初始状态
    initial = config.jaxtyping_disable
    config.update("jaxtyping_disable", True)  # noqa: FBT003
    # 执行上下文中的代码
    yield
    # 恢复初始状态
    config.update("jaxtyping_disable", initial)


def check_pytree_equality(*, expected: PyTree, got: PyTree, check_shapes: bool = False, check_dtypes: bool = False):
    r"""检查两个 PyTree 是否具有相同的结构。

    此函数检查两个 PyTree（如神经网络参数）是否具有相同的结构，
    并可选择性地检查形状和数据类型是否匹配。
    当 PyTree 结构不同时，它会提供比直接使用 jax.tree.map 更清晰的错误信息。

    Args:
        expected: 期望的 PyTree 结构
        got: 实际的 PyTree 结构
        check_shapes: 是否检查数组形状是否匹配，默认为 False
        check_dtypes: 是否检查数据类型是否匹配，默认为 False

    Raises:
        ValueError: 如果 PyTree 结构不同，或形状/数据类型不匹配（如果启用了检查）

    Example:
        params1 = {'w': jnp.zeros((3, 4)), 'b': jnp.zeros(4)}
        params2 = {'w': jnp.zeros((3, 4)), 'b': jnp.zeros(4)}
        check_pytree_equality(expected=params1, got=params2, check_shapes=True)
    """

    # 检查 PyTree 结构是否相同
    if errors := list(private_tree_util.equality_errors(expected, got)):
        raise ValueError(
            # PyTree 结构不同
            "PyTrees have different structure:\n"
            + (
                "\n".join(
                    f"   - at keypath '{jax.tree_util.keystr(path)}': expected {thing1}, got {thing2}, so {explanation}.\n"
                    for path, thing1, thing2, explanation in errors
                )
            )
        )

    # 如果需要，检查形状和数据类型
    if check_shapes or check_dtypes:

        def check(kp, x, y):
            # 检查形状是否匹配
            if check_shapes and x.shape != y.shape:
                raise ValueError(f"Shape mismatch at {jax.tree_util.keystr(kp)}: expected {x.shape}, got {y.shape}")

            # 检查数据类型是否匹配
            if check_dtypes and x.dtype != y.dtype:
                raise ValueError(f"Dtype mismatch at {jax.tree_util.keystr(kp)}: expected {x.dtype}, got {y.dtype}")

        # 使用 tree_map_with_path 遍历 PyTree 的所有路径
        jax.tree_util.tree_map_with_path(check, expected, got)
