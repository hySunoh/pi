# Flax NNX 框架的实用工具模块。
#
# 此模块提供用于 Flax NNX（神经网络扩展）框架的辅助函数和类，
# 主要解决 NNX 与标准 JAX JIT 编译的兼容性问题，以及提供状态过滤工具。
#
# 主要功能：
# - module_jit: 对 NNX 模块方法进行 JIT 编译的替代方案
# - PathRegex: 使用正则表达式匹配 NNX 模块路径的过滤器
# - state_map: 对 NNX 状态应用函数（支持过滤）
#
# 背景说明：
# 标准的 nnx.jit 在某些情况下会占用过多内存，因为它需要跟踪模块状态变化。
# module_jit 通过冻结模块状态来避免这个问题，提供与 jax.jit 类似的性能。
#
# 示例：
#     import flax.nnx as nnx
#     from openpi.shared import nnx_utils
#
#     class MyModule(nnx.Module):
#         def __init__(self):
#             self.linear = nnx.Linear(10, 10, rngs=nnx.Rngs(0))
#
#         def __call__(self, x):
#             return self.linear(x)
from collections.abc import Callable
import dataclasses
import functools
import inspect
import re
from typing import Any, ParamSpec, TypeVar

import flax.nnx as nnx
import jax

# 泛型类型变量
# 参数规范类型
P = ParamSpec("P")
# 返回类型
R = TypeVar("R")


def module_jit(meth: Callable[P, R], *jit_args, **jit_kwargs) -> Callable[P, R]:
    r"""对 NNX 模块方法进行 JIT 编译的高阶函数，同时冻结模块状态。

    为什么不用 nnx.jit？因为在某些情况下，直接将 nnx.jit 应用于 nnx.Module 方法
    （无论绑定或未绑定）会占用比必要更多的内存。这可能与必须跟踪模块突变有关。
    此外，nnx.jit 相比标准 jax.jit 有一些固有的开销，因为每次调用都必须遍历
    NNX 模块图。详见 https://github.com/google/flax/discussions/4224。

    module_jit 通过冻结模块状态来避免这些问题。返回的函数与原始方法行为完全相同，
    除了模块状态被冻结为调用 module_jit 时的状态。meth 中对模块的突变仍然被允许，
    但在方法调用完成后会被丢弃。

    Args:
        meth: 要 JIT 编译的绑定方法，必须是 nnx.Module 的实例方法
        *jit_args: 传递给 jax.jit 的位置参数
        **jit_kwargs: 传递给 jax.jit 的关键字参数

    Returns:
        JIT 编译后的函数，接口与原始方法相同

    Raises:
        ValueError: 如果 meth 不是 nnx.Module 的绑定方法

    Example:
        >>> class MyModule(nnx.Module):
        ...     def __init__(self):
        ...         self.linear = nnx.Linear(10, 10, rngs=nnx.Rngs(0))
        ...
        ...     @nnx_utils.module_jit
        ...     def forward(self, x):
        ...         return self.linear(x)
        >>>
        >>> module = MyModule()
        >>> output = module.forward(jnp.ones((5, 10)))  # JIT 编译执行
    """
    # 验证输入是 nnx.Module 的绑定方法
    if not (inspect.ismethod(meth) and isinstance(meth.__self__, nnx.Module)):
        raise ValueError("module_jit must only be used on bound methods of nnx.Modules.")

    # 分割模块为图定义和状态
    # graphdef: 模块的结构定义
    # state: 模块的参数和变量状态
    graphdef, state = nnx.split(meth.__self__)

    # 定义要 JIT 编译的纯函数
    def fun(state: nnx.State, *args: P.args, **kwargs: P.kwargs) -> R:
        # 合并图定义和状态，重建模块
        module = nnx.merge(graphdef, state)
        # 调用原始方法（注意使用 __func__ 获取未绑定的方法）
        return meth.__func__(module, *args, **kwargs)

    # 对纯函数进行 JIT 编译
    jitted_fn = jax.jit(fun, *jit_args, **jit_kwargs)

    # 创建包装函数，保持原始方法的接口
    @functools.wraps(meth)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        # 传入冻结的状态
        return jitted_fn(state, *args, **kwargs)

    return wrapper


@dataclasses.dataclass(frozen=True)
class PathRegex:
    r"""使用正则表达式匹配路径的 NNX 过滤器。

    默认情况下，路径使用 `/` 分隔符连接。可以通过设置 `sep` 参数来覆盖。
    这个过滤器可以用于 nnx.State.filter 等操作，选择性地处理模块状态。

    Attributes:
        pattern: 正则表达式模式，可以是字符串或已编译的 Pattern 对象
        sep: 路径分隔符，默认为 "/"

    Example:
        >>> # 匹配所有以 "linear" 开头的路径
        >>> filter = PathRegex("linear.*")
        >>> filtered_state = state.filter(filter)
        >>>
        >>> # 使用自定义分隔符
        >>> filter = PathRegex("layer\\.0\\.weight", sep=".")
        >>> filtered_state = state.filter(filter)
    """

    # 正则表达式模式
    pattern: str | re.Pattern
    # 路径分隔符
    sep: str = "/"

    def __post_init__(self):
        # 初始化后处理：将字符串模式编译为正则表达式对象。
        if not isinstance(self.pattern, re.Pattern):
            # 使用 object.__setattr__ 因为 dataclass 是 frozen 的
            object.__setattr__(self, "pattern", re.compile(self.pattern))

    def __call__(self, path: nnx.filterlib.PathParts, x: Any) -> bool:
        # 执行路径匹配。
        #
        # Args:
        #     path: 路径部分元组，如 ('layer1', 'linear', 'kernel')
        #     x: 路径对应的值（在此过滤器中不使用）
        #
        # Returns:
        #     如果路径匹配正则表达式则返回 True，否则返回 False
        # 将路径部分连接为字符串
        joined_path = self.sep.join(str(x) for x in path)
        assert isinstance(self.pattern, re.Pattern)
        # 使用正则表达式匹配完整路径
        return self.pattern.fullmatch(joined_path) is not None


def state_map(state: nnx.State, filter: nnx.filterlib.Filter, fn: Callable[[Any], Any]) -> nnx.State:
    r"""对匹配过滤器的叶子节点应用函数。

    这是 nnx.State.map 的增强版本，允许只处理匹配特定过滤器的叶子节点，
    同时保持其他叶子节点不变。

    Args:
        state: 要处理的 NNX 状态对象
        filter: NNX 过滤器，用于选择要处理的叶子节点
        fn: 应用到匹配叶子节点的函数

    Returns:
        处理后的新状态对象

    Example:
        >>> # 将所有匹配的参数乘以 2
        >>> def double(x):
        ...     return x * 2
        >>>
        >>> # 只处理路径包含 "kernel" 的参数
        >>> new_state = state_map(state, PathRegex(".*kernel.*"), double)
        >>>
        >>> # 只处理浮点数参数
        >>> new_state = state_map(state, nnx.filterlib.IsInstance(jnp.ndarray), lambda x: x * 0.9)
    """
    # 获取所有匹配过滤器的键
    filtered_keys = set(state.filter(filter).flat_state())
    # 对匹配的键应用函数，其他保持不变
    return state.map(lambda k, v: fn(v) if k in filtered_keys else v)
