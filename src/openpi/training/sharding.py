# 数据分片模块。
#
# 本模块提供了 JAX 的数据分片功能，用于支持 FSDP（Fully Sharded Data Parallel）训练:
# - 创建分片网格（Mesh）
# - 设置全局网格上下文
# - 应用激活分片约束
# - 自动计算参数分片策略
#
# 通过 FSDP 可以在多个设备上分片模型参数，减少每个设备的内存占用。
#
# This module provides JAX data sharding functionality for supporting FSDP (Fully Sharded Data Parallel) training:
import contextlib
import logging

import jax
import numpy as np

# 批次轴名称
BATCH_AXIS = "batch"
# FSDP 轴名称
FSDP_AXIS = "fsdp"
# 在 FSDP 中，我们在批次和 FSDP 两个轴上分片数据
DATA_AXIS = (BATCH_AXIS, FSDP_AXIS)


class _MeshState:
    # 网格状态管理类。
    #
    # 用于跟踪当前活动的分片网格。
    active_mesh: jax.sharding.Mesh | None = None


def make_mesh(num_fsdp_devices: int) -> jax.sharding.Mesh:
    # 创建分片网格。
    #
    # 根据 FSDP 设备数创建一个二维网格，第一维是批次轴，第二维是 FSDP 轴。
    #
    # Args:
    #     num_fsdp_devices: FSDP 设备数量
    #
    # Returns:
    #     jax.sharding.Mesh 分片网格对象
    #
    # Raises:
    #     ValueError: 如果设备总数不能被 FSDP 设备数整除
    if jax.device_count() % num_fsdp_devices != 0:
        raise ValueError(
            f"Number of devices {jax.device_count()} must be divisible by the number of FSDP devices {num_fsdp_devices}."
        )
    # 计算网格形状：(批次并行度, FSDP并行度)
    mesh_shape = (jax.device_count() // num_fsdp_devices, num_fsdp_devices)
    return jax.make_mesh(mesh_shape, (BATCH_AXIS, FSDP_AXIS))


@contextlib.contextmanager
def set_mesh(mesh: jax.sharding.Mesh):
    r"""设置全局网格上下文。

    将网格深入模块树是极麻烦的；在 JAX 团队提供更好的 API 之前，
    像这样的自定义上下文管理器是维护对全局网格引用的推荐方式。
    这仅在下面的 `activation_sharding_constraint` 中使用。

    Args:
        mesh: 要设置的分片网格

    Yields:

    Raises:
        ValueError: 如果尝试嵌套设置网格
    """
    if _MeshState.active_mesh is not None:
        raise ValueError("Cannot nest set_mesh context managers.")
    _MeshState.active_mesh = mesh
    try:
        yield
    finally:
        _MeshState.active_mesh = None


def activation_sharding_constraint(pytree):
    # 应用激活分片约束。
    #
    # 如果设置了全局网格，对输入的 pytree 应用分片约束。
    # 这用于确保激活值在 FSDP 训练中被正确分片。
    #
    # Args:
    #     pytree: 输入的 pytree（通常是激活值）
    #
    # Returns:
    #     应用分片约束后的 pytree，如果没有设置网格则原样返回
    if _MeshState.active_mesh is None:
        return pytree
    return jax.lax.with_sharding_constraint(
        pytree, jax.sharding.NamedSharding(_MeshState.active_mesh, jax.sharding.PartitionSpec(DATA_AXIS))
    )


def fsdp_sharding(
    pytree,
    mesh: jax.sharding.Mesh,
    *,
    min_size_mbytes: int = 4,  # 4 MiB
    log: bool = False,
):
    r"""对 pytree 应用 FSDP 分片。

    基于网格形状自动计算每个数组的最佳分片策略：
    - 标量和向量被复制到所有设备
    - 小数组（小于 min_size_mbytes）被复制
    - 矩阵和更大的张量沿最大且可被 FSDP 维度整除的轴分片

    Automatically computes the best sharding strategy for each array:

    Args:
        pytree: 要应用分片的 pytree，只有数组类型会被考虑分片
        mesh: 用于应用分片的网格
        min_size_mbytes: 数组的最小大小（MiB），小于此值的数组将被复制
        log: 如果为 True，将记录分片决策

    Returns:
        分片后的 pytree
    """
    min_size_bytes = min_size_mbytes * 2**20

    def _shard_arr(kp, array: jax.ShapeDtypeStruct):
        # 对单个数组计算分片策略。
        #
        # 如果 FSDP 实际上不会被使用，复制所有内容以避免不必要的日志记录
        if mesh.shape[FSDP_AXIS] == 1:
            return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
        # 复制标量和向量数组
        if not hasattr(array, "shape"):
            return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
        if len(array.shape) < 2:
            return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
        # 复制小数组
        if (arr_size := np.prod(array.shape) * np.dtype(array.dtype).itemsize) < min_size_bytes:
            return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

        # 沿最大且可被 FSDP 维度整除的轴分片矩阵和更大的张量
        # 从大到小排序维度
        axes = np.argsort(array.shape)[::-1]
        spec = [None] * len(axes)
        for i in axes:
            if array.shape[i] % mesh.shape[FSDP_AXIS] == 0:
                if log:
                    logging.info(
                        f"Sharding {jax.tree_util.keystr(kp)} of shape {array.shape} ({arr_size / 2**20:.2f} MiB) along axis {i}"
                    )
                spec[i] = FSDP_AXIS
                return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(*spec))

        # 如果未找到有效分片策略，复制数组
        if log:
            logging.warning(
                f"Could not find a valid sharding for {jax.tree_util.keystr(kp)} of shape {array.shape} with mesh of shape {mesh.shape}"
            )
        return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    return jax.tree_util.tree_map_with_path(_shard_arr, pytree)
