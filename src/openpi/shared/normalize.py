# 数据统计和归一化工具模块。
#
# 此模块提供用于计算数据流式统计信息（均值、标准差、分位数）的工具，
# 支持增量更新（在线学习），适用于大规模数据集的处理。
#
# 主要功能：
# - NormStats: 归一化统计数据的 Pydantic 数据类
# - RunningStats: 流式统计计算器，支持增量更新
# - 序列化/反序列化：支持 JSON 格式的保存和加载
#
# 应用场景：
# - 机器人动作数据的归一化
# - 神经网络训练时的数据预处理
# - 大规模数据集的统计信息计算
#
# 统计信息包括：
# - mean: 均值
# - std: 标准差
# - q01: 1% 分位数（可选）
# - q99: 99% 分位数（可选）
#
# 示例：
#     import numpy as np
#     from openpi.shared import normalize
#
#     # 创建统计计算器
#     stats = normalize.RunningStats()
#
#     # 增量更新数据
#     for batch in data_loader:
#         stats.update(batch)
#
#     # 获取统计信息
#     result = stats.get_statistics()
#     print(f"Mean: {result.mean}, Std: {result.std}")
#
#     # 保存到文件
#     normalize.save("/path/to/stats", {"action": result})
import json
import pathlib

import numpy as np
import numpydantic
import pydantic


@pydantic.dataclasses.dataclass
class NormStats:
    # 归一化统计数据类。
    #
    # 使用 Pydantic 和 numpydantic 实现类型安全的 numpy 数组数据类，
    # 支持自动验证和序列化。
    #
    # Attributes:
    #     mean: 均值数组
    #     std: 标准差数组
    #     q01: 1% 分位数数组（可选），用于异常值检测
    #     q99: 99% 分位数数组（可选），用于异常值检测
    #
    # Example:
    #     >>> stats = NormStats(
    #     ...     mean=np.array([0.5, 0.3]),
    #     ...     std=np.array([0.1, 0.2]),
    #     ...     q01=np.array([0.2, 0.1]),
    #     ...     q99=np.array([0.8, 0.6])
    #     ... )
    # 均值
    mean: numpydantic.NDArray
    # 标准差
    std: numpydantic.NDArray
    # 1% 分位数（可选）
    q01: numpydantic.NDArray | None = None
    # 99% 分位数（可选）
    q99: numpydantic.NDArray | None = None


class RunningStats:
    r"""流式统计计算器。

    用于增量计算一批向量的统计信息（均值、标准差、分位数）。
    支持多次调用 update() 方法分批添加数据，适用于无法一次性加载到内存的大规模数据集。

    使用 Welford 算法计算均值和方差，使用直方图法计算分位数。

    Attributes:
        _count: 已处理的样本总数
        _mean: 当前均值
        _mean_of_squares: 当前平方的均值（用于计算方差）
        _min: 最小值
        _max: 最大值
        _histograms: 各维度的直方图
        _bin_edges: 直方图的 bins 边界
        _num_quantile_bins: 用于分位数计算的直方图 bins 数量

    Example:
        >>> stats = RunningStats()
        >>> stats.update(np.random.randn(100, 10))  # 第一批数据
        >>> stats.update(np.random.randn(50, 10))   # 第二批数据
        >>> result = stats.get_statistics()
    """

    def __init__(self):
        # 初始化 RunningStats 实例。
        # 样本计数
        self._count = 0
        # 均值
        self._mean = None
        # 平方的均值
        self._mean_of_squares = None
        # 最小值
        self._min = None
        # 最大值
        self._max = None
        # 直方图列表
        self._histograms = None
        # 直方图 bins 边界
        self._bin_edges = None
        # 直方图 bins 数量（用于分位数计算）
        self._num_quantile_bins = 5000

    def update(self, batch: np.ndarray) -> None:
        r"""
        使用一批向量更新运行统计信息。

        支持任意批次数量的输入，除最后一维外的所有维度都被视为批次数组。

        Args:
            batch: 输入数据数组，形状为 [..., vector_length]
                   其中 ... 表示任意数量的批次数组维度，
                   vector_length 是向量长度（特征维度）

        Raises:
            ValueError: 如果新数据的向量长度与之前的数据不匹配

        Example:
            >>> stats = RunningStats()
            >>> # 输入形状 (2, 3, 4)，其中 4 是向量长度
            >>> stats.update(np.random.randn(2, 3, 4))
            >>> # 输入形状 (10, 4)
            >>> stats.update(np.random.randn(10, 4))
        """
        # 将除最后一维外的所有维度展平为批次维度
        batch = batch.reshape(-1, batch.shape[-1])
        num_elements, vector_length = batch.shape
        if self._count == 0:
            # 第一次更新：初始化所有统计信息
            self._mean = np.mean(batch, axis=0)
            self._mean_of_squares = np.mean(batch**2, axis=0)
            self._min = np.min(batch, axis=0)
            self._max = np.max(batch, axis=0)
            # 初始化每个维度的直方图
            self._histograms = [np.zeros(self._num_quantile_bins) for _ in range(vector_length)]
            self._bin_edges = [
                np.linspace(self._min[i] - 1e-10, self._max[i] + 1e-10, self._num_quantile_bins + 1)
                for i in range(vector_length)
            ]
        else:
            # 验证向量长度一致
            if vector_length != self._mean.size:
                raise ValueError("The length of new vectors does not match the initialized vector length.")
            # 更新最小值和最大值
            new_max = np.max(batch, axis=0)
            new_min = np.min(batch, axis=0)
            max_changed = np.any(new_max > self._max)
            min_changed = np.any(new_min < self._min)
            self._max = np.maximum(self._max, new_max)
            self._min = np.minimum(self._min, new_min)

            # 如果极值发生变化，需要调整直方图的 bins
            if max_changed or min_changed:
                self._adjust_histograms()

        # 更新样本计数
        self._count += num_elements

        # 计算当前批次的统计信息
        batch_mean = np.mean(batch, axis=0)
        batch_mean_of_squares = np.mean(batch**2, axis=0)

        # 使用 Welford 算法更新均值和平方的均值
        # 公式：new_mean = old_mean + (batch_mean - old_mean) * (batch_size / total_count)
        self._mean += (batch_mean - self._mean) * (num_elements / self._count)
        self._mean_of_squares += (batch_mean_of_squares - self._mean_of_squares) * (num_elements / self._count)

        # 更新直方图
        self._update_histograms(batch)

    def get_statistics(self) -> NormStats:
        r"""
        计算并返回到目前为止处理的向量的统计信息。

        Returns:
            NormStats: 包含均值、标准差、1% 分位数和 99% 分位数的数据类

        Raises:
            ValueError: 如果处理的向量少于 2 个（无法计算有意义的统计信息）

        Example:
            >>> stats = RunningStats()
            >>> stats.update(np.random.randn(100, 10))
            >>> result = stats.get_statistics()
            >>> print(f"Mean: {result.mean}")
            >>> print(f"Std: {result.std}")
        """
        if self._count < 2:
            raise ValueError("Cannot compute statistics for less than 2 vectors.")

        # 计算方差：E[x^2] - (E[x])^2
        variance = self._mean_of_squares - self._mean**2
        # 标准差，确保非负
        stddev = np.sqrt(np.maximum(0, variance))
        # 计算分位数
        q01, q99 = self._compute_quantiles([0.01, 0.99])
        return NormStats(mean=self._mean, std=stddev, q01=q01, q99=q99)

    def _adjust_histograms(self):
        r"""当最小值或最大值变化时调整直方图的 bins。

        将现有直方图的数据重新分配到新的 bins 中，以适应新的数值范围。
        这是一个内部方法，由 update() 在需要时调用。
        """
        for i in range(len(self._histograms)):
            old_edges = self._bin_edges[i]
            # 创建新的 bins 边界
            new_edges = np.linspace(self._min[i], self._max[i], self._num_quantile_bins + 1)

            # 将现有直方图计数重新分配到新的 bins
            new_hist, _ = np.histogram(old_edges[:-1], bins=new_edges, weights=self._histograms[i])

            self._histograms[i] = new_hist
            self._bin_edges[i] = new_edges

    def _update_histograms(self, batch: np.ndarray) -> None:
        r"""使用新向量更新直方图。

        Args:
            batch: 输入数据数组，形状为 [num_samples, vector_length]

        Note:
            这是内部方法，由 update() 调用。
        """
        for i in range(batch.shape[1]):
            # 计算第 i 个维度的直方图
            hist, _ = np.histogram(batch[:, i], bins=self._bin_edges[i])
            self._histograms[i] += hist

    def _compute_quantiles(self, quantiles):
        r"""基于直方图计算分位数。

        Args:
            quantiles: 要计算的分位数列表，如 [0.01, 0.99]

        Returns:
            每个分位数对应的值的列表

        Note:
            使用累积和搜索找到对应于目标累积计数的 bin。
            这是内部方法，由 get_statistics() 调用。
        """
        results = []
        for q in quantiles:
            # 目标累积计数
            target_count = q * self._count
            q_values = []
            for hist, edges in zip(self._histograms, self._bin_edges, strict=True):
                # 计算累积和
                cumsum = np.cumsum(hist)
                # 找到目标计数所在的 bin
                idx = np.searchsorted(cumsum, target_count)
                # 返回 bin 的边界值
                q_values.append(edges[idx])
            results.append(np.array(q_values))
        return results


class _NormStatsDict(pydantic.BaseModel):
    # NormStats 字典的 Pydantic 模型（内部使用）。
    #
    # 用于序列化和反序列化，将 NormStats 对象包装为字典形式。
    #
    # Attributes:
    #     norm_stats: 字符串到 NormStats 的映射字典
    #
    # Note:
    #     这是内部类，用户通常不直接使用。
    norm_stats: dict[str, NormStats]


def serialize_json(norm_stats: dict[str, NormStats]) -> str:
    r"""将归一化统计信息序列化为 JSON 字符串。

    Args:
        norm_stats: 名称到 NormStats 的映射字典

    Returns:
        JSON 格式的字符串

    Example:
        >>> stats = {"action": NormStats(mean=np.array([0.5]), std=np.array([0.1]))}
        >>> json_str = serialize_json(stats)
        >>> print(json_str)
    """
    return _NormStatsDict(norm_stats=norm_stats).model_dump_json(indent=2)


def deserialize_json(data: str) -> dict[str, NormStats]:
    r"""从 JSON 字符串反序列化归一化统计信息。

    Args:
        data: JSON 格式的字符串

    Returns:
        名称到 NormStats 的映射字典

    Example:
        >>> json_str = '{"norm_stats": {"action": {"mean": [0.5], "std": [0.1]}}}'
        >>> stats = deserialize_json(json_str)
    """
    return _NormStatsDict(**json.loads(data)).norm_stats


def save(directory: pathlib.Path | str, norm_stats: dict[str, NormStats]) -> None:
    r"""将归一化统计信息保存到目录。

    将统计数据序列化为 JSON 格式并保存到指定目录的 norm_stats.json 文件中。

    Args:
        directory: 保存目录的路径
        norm_stats: 要保存的统计信息字典

    Example:
        >>> stats = {"action": running_stats.get_statistics()}
        >>> normalize.save("/path/to/stats", stats)
    """
    path = pathlib.Path(directory) / "norm_stats.json"
    # 确保父目录存在
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialize_json(norm_stats))


def load(directory: pathlib.Path | str) -> dict[str, NormStats]:
    r"""从目录加载归一化统计信息。

    从指定目录的 norm_stats.json 文件中加载统计数据。

    Args:
        directory: 包含 norm_stats.json 的目录路径

    Returns:
        名称到 NormStats 的映射字典

    Raises:
        FileNotFoundError: 如果找不到统计文件

    Example:
        >>> stats = normalize.load("/path/to/stats")
        >>> print(stats["action"].mean)
    """
    path = pathlib.Path(directory) / "norm_stats.json"
    if not path.exists():
        raise FileNotFoundError(f"Norm stats file not found at: {path}")
    return deserialize_json(path.read_text())
