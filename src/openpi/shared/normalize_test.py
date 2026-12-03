# 归一化工具模块的测试文件。
#
# 此模块包含对 normalize.py 中统计计算功能的单元测试，
# 主要测试 RunningStats 类的各种功能：
# - 增量更新和统计计算
# - 序列化和反序列化
# - 多批次维度处理
#
# 测试验证 RunningStats 的计算结果与 NumPy 的标准计算结果一致。
import numpy as np

import openpi.shared.normalize as normalize


def test_normalize_update():
    # 测试 RunningStats 的增量更新功能。
    #
    # 验证：
    # - 多次调用 update() 后计算的均值与 numpy 结果一致
    # - 多次调用 update() 后计算的标准差与 numpy 结果一致
    #
    # 测试方法：
    # 创建一个 (4, 3) 的数组，逐行更新，然后比较结果与 numpy 的整体计算结果。
    # 创建测试数据：4个长度为3的向量
    # 形状: (4, 3)
    arr = np.arange(12).reshape(4, 3)

    # 使用 RunningStats 增量计算
    stats = normalize.RunningStats()
    for i in range(len(arr)):
        # 一次更新一个向量
        stats.update(arr[i : i + 1])
    results = stats.get_statistics()

    # 验证结果与 numpy 的整体计算一致
    # 均值检查
    assert np.allclose(results.mean, np.mean(arr, axis=0))
    # 标准差检查
    assert np.allclose(results.std, np.std(arr, axis=0))


def test_serialize_deserialize():
    # 测试统计数据的序列化和反序列化功能。
    #
    # 验证：
    # - 序列化后的数据可以正确反序列化
    # - 反序列化后的均值与原数据一致
    # - 反序列化后的标准差与原数据一致
    # 创建统计数据
    stats = normalize.RunningStats()
    # 4个长度为3的向量
    stats.update(np.arange(12).reshape(4, 3))

    # 序列化
    norm_stats = {"test": stats.get_statistics()}
    # 反序列化
    norm_stats2 = normalize.deserialize_json(normalize.serialize_json(norm_stats))
    # 验证数据完整性
    assert np.allclose(norm_stats["test"].mean, norm_stats2["test"].mean)
    assert np.allclose(norm_stats["test"].std, norm_stats2["test"].std)


def test_multiple_batch_dimensions():
    # 测试 RunningStats 处理多批次维度的能力。
    #
    # 验证：
    # - 可以正确处理多维批次输入，如 (2, 3, 4)
    # - 除最后一维外的所有维度被正确展平
    # - 计算结果与 numpy 的手动展平计算结果一致
    #
    # 测试方法：
    # 创建形状为 (2, 3, 4) 的数据，其中 4 是向量维度，
    # 验证 RunningStats 将其视为 (6, 4) 进行处理。
    # 测试数据：(2, 3, 4)，其中 4 是向量维度
    batch_shape = (2, 3, 4)
    arr = np.random.rand(*batch_shape)

    # 使用 RunningStats 计算
    stats = normalize.RunningStats()
    # 应该将 (2, 3, 4) 展平为 (6, 4)
    stats.update(arr)
    results = stats.get_statistics()

    # 手动展平并计算期望的统计信息
    flattened = arr.reshape(-1, arr.shape[-1])  # (6, 4)
    expected_mean = np.mean(flattened, axis=0)
    expected_std = np.std(flattened, axis=0)

    # 验证结果一致
    assert np.allclose(results.mean, expected_mean)
    assert np.allclose(results.std, expected_std)
