# 数据加载器测试模块。
#
# 本模块包含对数据加载器功能的单元测试，包括:
# - TorchDataLoader 的基本功能测试
# - 无限迭代测试
# - 并行数据加载测试
# - 假数据集测试
# - 真实数据集测试
#
# This module contains unit tests for data loader functionality, including:
import dataclasses

import jax

from openpi.models import pi0_config
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader


def test_torch_data_loader():
    # 测试 TorchDataLoader 的基本功能。
    #
    # 验证数据加载器能够正确生成指定数量的批次，且每个批次的大小正确。
    #
    # 创建模型配置和数据集
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 16)

    # 创建数据加载器，本地批次大小为4，限制为2个批次
    loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=4,
        num_batches=2,
    )
    batches = list(loader)

    # 验证生成了2个批次
    assert len(batches) == 2
    # 验证每个批次的所有叶子节点形状的第一维（批次维度）都是4
    for batch in batches:
        assert all(x.shape[0] == 4 for x in jax.tree.leaves(batch))


def test_torch_data_loader_infinite():
    # 测试 TorchDataLoader 的无限迭代功能。
    #
    # 验证当不指定 num_batches 时，数据加载器可以无限循环。
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 4)

    # 创建数据加载器，不指定 num_batches（无限迭代）
    loader = _data_loader.TorchDataLoader(dataset, local_batch_size=4)
    data_iter = iter(loader)

    # 测试可以获取10个批次（超过数据集大小）
    for _ in range(10):
        _ = next(data_iter)


def test_torch_data_loader_parallel():
    # 测试 TorchDataLoader 的并行数据加载功能。
    #
    # 验证使用多工作进程时数据加载仍然正常工作。
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 10)

    # 创建使用2个工作进程的数据加载器
    loader = _data_loader.TorchDataLoader(dataset, local_batch_size=4, num_batches=2, num_workers=2)
    batches = list(loader)

    # 验证生成了2个批次
    assert len(batches) == 2

    # 验证每个批次的形状正确
    for batch in batches:
        assert all(x.shape[0] == 4 for x in jax.tree.leaves(batch))


def test_with_fake_dataset():
    # 使用假数据集测试数据加载器的创建和功能。
    #
    # 验证通过配置创建的数据加载器能够正常工作。
    #
    # 获取调试配置（使用假数据）
    config = _config.get_config("debug")

    # 创建数据加载器，跳过归一化统计，限制为2个批次
    loader = _data_loader.create_data_loader(config, skip_norm_stats=True, num_batches=2)
    batches = list(loader)

    # 验证生成了2个批次
    assert len(batches) == 2

    # 验证每个批次的所有叶子节点的批次维度与配置中的批次大小一致
    for batch in batches:
        assert all(x.shape[0] == config.batch_size for x in jax.tree.leaves(batch))

    # 验证动作形状为 (batch_size, action_horizon, action_dim)
    for _, actions in batches:
        assert actions.shape == (config.batch_size, config.model.action_horizon, config.model.action_dim)


def test_with_real_dataset():
    # 使用真实数据集测试数据加载器的创建和功能。
    #
    # 验证可以正确创建真实数据集的数据加载器并获取数据。
    #
    # 获取 Aloha Sim 配置
    config = _config.get_config("pi0_aloha_sim")
    # 修改批次大小为4以便测试
    config = dataclasses.replace(config, batch_size=4)

    # 创建数据加载器，跳过归一化统计（因为可能没有可用数据），启用打乱，限制为2个批次
    loader = _data_loader.create_data_loader(
        config,
        # 跳过因为我们可能没有可用数据
        skip_norm_stats=True,
        num_batches=2,
        shuffle=True,
    )
    # 确保可以获取数据配置
    assert loader.data_config().repo_id == config.data.repo_id

    batches = list(loader)

    # 验证生成了2个批次
    assert len(batches) == 2

    # 验证动作形状正确
    for _, actions in batches:
        assert actions.shape == (config.batch_size, config.model.action_horizon, config.model.action_dim)
