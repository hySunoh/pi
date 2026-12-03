# 数据加载器模块。
#
# 本模块提供了多种数据加载实现，支持:
# - LeRobot 数据集加载（标准数据加载）
# - RLDS 数据集加载（用于大型数据集如 DROID）
# - 假数据生成（用于调试）
# - 数据转换和批处理
#
# 支持 JAX 和 PyTorch 两种框架。
#
# This module provides various data loading implementations, supporting:
from collections.abc import Iterator, Sequence
import logging
import multiprocessing
import os
import typing
from typing import Literal, Protocol, SupportsIndex, TypeVar

import jax
import jax.numpy as jnp
import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
import numpy as np
import torch

import openpi.models.model as _model
import openpi.training.config as _config
from openpi.training.droid_rlds_dataset import DroidRldsDataset
import openpi.transforms as _transforms

T_co = TypeVar("T_co", covariant=True)


class Dataset(Protocol[T_co]):
    r"""随机访问数据集接口。
    """

    def __getitem__(self, index: SupportsIndex) -> T_co:
        # 获取指定索引的数据样本。
        raise NotImplementedError("Subclasses of Dataset should implement __getitem__.")

    def __len__(self) -> int:
        # 返回数据集大小。
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class IterableDataset(Protocol[T_co]):
    r"""可迭代数据集接口。
    """

    def __iter__(self) -> Iterator[T_co]:
        # 返回数据迭代器。
        raise NotImplementedError("Subclasses of IterableDataset should implement __iter__.")

    def __len__(self) -> int:
        # 返回数据集大小。
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class DataLoader(Protocol[T_co]):
    r"""数据加载器接口。
    """

    def data_config(self) -> _config.DataConfig:
        r"""获取此数据加载器的数据配置。
        """
        raise NotImplementedError("Subclasses of DataLoader should implement data_config.")

    def __iter__(self) -> Iterator[T_co]:
        # 返回批次数据的迭代器。
        raise NotImplementedError("Subclasses of DataLoader should implement __iter__.")


class TransformedDataset(Dataset[T_co]):
    # 应用转换后的数据集包装器。
    #
    # 对基础数据集应用一系列数据转换。
    #
    # Args:
    #     dataset: 基础数据集
    #     transforms: 要应用的转换函数列表
    def __init__(self, dataset: Dataset, transforms: Sequence[_transforms.DataTransformFn]):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)

    def __getitem__(self, index: SupportsIndex) -> T_co:
        # 获取样本并应用转换
        return self._transform(self._dataset[index])

    def __len__(self) -> int:
        return len(self._dataset)


class IterableTransformedDataset(IterableDataset[T_co]):
    # 可迭代数据集的转换包装器。
    #
    # 支持批量数据转换，会将批次拆分为单个样本进行转换后重新组合。
    #
    # Args:
    #     dataset: 基础可迭代数据集
    #     transforms: 要应用的转换函数列表
    #     is_batched: 输入数据是否已经是批量的
    def __init__(
        self,
        dataset: IterableDataset,
        transforms: Sequence[_transforms.DataTransformFn],
        *,
        is_batched: bool = False,
    ):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)
        self._is_batched = is_batched

    def __iter__(self):
        for sample in self._dataset:
            if self._is_batched:
                # 转换设计为应用于单个样本，因此需要将批次拆分为单个样本
                # 单独应用转换，然后重新组合
                batch_size = next(v.shape[0] for v in sample.values())

                # 使用 tree_map 将批次拆分为单个样本
                individual_samples = [jax.tree.map(lambda x: x[i], sample) for i in range(batch_size)]  # noqa: B023

                # 转换每个样本
                transformed = [self._transform(s) for s in individual_samples]

                # 使用 tree_map 重新组合批次
                yield jax.tree.map(lambda *x: np.stack(x, axis=0), *transformed)
            else:
                yield self._transform(sample)

    def __len__(self) -> int:
        # 变换包装器不改变底层数据集的长度，直接转发其长度定义。
        return len(self._dataset)


class FakeDataset(Dataset):
    # 假数据集，用于调试和测试。
    #
    # 根据模型配置生成随机数据样本。
    #
    # Args:
    #     model_config: 模型配置，用于确定数据规格
    #     num_samples: 数据集中的样本数量
    def __init__(self, model_config: _model.BaseModelConfig, num_samples: int):
        self._num_samples = num_samples
        self._observation_spec, self._action_spec = model_config.inputs_spec()

    def __getitem__(self, index: SupportsIndex) -> dict:
        # 使用索引作为随机种子以确保可重复性
        rng = jax.random.key(index.__index__())

        def make_from_spec(spec: jax.ShapeDtypeStruct):
            # 根据规格生成随机数据。
            nonlocal rng
            rng, data_rng = jax.random.split(rng)
            # 移除批次维度
            shape = spec.shape[1:]
            if spec.dtype == jnp.float32:
                return jax.random.uniform(data_rng, shape=shape, minval=-1.0, maxval=1.0)
            if spec.dtype == jnp.int32:
                return jax.random.randint(data_rng, shape=shape, minval=0, maxval=2048)
            return jnp.zeros(shape=shape, dtype=spec.dtype)

        # 根据规格生成观察和动作数据
        observation = jax.tree.map(make_from_spec, self._observation_spec)
        action = jax.tree.map(make_from_spec, self._action_spec)

        return {
            **observation.to_dict(),
            "actions": action,
        }

    def __len__(self) -> int:
        # 返回配置的伪样本数量，用于调试加载器和训练循环的长度逻辑。
        return self._num_samples


def create_torch_dataset(
    data_config: _config.DataConfig, action_horizon: int, model_config: _model.BaseModelConfig
) -> Dataset:
    r"""创建用于训练的 PyTorch 数据集。

    Args:
        data_config: 数据配置
        action_horizon: 动作预测范围
        model_config: 模型配置

    Returns:
        创建的数据集

    Args:

    Returns:
    """
    repo_id = data_config.repo_id
    if repo_id is None:
        raise ValueError("Repo ID is not set. Cannot create dataset.")
    if repo_id == "fake":
        return FakeDataset(model_config, num_samples=1024)

    # 获取数据集元数据
    dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(repo_id)
    # 创建 LeRobot 数据集
    dataset = lerobot_dataset.LeRobotDataset(
        data_config.repo_id,
        delta_timestamps={
            key: [t / dataset_meta.fps for t in range(action_horizon)] for key in data_config.action_sequence_keys
        },
    )

    # 如果需要从任务生成提示词
    if data_config.prompt_from_task:
        dataset = TransformedDataset(dataset, [_transforms.PromptFromLeRobotTask(dataset_meta.tasks)])

    return dataset


def create_rlds_dataset(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    *,
    shuffle: bool = False,
) -> Dataset:
    # 创建 RLDS 数据集（目前仅支持 DROID）。
    #
    # Args:
    #     data_config: 数据配置
    #     action_horizon: 动作预测范围
    #     batch_size: 批次大小
    #     shuffle: 是否打乱数据
    # 目前，我们只支持 DROID 的 RLDS 数据集
    return DroidRldsDataset(
        data_dir=data_config.rlds_data_dir,
        batch_size=batch_size,
        shuffle=shuffle,
        action_chunk_size=action_horizon,
        action_space=data_config.action_space,
        datasets=data_config.datasets,
    )


def transform_dataset(dataset: Dataset, data_config: _config.DataConfig, *, skip_norm_stats: bool = False) -> Dataset:
    r"""通过应用数据转换来转换数据集。

    Args:
        dataset: 原始数据集
        data_config: 数据配置
        skip_norm_stats: 是否跳过归一化统计

    Returns:
        转换后的数据集

    Args:

    Returns:
    """
    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    # 应用转换链：重新打包 -> 数据转换 -> 归一化 -> 模型转换
    return TransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
    )


def transform_iterable_dataset(
    dataset: IterableDataset,
    data_config: _config.DataConfig,
    *,
    skip_norm_stats: bool = False,
    is_batched: bool = False,
) -> IterableDataset:
    r"""通过应用数据转换来转换可迭代数据集。

    Args:
        dataset: 原始可迭代数据集
        data_config: 数据配置
        skip_norm_stats: 是否跳过归一化统计
        is_batched: 输入数据是否已经是批量的
    """
    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    return IterableTransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        is_batched=is_batched,
    )


def create_data_loader(
    config: _config.TrainConfig,
    *,
    sharding: jax.sharding.Sharding | None = None,
    shuffle: bool = False,
    num_batches: int | None = None,
    skip_norm_stats: bool = False,
    framework: Literal["jax", "pytorch"] = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    r"""创建用于训练的数据加载器。

    Args:
        config: 训练配置
        sharding: 数据加载器使用的分片（仅 JAX）
        shuffle: 是否打乱数据
        num_batches: 返回的批次数量
        skip_norm_stats: 是否跳过数据归一化
        framework: 使用的框架（"jax" 或 "pytorch"）

    Returns:
        数据加载器

    Args:

    Returns:
    """
    data_config = config.data.create(config.assets_dirs, config.model)
    logging.info(f"data_config: {data_config}")

    # 根据是否有 RLDS 数据目录选择数据加载器
    if data_config.rlds_data_dir is not None:
        return create_rlds_data_loader(
            data_config,
            action_horizon=config.model.action_horizon,
            batch_size=config.batch_size,
            sharding=sharding,
            shuffle=shuffle,
            num_batches=num_batches,
            skip_norm_stats=skip_norm_stats,
            framework=framework,
        )
    return create_torch_data_loader(
        data_config,
        model_config=config.model,
        action_horizon=config.model.action_horizon,
        batch_size=config.batch_size,
        sharding=sharding,
        shuffle=shuffle,
        num_batches=num_batches,
        num_workers=config.num_workers,
        seed=config.seed,
        skip_norm_stats=skip_norm_stats,
        framework=framework,
    )


def create_torch_data_loader(
    data_config: _config.DataConfig,
    model_config: _model.BaseModelConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    num_workers: int = 0,
    seed: int = 0,
    framework: str = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    r"""创建 PyTorch 数据加载器。

    Args:
        data_config: 数据配置
        model_config: 模型配置
        action_horizon: 动作预测范围
        batch_size: 批次大小
        sharding: 数据加载器使用的分片。如果为 None，将使用单设备分片
        skip_norm_stats: 是否跳过数据归一化
        shuffle: 是否打乱数据
        num_batches: 决定返回的批次数量。如果超过数据集中的批次数量，数据加载器将循环遍历数据集
        num_workers: 工作进程数量。如果为零，数据加载器将在主进程中执行
        seed: 用于打乱数据的种子
        framework: 框架类型（"jax" 或 "pytorch"）
    """
    dataset = create_torch_dataset(data_config, action_horizon, model_config)
    dataset = transform_dataset(dataset, data_config, skip_norm_stats=skip_norm_stats)

    # 对 PyTorch DDP 创建 DistributedSampler 并将批次大小除以 world size
    # 对 JAX，除以进程数
    sampler = None
    if framework == "pytorch":
        if torch.distributed.is_initialized():
            sampler = torch.utils.data.distributed.DistributedSampler(
                dataset,
                num_replicas=torch.distributed.get_world_size(),
                rank=torch.distributed.get_rank(),
                shuffle=shuffle,
                drop_last=True,
            )
            local_batch_size = batch_size // torch.distributed.get_world_size()
        else:
            local_batch_size = batch_size
    else:
        local_batch_size = batch_size // jax.process_count()

    logging.info(f"local_batch_size: {local_batch_size}")
    data_loader = TorchDataLoader(
        dataset,
        local_batch_size=local_batch_size,
        sharding=None if framework == "pytorch" else sharding,
        # 如果使用 sampler 则不进行 shuffle
        shuffle=(sampler is None and shuffle),
        sampler=sampler,
        num_batches=num_batches,
        num_workers=num_workers,
        seed=seed,
        framework=framework,
    )

    return DataLoaderImpl(data_config, data_loader)


def create_rlds_data_loader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    framework: str = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    r"""创建 RLDS 数据加载器。

    注意：此数据加载器需要一些额外的依赖 -- 参见 examples/droid/README_train.md

    Note:

    Args:
        data_config: 数据配置
        action_horizon: 动作预测范围
        batch_size: 批次大小
        sharding: 数据加载器使用的分片。如果为 None，将使用单设备分片
        skip_norm_stats: 是否跳过数据归一化
        shuffle: 是否打乱数据
        num_batches: 决定返回的批次数量
        framework: 框架类型
    """
    if framework == "pytorch":
        raise NotImplementedError("PyTorch RLDS data loader is not supported yet")
    dataset = create_rlds_dataset(data_config, action_horizon, batch_size, shuffle=shuffle)
    dataset = transform_iterable_dataset(dataset, data_config, skip_norm_stats=skip_norm_stats, is_batched=True)

    data_loader = RLDSDataLoader(
        dataset,
        sharding=sharding,
        num_batches=num_batches,
    )

    return DataLoaderImpl(data_config, data_loader)


class TorchDataLoader:
    r"""PyTorch 数据加载器实现。

    包装 PyTorch DataLoader，支持 JAX 分片和无限循环。
    """

    def __init__(
        self,
        dataset,
        local_batch_size: int,
        *,
        sharding: jax.sharding.Sharding | None = None,
        shuffle: bool = False,
        sampler: torch.utils.data.Sampler | None = None,
        num_batches: int | None = None,
        num_workers: int = 0,
        seed: int = 0,
        framework: str = "jax",
    ):
        r"""创建 PyTorch 数据加载器。

        Args:
            dataset: 要加载的数据集
            local_batch_size: 每个进程的本地批次大小
            sharding: 数据加载器使用的分片
            shuffle: 是否打乱数据
            num_batches: 如果提供，决定返回的批次数量
            num_workers: 工作进程数量。如果为零，数据加载器将在主进程中执行
            seed: 用于打乱数据的种子
            framework: 框架类型
        """
        if jax.process_count() > 1:
            raise NotImplementedError("Data loading with multiple processes is not supported.")

        if len(dataset) < local_batch_size:
            raise ValueError(f"Local batch size ({local_batch_size}) is larger than the dataset size ({len(dataset)}).")

        # 存储分片 -- PyTorch 为 None，JAX 为分片对象
        self._sharding = sharding
        if sharding is None and framework == "jax":
            # 默认对 JAX 使用数据并行分片
            self._sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )
        self._num_batches = num_batches

        # 多进程上下文
        mp_context = None
        if num_workers > 0:
            mp_context = multiprocessing.get_context("spawn")

        # 创建随机数生成器并设置种子
        generator = torch.Generator()
        generator.manual_seed(seed)
        self._data_loader = torch.utils.data.DataLoader(
            typing.cast(torch.utils.data.Dataset, dataset),
            batch_size=local_batch_size,
            shuffle=(sampler is None and shuffle),  # Don't shuffle if using sampler
            sampler=sampler,
            num_workers=num_workers,
            multiprocessing_context=mp_context,
            persistent_workers=num_workers > 0,
            collate_fn=_collate_fn,
            worker_init_fn=_worker_init_fn,
            drop_last=True,
            generator=generator,
        )

    @property
    def torch_loader(self) -> torch.utils.data.DataLoader:
        # 获取底层的 PyTorch DataLoader。
        return self._data_loader

    def __iter__(self):
        # 迭代生成批次数据。
        #
        # 支持无限循环，当数据集遍历完后会自动重新开始。
        num_items = 0
        while True:
            data_iter = iter(self._data_loader)
            while True:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                try:
                    batch = next(data_iter)
                except StopIteration:
                    # 数据集已耗尽，创建新迭代器并重新开始
                    break
                num_items += 1
                # 对于 JAX，转换为分片数组；对于 PyTorch，返回 torch 张量
                if self._sharding is not None:
                    yield jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)
                else:
                    yield jax.tree.map(torch.as_tensor, batch)


def _collate_fn(items):
    r"""将批次元素整理成批处理的 numpy 数组。
    """
    # 确保在堆叠之前转换为 numpy 数组，因为某些传入元素可能是 JAX 数组
    return jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *items)


def _worker_init_fn(worker_id: int) -> None:
    r"""告诉工作进程中的 JAX 不要预分配 GPU 内存。
    """
    # NOTE:
    # 注意：这在工作进程中导入 jax 后调用
    # 这意味着这种方法不适用于选择后端
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"


class RLDSDataLoader:
    r"""DROID 数据加载器的浅层包装器，使其与 openpi 兼容。

    所有批处理已经在 DROID 数据集中完成，因此这里不需要做任何事。
    """

    def __init__(
        self,
        dataset: DroidRldsDataset,
        *,
        sharding: jax.sharding.Sharding | None = None,
        num_batches: int | None = None,
    ):
        self._dataset = dataset
        self._num_batches = num_batches

        if jax.process_count() > 1:
            raise NotImplementedError("Data loading with multiple processes is not supported.")

        if sharding is None:
            # 默认使用数据并行分片
            sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )

        self._sharding = sharding
        self._num_batches = num_batches

    def __iter__(self):
        # 迭代生成批次数据。
        num_items = 0
        while True:
            data_iter = iter(self._dataset)
            while True:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                try:
                    batch = next(data_iter)
                except StopIteration:
                    # 数据集已耗尽，创建新迭代器并重新开始
                    break
                num_items += 1
                # 应用分片
                yield jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)


class DataLoaderImpl(DataLoader):
    # 数据加载器实现。
    #
    # 包装具体的数据加载器实现（TorchDataLoader 或 RLDSDataLoader）。
    def __init__(self, data_config: _config.DataConfig, data_loader: TorchDataLoader | RLDSDataLoader):
        # 同时保留数据配置和实际加载器；本层只提供统一接口，不在构造时加载全部样本。
        self._data_config = data_config
        self._data_loader = data_loader

    def data_config(self) -> _config.DataConfig:
        # 获取数据配置。
        return self._data_config

    def __iter__(self):
        # 迭代生成批次数据，将批次转换为 Observation 和 Actions。
        for batch in self._data_loader:
            yield _model.Observation.from_dict(batch), batch["actions"]
