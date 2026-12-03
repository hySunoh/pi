# 检查点管理模块。
#
# 本模块提供了模型训练过程中的检查点保存和恢复功能，包括:
# - 检查点目录的初始化
# - 训练状态（包括模型参数、优化器状态等）的保存和恢复
# - 归一化统计数据的加载
# - 支持 EMA（指数移动平均）参数的保存和恢复
#
# This module provides checkpoint saving and restoring functionality during model training, including:
from __future__ import annotations

import asyncio
import concurrent.futures as futures
import dataclasses
import logging
from typing import Protocol

from etils import epath
import jax
import orbax.checkpoint as ocp
import orbax.checkpoint.future as future

from openpi.shared import array_typing as at
import openpi.shared.normalize as _normalize
import openpi.training.data_loader as _data_loader
import openpi.training.utils as training_utils


def initialize_checkpoint_dir(
    checkpoint_dir: epath.Path | str, *, keep_period: int | None, overwrite: bool, resume: bool
) -> tuple[ocp.CheckpointManager, bool]:
    # 初始化检查点目录。
    #
    # 根据参数决定是创建新目录、覆盖现有目录还是恢复训练。
    #
    # Args:
    #     checkpoint_dir: 检查点目录路径
    #     keep_period: 保留检查点的步数间隔，None 表示不额外保留
    #     overwrite: 是否覆盖现有目录
    #     resume: 是否恢复训练
    #
    # Returns:
    #     tuple: (CheckpointManager 实例, 是否正在恢复训练)
    #
    # Args:
    #
    # Returns:
    checkpoint_dir = epath.Path(checkpoint_dir).resolve()
    resuming = False
    if checkpoint_dir.exists():
        if overwrite:
            # 覆盖模式：删除现有目录并创建新的
            checkpoint_dir.rmtree()
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            logging.info(f"Wiped checkpoint directory {checkpoint_dir}")
        elif resume:
            # 恢复模式：标记为恢复状态
            resuming = True
        else:
            raise FileExistsError(
                f"Checkpoint directory {checkpoint_dir} already exists. Use --overwrite or --resume "
                "to indicate how to handle it."
            )

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # 创建 CheckpointManager，配置保存选项
    mngr = ocp.CheckpointManager(
        checkpoint_dir,
        item_handlers={
            # 保存资源（如归一化统计数据）
            "assets": CallbackHandler(),
            # 保存训练状态
            "train_state": ocp.PyTreeCheckpointHandler(),
            # 保存模型参数
            "params": ocp.PyTreeCheckpointHandler(),
        },
        options=ocp.CheckpointManagerOptions(
            # 只保留最新的1个检查点
            max_to_keep=1,
            # 定期保留检查点
            keep_period=keep_period,
            create=False,
            # 异步保存超时时间2小时
            async_options=ocp.AsyncOptions(timeout_secs=7200),
        ),
    )

    # 特殊情况处理：目录存在且请求恢复训练，但训练未保存第一个检查点
    # 在这种情况下，不应该尝试恢复检查点，否则会失败
    if resuming and tuple(mngr.all_steps()) in [(), (0,)]:
        logging.info("Checkpoint directory exists, but does not contain any checkpoints. Aborting resume.")
        resuming = False

    return mngr, resuming


def save_state(
    checkpoint_manager: ocp.CheckpointManager,
    state: training_utils.TrainState,
    data_loader: _data_loader.DataLoader,
    step: int,
):
    # 保存训练状态到检查点。
    #
    # 将训练状态（包括模型参数、优化器状态等）保存到检查点目录。
    # 同时保存数据相关的资源，如归一化统计数据。
    #
    # Args:
    #     checkpoint_manager: CheckpointManager 实例
    #     state: 当前训练状态
    #     data_loader: 数据加载器，用于获取数据配置
    #     step: 当前训练步数
    #
    # Args:
    def save_assets(directory: epath.Path):
        # 保存归一化统计数据到资源目录
        data_config = data_loader.data_config()
        norm_stats = data_config.norm_stats
        if norm_stats is not None and data_config.asset_id is not None:
            _normalize.save(directory / data_config.asset_id, norm_stats)

    # 将参数拆分为可推理参数和训练状态
    with at.disable_typechecking():
        train_state, params = _split_params(state)
    items = {
        # 资源保存回调
        "assets": save_assets,
        # 训练状态（不含ema_params或params）
        "train_state": train_state,
        # 模型参数（或EMA参数）
        "params": {"params": params},
    }
    checkpoint_manager.save(step, items)


def restore_state(
    checkpoint_manager: ocp.CheckpointManager,
    state: training_utils.TrainState,
    data_loader: _data_loader.DataLoader,
    step: int | None = None,
) -> training_utils.TrainState:
    # 从检查点恢复训练状态。
    #
    # Args:
    #     checkpoint_manager: CheckpointManager 实例
    #     state: 当前训练状态（用于结构参考）
    #     data_loader: 数据加载器（当前未使用）
    #     step: 要恢复的步数，None 表示最新检查点
    #
    # Returns:
    #     恢复后的训练状态
    #
    # Args:
    #
    # Returns:
    # 当前未使用数据加载器
    del data_loader

    with at.disable_typechecking():
        # 拆分参数以便恢复
        train_state, params = _split_params(state)
        restored = checkpoint_manager.restore(
            step,
            items={
                "train_state": train_state,
                "params": {"params": params},
            },
        )
    return _merge_params(restored["train_state"], restored["params"])


def load_norm_stats(assets_dir: epath.Path | str, asset_id: str) -> dict[str, _normalize.NormStats] | None:
    # 从资源目录加载归一化统计数据。
    #
    # Args:
    #     assets_dir: 资源目录路径
    #     asset_id: 资源标识符
    #
    # Returns:
    #     归一化统计数据字典，如果未找到则返回 None
    #
    # Args:
    #
    # Returns:
    norm_stats_dir = epath.Path(assets_dir) / asset_id
    norm_stats = _normalize.load(norm_stats_dir)
    logging.info(f"Loaded norm stats from {norm_stats_dir}")
    return norm_stats


class Callback(Protocol):
    # 回调函数协议。
    #
    # 用于自定义检查点保存时的额外操作。
    def __call__(self, directory: epath.Path) -> None: ...


class CallbackHandler(ocp.AsyncCheckpointHandler):
    r"""异步回调检查点处理器。

    用于异步执行自定义回调函数的检查点处理器。仅支持保存，不支持恢复。
    """

    def save(self, directory: epath.Path, args: CallbackSave):
        # 只在主进程（索引为0）执行回调
        if jax.process_index() == 0:
            args.callback(directory)

    async def async_save(self, directory: epath.Path, args: CallbackSave) -> list[futures.Future]:
        # 异步保存：在新线程中执行保存操作
        return [future.CommitFutureAwaitingContractedSignals(asyncio.to_thread(self.save, directory, args))]

    def restore(self, *args, **kwargs):
        raise NotImplementedError("CallbackHandler does not support restore")


@ocp.args.register_with_handler(CallbackHandler, for_save=True)
@dataclasses.dataclass
class CallbackSave(ocp.args.CheckpointArgs):
    # 回调保存参数。
    #
    # 包含要执行的回调函数。
    callback: Callback


@ocp.args.register_with_handler(CallbackHandler, for_restore=True)
class CallbackRestore(ocp.args.CheckpointArgs): ...


def _split_params(state: training_utils.TrainState) -> tuple[training_utils.TrainState, at.Params]:
    # 拆分训练状态中的参数。
    #
    # 如果存在 EMA 参数，则分离 EMA 参数；否则分离普通参数。
    # 这是为了在保存时分别存储参数和训练状态。
    #
    # Args:
    #     state: 训练状态
    #
    # Returns:
    #     tuple: (不含参数的训练状态, 分离出的参数)
    #
    # Args:
    #
    # Returns:
    if state.ema_params is not None:
        # 如果有 EMA 参数，分离 EMA 参数
        params = state.ema_params
        train_state = dataclasses.replace(state, ema_params=None)
    else:
        # 否则分离普通参数
        params = state.params
        train_state = dataclasses.replace(state, params={})
    return train_state, params


def _merge_params(train_state: training_utils.TrainState, params: dict[str, at.Params]) -> training_utils.TrainState:
    # 合并参数到训练状态。
    #
    # 恢复 _split_params 的操作。如果 train_state.params 非空，说明之前分离的是普通参数，
    # 需要恢复；否则说明分离的是 EMA 参数。
    #
    # Args:
    #     train_state: 不含参数的训练状态
    #     params: 参数字典
    #
    # Returns:
    #     完整的训练状态
    #
    # Args:
    #
    # Returns:
    if train_state.params:
        return dataclasses.replace(train_state, ema_params=params["params"])
    return dataclasses.replace(train_state, params=params["params"])
