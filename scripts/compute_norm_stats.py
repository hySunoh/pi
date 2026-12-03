"""Compute normalization statistics for a config.

This script is used to compute the normalization statistics for a given config. It
will compute the mean and standard deviation of the data in the dataset and save it
to the config assets directory.
"""

# 中文阅读路线：读取数据配置 -> 原始数据字段变换 -> 累计状态/动作统计量 -> 写入 assets。
# 此工具由 JAX/PyTorch 训练共用，只统计数据，不训练模型；其中 TorchDataLoader 是数据加载器名称。
# 这里尚未应用 Normalize，统计的是与训练数据变换一致、但未经标准化的状态和动作。
import numpy as np
import tqdm
import tyro

import openpi.models.model as _model
import openpi.shared.normalize as normalize
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.transforms as transforms


# 过滤不参与数值统计的字符串字段，避免字符串被后续数值数组处理接收。
class RemoveStrings(transforms.DataTransformFn):
    def __call__(self, x: dict) -> dict:
        # 只检查顶层字段值的 dtype；这不是对任意嵌套字典的递归过滤。
        return {k: v for k, v in x.items() if not np.issubdtype(np.asarray(v).dtype, np.str_)}


def create_torch_dataloader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    model_config: _model.BaseModelConfig,
    num_workers: int,
    max_frames: int | None = None,
) -> tuple[_data_loader.Dataset, int]:
    # 创建按索引读取的 LeRobot/Torch 数据源；action_horizon 决定每条样本取多长的未来动作块。
    if data_config.repo_id is None:
        raise ValueError("Data config must have a repo_id")
    dataset = _data_loader.create_torch_dataset(data_config, action_horizon, model_config)
    # 先统一字段名，再进行机器人相关数据变换；此处不加入模型 token 化和 Normalize 步骤。
    dataset = _data_loader.TransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            # Remove strings since they are not supported by JAX and are not needed to compute norm stats.
            RemoveStrings(),
        ],
    )
    # 设置 max_frames 时随机抽取有限批次；整除会舍去不足一个 batch 的尾部。
    # max_frames 控制抽取的样本数量，每个样本本身仍可包含多步动作。
    if max_frames is not None and max_frames < len(dataset):
        num_batches = max_frames // batch_size
        shuffle = True
    else:
        num_batches = len(dataset) // batch_size
        shuffle = False
    # 构造批量迭代器；num_workers 控制读取进程数，num_batches 限定本次统计遍历多少批。
    data_loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        num_batches=num_batches,
    )
    return data_loader, num_batches


def create_rlds_dataloader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    max_frames: int | None = None,
) -> tuple[_data_loader.Dataset, int]:
    # RLDS 数据源走流式路径；其输出已经带批次维，所以后面的变换设置 is_batched=True。
    dataset = _data_loader.create_rlds_dataset(data_config, action_horizon, batch_size, shuffle=False)
    dataset = _data_loader.IterableTransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            # Remove strings since they are not supported by JAX and are not needed to compute norm stats.
            RemoveStrings(),
        ],
        is_batched=True,
    )
    # 仍按批量大小换算批次数；下方全量长度来自数据集实现，原注释说明其目前针对 DROID。
    if max_frames is not None and max_frames < len(dataset):
        num_batches = max_frames // batch_size
    else:
        # NOTE: this length is currently hard-coded for DROID.
        num_batches = len(dataset) // batch_size
    data_loader = _data_loader.RLDSDataLoader(
        dataset,
        num_batches=num_batches,
    )
    return data_loader, num_batches


def main(config_name: str, max_frames: int | None = None):
    # 用训练配置创建同一套数据变换，再按是否提供 rlds_data_dir 选择数据读取分支。
    config = _config.get_config(config_name)
    data_config = config.data.create(config.assets_dirs, config.model)

    if data_config.rlds_data_dir is not None:
        data_loader, num_batches = create_rlds_dataloader(
            data_config, config.model.action_horizon, config.batch_size, max_frames
        )
    else:
        data_loader, num_batches = create_torch_dataloader(
            data_config, config.model.action_horizon, config.batch_size, config.model, config.num_workers, max_frames
        )

    # 只统计 state 和 actions；图像和语言不使用这里的关节/动作归一化统计量。
    keys = ["state", "actions"]
    stats = {key: normalize.RunningStats() for key in keys}

    # 逐批更新 RunningStats，避免把整个数据集一次性装入内存。
    # 状态通常是 [B, D]，动作通常是 [B, T, D]，统计器按最后一维累计各分量的分布。
    for batch in tqdm.tqdm(data_loader, total=num_batches, desc="Computing stats"):
        for key in keys:
            stats[key].update(np.asarray(batch[key]))

    # 取出累计统计结果，再保存到 assets_dirs/repo_id，供后续训练/推理配置加载。
    norm_stats = {key: stats.get_statistics() for key, stats in stats.items()}

    output_path = config.assets_dirs / data_config.repo_id
    print(f"Writing stats to: {output_path}")
    normalize.save(output_path, norm_stats)


if __name__ == "__main__":
    # 命令行传 config_name，可选 max_frames；运行本脚本会写统计文件。
    tyro.cli(main)
