r"""
DROID 的 RLDS 数据加载器。

虽然 openpi 通常使用 LeRobot 的数据加载器，但它目前对 DROID 等大型数据集的可扩展性不够。
因此，我们在这里提供了一个使用 RLDS 数据格式的数据加载器示例。
该数据加载器还应用了一些特定于 DROID 的数据过滤器/转换。
"""

from collections.abc import Sequence
import dataclasses
from enum import Enum
from enum import auto
import json
import logging
from pathlib import Path

import tqdm

import openpi.shared.download as download


class DroidActionSpace(Enum):
    r"""DROID 数据集的动作空间。
    """

    # 关节位置
    JOINT_POSITION = auto()
    # 关节速度
    JOINT_VELOCITY = auto()


@dataclasses.dataclass
class RLDSDataset:
    # RLDS 数据集配置。
    #
    # Args:
    #     name: 数据集名称
    #     version: 数据集版本
    #     weight: 采样权重（多个数据集时用于加权采样）
    #     filter_dict_path: 可选的过滤器字典路径
    name: str
    version: str
    weight: float
    filter_dict_path: str | None = None


class DroidRldsDataset:
    # DROID RLDS 数据集类。
    #
    # 用于加载和处理 DROID 数据集的 RLDS 格式数据。
    #
    # Args:
    #     data_dir: 数据目录
    #     batch_size: 批次大小
    #     datasets: 数据集配置列表
    #     shuffle: 是否打乱数据
    #     action_chunk_size: 动作块大小（动作预测范围）
    #     action_space: 动作空间类型
    #     max_loaded_steps_per_episode: 每个 episode 最大加载步数
    #     shuffle_buffer_size: 打乱缓冲区大小
    #     num_parallel_reads: 并行读取数，-1 表示自动
    #     num_parallel_calls: 并行调用数，-1 表示自动
    def __init__(
        self,
        data_dir: str,
        batch_size: int,
        datasets: Sequence[RLDSDataset],
        # 强制关键字参数
        *,
        shuffle: bool = True,
        action_chunk_size: int = 16,
        # 默认为关节位置动作，因为它们允许在模拟中评估策略
        action_space: DroidActionSpace = DroidActionSpace.JOINT_POSITION,
        max_loaded_steps_per_episode: int = 100,
        # 如果内存不足，减少此值，但注意低于 ~100k 打乱不够随机
        shuffle_buffer_size: int = 250_000,
        # -1 == tf.data.AUTOTUNE -- 技巧：避免在顶层导入 tf
        num_parallel_reads: int = -1,
        # -1 == tf.data.AUTOTUNE -- 技巧：避免在顶层导入 tf
        num_parallel_calls: int = -1,
    ):
        # 在这里导入 tensorflow，以便在不使用 RLDS 数据加载器时不强制要求
        import dlimp as dl
        import tensorflow as tf
        import tensorflow_datasets as tfds

        # 配置 Tensorflow 不使用 GPU 设备（防止与 PyTorch / JAX 冲突）
        tf.config.set_visible_devices([], "GPU")

        # 确保数据集权重总和为 1.0
        assert sum(dataset.weight for dataset in datasets) == 1.0, "Dataset weights must sum to 1.0"

        def prepare_single_dataset(dataset_cfg: RLDSDataset):
            # 准备单个数据集。
            #
            # 包括加载、过滤、重组、分块等处理。
            ds_name, version = dataset_cfg.name, dataset_cfg.version
            builder = tfds.builder(ds_name, data_dir=data_dir, version=version)
            dataset = dl.DLataset.from_rlds(
                builder, split="train", shuffle=shuffle, num_parallel_reads=num_parallel_reads
            )

            # 过滤掉任何不成功的轨迹 -- 我们使用文件名来检查这一点
            dataset = dataset.filter(
                lambda traj: tf.strings.regex_full_match(
                    traj["traj_metadata"]["episode_metadata"]["file_path"][0], ".*success.*"
                )
            )

            # 重复数据集以便我们永远不会用完数据
            dataset = dataset.repeat()

            # Load the filter dictionary if provided.
            # The filter dictionary is a JSON file that maps episode keys to ranges of frames to sample
            # (e.g.,
            # {
            #     "<episode key>": [[0, 100], [200, 300]]
            # }
            # means keep frames 0-99 and 200-299).

            # 如果提供了过滤器字典，加载它
            # 过滤器字典是一个 JSON 文件，将 episode 键映射到要采样的帧范围
            # 例如，{"<episode key>": [[0, 100], [200, 300]]} 表示保留帧 0-99 和 200-299
            filter_dict_path = dataset_cfg.filter_dict_path
            if filter_dict_path is not None:
                cached_filter_dict_path = download.maybe_download(filter_dict_path)
                with Path(cached_filter_dict_path).open("r") as f:
                    filter_dict = json.load(f)
                logging.info(f"Using filter dictionary with {len(filter_dict)} episodes")

                keys_tensor = []
                values_tensor = []

                # 为每个 episode 的每个时间步创建过滤器键值对
                for episode_key, ranges in tqdm.tqdm(filter_dict.items(), desc="Creating idle filter hash table..."):
                    for start, end in ranges:
                        for t in range(start, end):
                            frame_key = f"{episode_key}--{t}"
                            keys_tensor.append(frame_key)
                            values_tensor.append(True)
                self.filter_table = tf.lookup.StaticHashTable(
                    tf.lookup.KeyValueTensorInitializer(keys_tensor, values_tensor), default_value=False
                )
                logging.info("Filter hash table initialized")
            else:
                # 如果没有过滤器字典，创建一个始终返回 True 的表
                self.filter_table = tf.lookup.StaticHashTable(
                    tf.lookup.KeyValueTensorInitializer([""], [True]), default_value=True
                )

            def restructure(traj):
                r"""重组观察和动作键，采样语言指令。
                """
                # Important:
                # 重要：我们使用关节位置动作空间 -- 更容易模拟！
                actions = tf.concat(
                    (
                        (
                            traj["action_dict"]["joint_position"]
                            if action_space == DroidActionSpace.JOINT_POSITION
                            else traj["action_dict"]["joint_velocity"]
                        ),
                        traj["action_dict"]["gripper_position"],
                    ),
                    axis=-1,
                )
                # Note:
                # 训练时随机采样 DROID 两个外部图像中的一个（我们一次只用一个）
                # 注意："left" 指的是立体对中的左摄像头，我们只训练在左摄像头
                exterior_img = tf.cond(
                    tf.random.uniform(shape=[]) > 0.5,
                    lambda: traj["observation"]["exterior_image_1_left"],
                    lambda: traj["observation"]["exterior_image_2_left"],
                )
                wrist_img = traj["observation"]["wrist_image_left"]
                # 随机采样三个语言指令中的一个
                instruction = tf.random.shuffle(
                    [traj["language_instruction"], traj["language_instruction_2"], traj["language_instruction_3"]]
                )[0]

                traj_len = tf.shape(traj["action"])[0]
                indices = tf.as_string(tf.range(traj_len))

                # Data filtering:
                # 数据过滤：
                # 通过连接录制文件夹路径、文件路径和每个步骤的时间步索引来计算唯一标识步骤 ID
                # 这将索引到过滤器哈希表中，如果返回 true，则帧通过过滤器
                step_id = (
                    traj["traj_metadata"]["episode_metadata"]["recording_folderpath"]
                    + "--"
                    + traj["traj_metadata"]["episode_metadata"]["file_path"]
                    + "--"
                    + indices
                )
                passes_filter = self.filter_table.lookup(step_id)

                return {
                    "actions": actions,
                    "observation": {
                        "image": exterior_img,
                        "wrist_image": wrist_img,
                        "joint_position": traj["observation"]["joint_position"],
                        "gripper_position": traj["observation"]["gripper_position"],
                    },
                    "prompt": instruction,
                    "step_id": step_id,
                    "passes_filter": passes_filter,
                }

            dataset = dataset.traj_map(restructure, num_parallel_calls)

            def chunk_actions(traj):
                r"""将 episode 分割为动作块。
                """
                traj_len = tf.shape(traj["actions"])[0]

                # 对于轨迹中的每个步骤，构造接下来 n 个动作的索引
                action_chunk_indices = tf.broadcast_to(
                    tf.range(action_chunk_size)[None],
                    [traj_len, action_chunk_size],
                ) + tf.broadcast_to(
                    tf.range(traj_len)[:, None],
                    [traj_len, action_chunk_size],
                )

                # 限制到序列长度 --> 最终块将重复最后一个动作
                # 这有道理，因为我们使用绝对关节 + 夹爪位置动作
                action_chunk_indices = tf.minimum(action_chunk_indices, traj_len - 1)

                # 收集每个块的动作
                traj["actions"] = tf.gather(traj["actions"], action_chunk_indices)
                return traj

            dataset = dataset.traj_map(chunk_actions, num_parallel_calls)

            # Flatten:
            # 展平：从轨迹数据集映射到单个动作块的数据集
            dataset = dataset.flatten(num_parallel_calls=num_parallel_calls)

            # 过滤不通过过滤器的数据
            def filter_from_dict(frame):
                return frame["passes_filter"]

            dataset = dataset.filter(filter_from_dict)

            # 从输出中移除 "passes_filter" 键
            def remove_passes_filter(frame):
                frame.pop("passes_filter")
                return frame

            dataset = dataset.map(remove_passes_filter)

            # 解码图像：RLDS 保存编码图像，现在只解码以提高效率
            def decode_images(traj):
                traj["observation"]["image"] = tf.io.decode_image(
                    traj["observation"]["image"], expand_animations=False, dtype=tf.uint8
                )
                traj["observation"]["wrist_image"] = tf.io.decode_image(
                    traj["observation"]["wrist_image"], expand_animations=False, dtype=tf.uint8
                )
                return traj

            return dataset.frame_map(decode_images, num_parallel_calls)

        # 记录数据集信息
        logging.info(f"Preparing {len(datasets)} datasets...")
        logging.info("-" * 50)
        for dataset in datasets:
            logging.info(f"    {dataset.name}:{dataset.version} with weight {dataset.weight:.2f}")
        logging.info("-" * 50)
        # 准备所有数据集
        all_datasets = [prepare_single_dataset(dataset) for dataset in datasets]
        weights = [dataset.weight for dataset in datasets]

        # 根据权重从多个数据集中采样
        final_dataset = dl.DLataset.sample_from_datasets(all_datasets, weights=weights)
        final_dataset = final_dataset.shuffle(shuffle_buffer_size)
        final_dataset = final_dataset.batch(batch_size)
        # Note =>> Seems to reduce memory usage without affecting speed?
        # 注意 => 似乎可以减少内存使用而不影响速度？
        final_dataset = final_dataset.with_ram_budget(1)

        self.dataset = final_dataset
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __iter__(self):
        # 返回数据迭代器。
        yield from self.dataset.as_numpy_iterator()

    def __len__(self):
        # 返回数据集大小。
        #
        # 这是 DROID 过滤后的近似样本数。硬编码比遍历数据集计算更容易。
        return 20_000_000
