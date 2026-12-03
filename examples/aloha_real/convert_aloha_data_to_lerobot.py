"""
Script to convert Aloha hdf5 data to the LeRobot dataset v2.0 format.

Example usage: uv run examples/aloha_real/convert_aloha_data_to_lerobot.py --raw-dir /path/to/raw/data --repo-id <org>/<dataset-name>
"""

# 中文阅读路线：ALOHA 的 HDF5 回合 -> 读取状态/动作/相机图像 -> 逐帧写入 LeRobot v2.0。
# 这里的 torch.Tensor 用于承载数据，不是模型前向；动作块和模型输入填充在训练数据管线中完成。
# 本脚本会删除同 repo_id 的本地旧数据目录，且 push_to_hub 默认开启；调用前应核对参数。
import dataclasses
from pathlib import Path
import shutil
from typing import Literal

import h5py
from lerobot.common.datasets.lerobot_dataset import LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from lerobot.common.datasets.push_dataset_to_hub._download_raw import download_raw
import numpy as np
import torch
import tqdm
import tyro


@dataclasses.dataclass(frozen=True)
class DatasetConfig:
    # 数据集存储选项：视频编码、时间戳容差、写图进程/线程数和视频后端；配置实例不可变。
    use_videos: bool = True
    tolerance_s: float = 0.0001
    image_writer_processes: int = 10
    image_writer_threads: int = 5
    video_backend: str | None = None


DEFAULT_DATASET_CONFIG = DatasetConfig()


def create_empty_dataset(
    repo_id: str,
    robot_type: str,
    mode: Literal["video", "image"] = "video",
    *,
    has_velocity: bool = False,
    has_effort: bool = False,
    dataset_config: DatasetConfig = DEFAULT_DATASET_CONFIG,
) -> LeRobotDataset:
    # 定义状态/动作各维的名称及顺序：此处列出右臂 7 维，再列出左臂 7 维。
    # 后续直接读取原数组，不按这些名称重排数值；原始 HDF5 的列顺序必须与此定义对应。
    motors = [
        "right_waist",
        "right_shoulder",
        "right_elbow",
        "right_forearm_roll",
        "right_wrist_angle",
        "right_wrist_rotate",
        "right_gripper",
        "left_waist",
        "left_shoulder",
        "left_elbow",
        "left_forearm_roll",
        "left_wrist_angle",
        "left_wrist_rotate",
        "left_gripper",
    ]
    # 这个 ALOHA 数据格式保留高位、低位、左腕、右腕四路相机；不是 π0 固定要求四路输入。
    # 训练时具体选用哪些视角，由任务的数据变换/策略配置决定。
    cameras = [
        "cam_high",
        "cam_low",
        "cam_left_wrist",
        "cam_right_wrist",
    ]

    # 每帧保存 14 维状态和 14 维动作；features 描述数据字段，不代表模型内部补齐后的 action_dim。
    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(motors),),
            "names": [
                motors,
            ],
        },
        "action": {
            "dtype": "float32",
            "shape": (len(motors),),
            "names": [
                motors,
            ],
        },
    }

    # 速度和力矩是可选观测字段，仅在源数据具备相应内容时加入数据集结构。
    if has_velocity:
        features["observation.velocity"] = {
            "dtype": "float32",
            "shape": (len(motors),),
            "names": [
                motors,
            ],
        }

    if has_effort:
        features["observation.effort"] = {
            "dtype": "float32",
            "shape": (len(motors),),
            "names": [
                motors,
            ],
        }

    # 为各相机声明三通道 480×640 图像，mode 决定该字段按视频或图像存储。
    for cam in cameras:
        features[f"observation.images.{cam}"] = {
            "dtype": mode,
            "shape": (3, 480, 640),
            "names": [
                "channels",
                "height",
                "width",
            ],
        }

    # 创建前删除同名本地数据集目录，避免旧文件混入；这一步会覆盖该目录的原内容。
    if Path(LEROBOT_HOME / repo_id).exists():
        shutil.rmtree(LEROBOT_HOME / repo_id)

    # 本转换器将帧率设为 50 Hz；它是数据采样频率，不是模型动作块长度或去噪步数。
    return LeRobotDataset.create(
        repo_id=repo_id,
        fps=50,
        robot_type=robot_type,
        features=features,
        use_videos=dataset_config.use_videos,
        tolerance_s=dataset_config.tolerance_s,
        image_writer_processes=dataset_config.image_writer_processes,
        image_writer_threads=dataset_config.image_writer_threads,
        video_backend=dataset_config.video_backend,
    )


def get_cameras(hdf5_files: list[Path]) -> list[str]:
    # 从第一条回合检查相机键名，过滤 depth 深度通道；主读取函数下方仍使用固定四路名称。
    with h5py.File(hdf5_files[0], "r") as ep:
        # ignore depth channel, not currently handled
        return [key for key in ep["/observations/images"].keys() if "depth" not in key]  # noqa: SIM118


def has_velocity(hdf5_files: list[Path]) -> bool:
    # 只检查第一条回合是否有 qvel，作为整套数据是否含速度字段的依据。
    with h5py.File(hdf5_files[0], "r") as ep:
        return "/observations/qvel" in ep


def has_effort(hdf5_files: list[Path]) -> bool:
    # 同样检查第一条回合是否有 effort；后续回合应保持一致的数据格式。
    with h5py.File(hdf5_files[0], "r") as ep:
        return "/observations/effort" in ep


def load_raw_images_per_camera(ep: h5py.File, cameras: list[str]) -> dict[str, np.ndarray]:
    # 返回相机名到整段图像数组的映射；一次将本回合所有图像载入内存。
    imgs_per_cam = {}
    for camera in cameras:
        # 四维数组视为未压缩的 [帧, 高, 宽, 通道] 图像；否则按逐帧压缩图像字节解码。
        uncompressed = ep[f"/observations/images/{camera}"].ndim == 4

        if uncompressed:
            # load all images in RAM
            imgs_array = ep[f"/observations/images/{camera}"][:]
        else:
            import cv2

            # load one compressed image after the other in RAM and uncompress
            imgs_array = []
            for data in ep[f"/observations/images/{camera}"]:
                # OpenCV 解码得到 BGR，这里立即转换成 RGB，以匹配后续视觉输入的颜色顺序。
                imgs_array.append(cv2.cvtColor(cv2.imdecode(data, 1), cv2.COLOR_BGR2RGB))
            imgs_array = np.array(imgs_array)

        imgs_per_cam[camera] = imgs_array
    return imgs_per_cam


def load_raw_episode_data(
    ep_path: Path,
) -> tuple[dict[str, np.ndarray], torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    # 读取一个回合：state/action 通常是 [帧数, 14]，速度/力矩缺失时返回 None。
    # from_numpy 转为 CPU 张量，保持源数组数值顺序；此处没有归一化或模型维度填充。
    with h5py.File(ep_path, "r") as ep:
        state = torch.from_numpy(ep["/observations/qpos"][:])
        action = torch.from_numpy(ep["/action"][:])

        velocity = None
        if "/observations/qvel" in ep:
            velocity = torch.from_numpy(ep["/observations/qvel"][:])

        effort = None
        if "/observations/effort" in ep:
            effort = torch.from_numpy(ep["/observations/effort"][:])

        # 这版实现固定读取四个相机键；源文件应包含这些键，否则会在读取处报错。
        imgs_per_cam = load_raw_images_per_camera(
            ep,
            [
                "cam_high",
                "cam_low",
                "cam_left_wrist",
                "cam_right_wrist",
            ],
        )

    return imgs_per_cam, state, action, velocity, effort


def populate_dataset(
    dataset: LeRobotDataset,
    hdf5_files: list[Path],
    task: str,
    episodes: list[int] | None = None,
) -> LeRobotDataset:
    # episodes 是排序后文件列表的索引集合；None 表示转换全部回合。
    if episodes is None:
        episodes = range(len(hdf5_files))

    for ep_idx in tqdm.tqdm(episodes):
        ep_path = hdf5_files[ep_idx]

        imgs_per_cam, state, action, velocity, effort = load_raw_episode_data(ep_path)
        num_frames = state.shape[0]

        # 同一个帧号 i 对齐状态、动作和各相机画面，因此源数组需要有一致的时间顺序和长度。
        for i in range(num_frames):
            frame = {
                "observation.state": state[i],
                "action": action[i],
            }

            for camera, img_array in imgs_per_cam.items():
                frame[f"observation.images.{camera}"] = img_array[i]

            if velocity is not None:
                frame["observation.velocity"] = velocity[i]
            if effort is not None:
                frame["observation.effort"] = effort[i]

            dataset.add_frame(frame)

        # 一条回合的所有帧写完后再保存，task 用作这条回合的任务描述。
        dataset.save_episode(task=task)

    return dataset


def port_aloha(
    raw_dir: Path,
    repo_id: str,
    raw_repo_id: str | None = None,
    task: str = "DEBUG",
    *,
    episodes: list[int] | None = None,
    push_to_hub: bool = True,
    is_mobile: bool = False,
    mode: Literal["video", "image"] = "image",
    dataset_config: DatasetConfig = DEFAULT_DATASET_CONFIG,
):
    # 转换总入口：先清理同名本地输出，必要时下载原始数据，然后创建、填充并整理数据集。
    if (LEROBOT_HOME / repo_id).exists():
        shutil.rmtree(LEROBOT_HOME / repo_id)

    # 只有本地原始目录不存在时才用 raw_repo_id 下载；已有目录就直接读取。
    if not raw_dir.exists():
        if raw_repo_id is None:
            raise ValueError("raw_repo_id must be provided if raw_dir does not exist")
        download_raw(raw_dir, repo_id=raw_repo_id)

    # 按路径名称排序 episode_*.hdf5；传入的 episodes 索引对应这一排序结果。
    hdf5_files = sorted(raw_dir.glob("episode_*.hdf5"))

    # is_mobile 在此只选择数据集的 robot_type 标签；不自动增加底盘动作维度。
    dataset = create_empty_dataset(
        repo_id,
        robot_type="mobile_aloha" if is_mobile else "aloha",
        mode=mode,
        has_effort=has_effort(hdf5_files),
        has_velocity=has_velocity(hdf5_files),
        dataset_config=dataset_config,
    )
    dataset = populate_dataset(
        dataset,
        hdf5_files,
        task=task,
        episodes=episodes,
    )
    # 完成逐回合写入后由 LeRobot 整理数据集，随后按 push_to_hub 开关决定是否上传。
    dataset.consolidate()

    if push_to_hub:
        # 这里会上传到 Hugging Face；只需要本地转换时，应通过 CLI 关闭 push_to_hub。
        dataset.push_to_hub()


if __name__ == "__main__":
    # Tyro 从 port_aloha 的签名生成命令行参数；--help 可以查看布尔开关的实际写法。
    tyro.cli(port_aloha)
