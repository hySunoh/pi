# Aloha 策略模块 (Aloha Policy Module)
#
# 本模块实现了 Aloha 双臂机器人策略的数据转换功能。
# Aloha 是一个低成本的开源双臂机器人平台，广泛应用于机器人学习研究。
#
# 主要功能:
#     - make_aloha_example: 生成随机的 Aloha 策略输入示例
#     - AlohaInputs: 将 Aloha 格式输入转换为模型期望格式
#     - AlohaOutputs: 将模型输出转换为 Aloha 格式
#     - 夹爪位置转换函数: 在 Aloha 线性空间和角度空间之间转换
#
# 坐标系说明:
#     - 状态向量: [左臂关节角度(6), 左夹爪(1), 右臂关节角度(6), 右夹爪(1)]
#     - 期望相机: cam_high, cam_low, cam_left_wrist, cam_right_wrist
import dataclasses
from typing import ClassVar

import einops
import numpy as np

from openpi import transforms


def make_aloha_example() -> dict:
    r"""创建一个随机的 Aloha 策略输入示例，用于测试和演示。

    返回字典包含:
        - state: 机器人状态向量，形状为 (14,)
        - images: 图像字典，包含4个相机的 RGB 图像
        - prompt: 语言指令

    Returns:
        Aloha 策略的示例输入字典
    """
    return {
        # 14维状态: 左臂6关节+左夹爪+右臂6关节+右夹爪
        "state": np.ones((14,)),
        "images": {
            # 高位相机
            "cam_high": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
            # 低位相机
            "cam_low": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
            # 左腕相机
            "cam_left_wrist": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
            # 右腕相机
            "cam_right_wrist": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
        },
        # 语言指令
        "prompt": "do something",
    }


@dataclasses.dataclass(frozen=True)
class AlohaInputs(transforms.DataTransformFn):
    r"""Aloha 策略的输入转换类，将原始 Aloha 格式数据转换为模型期望的格式。

    Expected inputs (期望输入格式):
        图像字典，键为相机名称，值为形状 [C, H, W] 的图像数组。
    - state: [14]
        状态向量，14维。
    - actions: [action_horizon, 14] (仅在训练时存在)
        动作序列，形状为 [动作步长, 14]。

    属性:
        adapt_to_pi: 是否将 Aloha 标准空间转换为 pi 内部运行时使用的空间
        EXPECTED_CAMERAS: 期望的相机名称元组
    """

    # 如果为 True，将关节和夹爪值从标准 Aloha 空间转换为
    # 用于训练基础模型的 pi 内部运行时空间
    adapt_to_pi: bool = True

    # 期望的相机名称。所有输入相机必须在此集合中。
    # 缺失的相机将被替换为黑色图像，对应的 `image_mask` 设为 False。
    EXPECTED_CAMERAS: ClassVar[tuple[str, ...]] = ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist")

    def __call__(self, data: dict) -> dict:
        # 执行输入数据转换
        #
        # 转换步骤:
        # 1. 解码 Aloha 数据，可选地进行空间转换
        # 2. 验证相机名称
        # 3. 构建图像字典和掩码
        # 4. 处理动作数据(训练时)
        # 5. 处理语言指令
        #
        # Args:
        #     data: 原始输入数据字典
        #
        # Returns:
        #     转换后的输入字典，符合模型期望格式
        # 解码 Aloha 数据，包括图像格式转换和状态处理
        data = _decode_aloha(data, adapt_to_pi=self.adapt_to_pi)

        # 获取输入图像
        in_images = data["images"]
        # 验证相机名称是否都在期望集合中
        if set(in_images) - set(self.EXPECTED_CAMERAS):
            raise ValueError(f"Expected images to contain {self.EXPECTED_CAMERAS}, got {tuple(in_images)}")

        # 基础图像(camp_high)总是存在
        base_image = in_images["cam_high"]

        # 构建模型期望的图像字典
        images = {
            # 基础视角图像
            "base_0_rgb": base_image,
        }
        image_masks = {
            # 基础图像始终有效
            "base_0_rgb": np.True_,
        }

        # 添加额外图像
        extra_image_names = {
            # 左腕相机映射
            "left_wrist_0_rgb": "cam_left_wrist",
            # 右腕相机映射
            "right_wrist_0_rgb": "cam_right_wrist",
        }
        for dest, source in extra_image_names.items():
            if source in in_images:
                # 相机存在，使用实际图像
                images[dest] = in_images[source]
                image_masks[dest] = np.True_
            else:
                # 相机缺失，用黑色图像填充
                images[dest] = np.zeros_like(base_image)
                image_masks[dest] = np.False_

        # 构建输入字典
        inputs = {
            "image": images,
            "image_mask": image_masks,
            "state": data["state"],
        }

        # 仅在训练时处理动作数据
        if "actions" in data:
            actions = np.asarray(data["actions"])
            # 反向编码动作(从 Aloha 空间到 pi 空间)
            actions = _encode_actions_inv(actions, adapt_to_pi=self.adapt_to_pi)
            inputs["actions"] = actions

        # 处理语言指令
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class AlohaOutputs(transforms.DataTransformFn):
    r"""Aloha 策略的输出转换类，将模型输出转换为 Aloha 格式。

    属性:
        adapt_to_pi: 是否从 pi 空间转换回 Aloha 标准空间
    """

    # 如果为 True，将关节和夹爪值从 pi 内部运行时空间
    # 转换回标准 Aloha 空间
    adapt_to_pi: bool = True

    def __call__(self, data: dict) -> dict:
        # 执行输出数据转换
        #
        # 转换步骤:
        # 1. 只保留前14维(双臂各7维)
        # 2. 编码动作(从 pi 空间到 Aloha 空间)
        #
        # Args:
        #     data: 模型输出数据字典，包含动作序列
        #
        # Returns:
        #     转换后的输出字典，动作形状为 [action_horizon, 14]
        # 只返回前14维动作
        actions = np.asarray(data["actions"][:, :14])
        return {"actions": _encode_actions(actions, adapt_to_pi=self.adapt_to_pi)}


def _joint_flip_mask() -> np.ndarray:
    r"""用于在 Aloha 和 pi 关节角度之间转换的翻转掩码。
    某些关节需要取反以适应不同的坐标系定义。

    Returns:
        关节翻转掩码数组，1 表示保持不变，-1 表示取反
    """
    return np.array([1, -1, -1, 1, 1, 1, 1, 1, -1, -1, 1, 1, 1, 1])


def _normalize(x, min_val, max_val):
    # 将值归一化到 [0, 1] 范围
    #
    # Args:
    #     x: 输入值
    #     min_val: 最小值
    #     max_val: 最大值
    #
    # Returns:
    #     归一化后的值
    return (x - min_val) / (max_val - min_val)


def _unnormalize(x, min_val, max_val):
    # 从 [0, 1] 范围反归一化到原始范围
    #
    # Args:
    #     x: 归一化后的值
    #     min_val: 原始最小值
    #     max_val: 原始最大值
    #
    # Returns:
    #     反归一化后的值
    return x * (max_val - min_val) + min_val


def _gripper_to_angular(value):
    # These values are coming from the Aloha code:
    # 将夹爪位置从线性空间转换为角度空间
    #
    # Aloha 将夹爪位置转换为线性空间。以下代码反转此转换，
    # 以与在角度空间中预训练的 pi0 保持一致。
    #
    # 转换流程:
    # 1. 反归一化到原始线性位置范围
    # 2. 使用 Interbotix 的几何公式将线性位置转换为弧度
    # 3. 归一化到 pi0 使用的编码器计数范围
    #
    # Args:
    #     value: 线性空间的夹爪位置值
    #
    # Returns:
    #     角度空间的夹爪位置值
    # 这些值来自 Aloha 代码:
    value = _unnormalize(value, min_val=0.01844, max_val=0.05800)

    # 这是 Interbotix 代码中角度到线性转换的逆运算
    def linear_to_radian(linear_position, arm_length, horn_radius):
        value = (horn_radius**2 + linear_position**2 - arm_length**2) / (2 * horn_radius * linear_position)
        return np.arcsin(np.clip(value, -1.0, 1.0))

    # 常数取自 Interbotix 代码
    value = linear_to_radian(value, arm_length=0.036, horn_radius=0.022)

    # pi0 夹爪数据在编码器计数 (2405, 3110) 之间归一化为 (0, 1)
    # 总共有 4096 个编码器计数，Aloha 使用零点 2048
    # 转换为弧度意味着归一化输入在 (0.5476, 1.6296) 之间
    return _normalize(value, min_val=0.5476, max_val=1.6296)


def _gripper_from_angular(value):
    # Convert from the gripper position used by pi0 to the gripper position that is used by Aloha.
    # Note that the units are still angular but the range is different.

    # 将夹爪位置从角度空间转换为线性空间
    #
    # 将 pi0 使用的夹爪位置转换为 Aloha 使用的夹爪位置。
    # 注意单位仍然是弧度，但范围不同。
    #
    # 转换流程:
    # 1. 加上偏移量调整范围
    # 2. 归一化到 Aloha 的关节角度范围
    #
    # Args:
    #     value: 角度空间的夹爪位置值
    #
    # Returns:
    #     线性空间的夹爪位置值
    # 我们不缩放输出，因为 trossen 模型预测已经是弧度
    # 参见 _gripper_to_angular 中的注释了解常数推导
    value = value + 0.5476

    # These values are coming from the Aloha code:
    # 这些值来自 Aloha 代码:
    return _normalize(value, min_val=-0.6213, max_val=1.4910)


def _gripper_from_angular_inv(value):
    # _gripper_from_angular 的逆函数
    #
    # 用于训练时将 Aloha 格式动作转换回 pi 空间
    #
    # Args:
    #     value: Aloha 空间的夹爪位置值
    #
    # Returns:
    #     pi 空间的夹爪位置值
    value = _unnormalize(value, min_val=-0.6213, max_val=1.4910)
    return value - 0.5476


def _decode_aloha(data: dict, *, adapt_to_pi: bool = False) -> dict:
    # 解码 Aloha 数据
    #
    # 将原始 Aloha 数据转换为标准格式，包括:
    # - 解码状态向量(可选地进行空间转换)
    # - 转换图像格式从 [C, H, W] 到 [H, W, C]
    #
    # 状态向量结构: [左臂关节角度(6), 左夹爪(1), 右臂关节角度(6), 右夹爪(1)]
    #
    # Args:
    #     data: 原始 Aloha 数据字典
    #     adapt_to_pi: 是否从 Aloha 空间转换到 pi 空间
    #
    # Returns:
    #     解码后的数据字典
    # 解码状态
    state = np.asarray(data["state"])
    state = _decode_state(state, adapt_to_pi=adapt_to_pi)

    # 定义图像转换函数
    def convert_image(img):
        img = np.asarray(img)
        # 如果是浮点图像，转换为 uint8
        if np.issubdtype(img.dtype, np.floating):
            img = (255 * img).astype(np.uint8)
        # 从 [channel, height, width] 转换为 [height, width, channel]
        return einops.rearrange(img, "c h w -> h w c")

    # 转换所有图像
    images = data["images"]
    images_dict = {name: convert_image(img) for name, img in images.items()}

    # 更新数据字典
    data["images"] = images_dict
    data["state"] = state
    return data


def _decode_state(state: np.ndarray, *, adapt_to_pi: bool = False) -> np.ndarray:
    # 解码状态向量
    #
    # 可选地将状态从 Aloha 空间转换到 pi 空间，包括:
    # - 翻转特定关节符号
    # - 转换夹爪位置表示
    #
    # Args:
    #     state: 原始状态向量
    #     adapt_to_pi: 是否进行空间转换
    #
    # Returns:
    #     解码后的状态向量
    if adapt_to_pi:
        # 翻转关节符号
        state = _joint_flip_mask() * state
        # 反转 Aloha 运行时应用的夹爪变换
        state[[6, 13]] = _gripper_to_angular(state[[6, 13]])
    return state


def _encode_actions(actions: np.ndarray, *, adapt_to_pi: bool = False) -> np.ndarray:
    # 编码动作序列
    #
    # 将动作从 pi 空间转换到 Aloha 空间，用于推理输出
    #
    # Args:
    #     actions: pi 空间的动作序列，形状 [action_horizon, 14]
    #     adapt_to_pi: 是否进行空间转换
    #
    # Returns:
    #     Aloha 空间的动作序列
    if adapt_to_pi:
        # 翻转关节符号
        actions = _joint_flip_mask() * actions
        # 转换夹爪位置从角度空间
        actions[:, [6, 13]] = _gripper_from_angular(actions[:, [6, 13]])
    return actions


def _encode_actions_inv(actions: np.ndarray, *, adapt_to_pi: bool = False) -> np.ndarray:
    # 逆向编码动作序列
    #
    # 将动作从 Aloha 空间转换到 pi 空间，用于训练输入
    #
    # Args:
    #     actions: Aloha 空间的动作序列，形状 [action_horizon, 14]
    #     adapt_to_pi: 是否进行空间转换
    #
    # Returns:
    #     pi 空间的动作序列
    if adapt_to_pi:
        # 翻转关节符号
        actions = _joint_flip_mask() * actions
        # 逆向转换夹爪位置
        actions[:, [6, 13]] = _gripper_from_angular_inv(actions[:, [6, 13]])
    return actions
