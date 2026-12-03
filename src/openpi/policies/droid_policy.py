# DROID 策略模块 (DROID Policy Module)
#
# 本模块实现了 DROID 数据集策略的数据转换功能。
# DROID (Dexterous Robot In-Distribution) 是一个大规模机器人操作数据集，
# 包含多种机器人平台和任务。
#
# 主要功能:
#     - make_droid_example: 生成随机的 DROID 策略输入示例
#     - DroidInputs: 将 DROID 格式输入转换为模型期望格式
#     - DroidOutputs: 将模型输出转换为 DROID 格式
#
# 数据格式说明:
#     DROID 使用 LeRobot 格式存储数据，图像存储为 float32 (C,H,W)，
#     但推理时需要转换为 uint8 (H,W,C)。
#
# 模型支持:
#     - PI0: 标准 pi0 模型
#     - PI05: pi0-5 模型
#     - PI0_FAST: FAST (Fast Action via Transducer) 模型
import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


def make_droid_example() -> dict:
    r"""创建一个随机的 DROID 策略输入示例，用于测试和演示。

    返回字典包含:
        - observation/exterior_image_1_left: 外部相机图像 (H, W, C)
        - observation/wrist_image_left: 腕部相机图像 (H, W, C)
        - observation/joint_position: 关节位置，形状为 (7,)
        - observation/gripper_position: 夹爪位置，形状为 (1,) 或标量
        - prompt: 语言指令

    Returns:
        DROID 策略的示例输入字典
    """
    return {
        "observation/exterior_image_1_left": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/wrist_image_left": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        # 7个关节位置
        "observation/joint_position": np.random.rand(7),
        # 夹爪位置
        "observation/gripper_position": np.random.rand(1),
        # 语言指令
        "prompt": "do something",
    }


def _parse_image(image) -> np.ndarray:
    # 解析图像数据
    #
    # 将图像从 LeRobot 格式转换为模型期望格式:
    # - LeRobot 格式: float32 (C, H, W)
    # - 期望格式: uint8 (H, W, C)
    #
    # 此函数用于处理数据加载，在策略推理时会被跳过。
    #
    # Args:
    #     image: 输入图像，可能是 float32 (C,H,W) 或 uint8 (H,W,C)
    #
    # Returns:
    #     转换后的 uint8 格式图像，形状为 (H, W, C)
    image = np.asarray(image)
    # 如果是浮点类型，转换为 uint8 (假设值范围是 [0, 1])
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    # 如果是通道优先格式，转换为通道最后格式
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class DroidInputs(transforms.DataTransformFn):
    # DROID 策略的输入转换类
    #
    # 将 DROID 数据集格式转换为模型期望的输入格式。
    # 根据模型类型(PI0/PI05 或 PI0_FAST)构建不同的输入结构。
    #
    # 属性:
    #     model_type: 模型类型，决定输入图像的配置方式
    # 决定使用哪个模型，影响图像输入配置
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        # 执行输入数据转换
        #
        # 转换步骤:
        # 1. 组合关节位置和夹爪位置形成状态向量
        # 2. 解析外部相机和腕部相机图像
        # 3. 根据模型类型构建图像字典和掩码
        # 4. 可选地处理动作数据(训练时)
        # 5. 处理语言指令
        #
        # Args:
        #     data: DROID 格式的原始输入数据字典
        #
        # Returns:
        #     转换后的输入字典，符合模型期望格式
        # 获取夹爪位置并确保是1维数组
        gripper_pos = np.asarray(data["observation/gripper_position"])
        if gripper_pos.ndim == 0:
            # 确保夹爪位置是1维数组而非标量，以便与关节位置拼接
            gripper_pos = gripper_pos[np.newaxis]
        # 拼接关节位置和夹爪位置形成状态向量
        state = np.concatenate([data["observation/joint_position"], gripper_pos])

        # 解析图像，从 LeRobot 格式转换为 uint8 (H,W,C)
        base_image = _parse_image(data["observation/exterior_image_1_left"])
        wrist_image = _parse_image(data["observation/wrist_image_left"])

        # 根据模型类型配置图像输入
        match self.model_type:
            case _model.ModelType.PI0 | _model.ModelType.PI05:
                # PI0/PI05 模型: 使用 base + left_wrist + right_wrist(填充)
                names = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
                images = (base_image, wrist_image, np.zeros_like(base_image))
                # 右腕相机缺失，掩码设为 False
                image_masks = (np.True_, np.True_, np.False_)
            case _model.ModelType.PI0_FAST:
                # FAST 模型: 使用 base_0 + base_1(填充) + wrist_0
                names = ("base_0_rgb", "base_1_rgb", "wrist_0_rgb")
                # FAST 模型不掩码填充图像
                images = (base_image, np.zeros_like(base_image), wrist_image)
                image_masks = (np.True_, np.True_, np.True_)
            case _:
                raise ValueError(f"Unsupported model type: {self.model_type}")

        # 构建输入字典
        inputs = {
            "state": state,
            "image": dict(zip(names, images, strict=True)),
            "image_mask": dict(zip(names, image_masks, strict=True)),
        }

        # 仅在训练时处理动作数据
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"])

        # 处理语言指令，如果是 bytes 则解码为字符串
        if "prompt" in data:
            if isinstance(data["prompt"], bytes):
                data["prompt"] = data["prompt"].decode("utf-8")
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class DroidOutputs(transforms.DataTransformFn):
    # DROID 策略的输出转换类
    #
    # 将模型输出转换为 DROID 格式。
    # 只返回前8维动作(7个关节 + 1个夹爪)。
    def __call__(self, data: dict) -> dict:
        # 保留所有前导维度，只在最后一维截取 DROID 的前 8 个动作分量。
        # 执行输出数据转换
        #
        # 只返回动作的前8维(7个关节位置 + 1个夹爪位置)。
        #
        # Args:
        #     data: 模型输出数据字典，包含动作序列
        #
        # Returns:
        #     转换后的输出字典，动作形状为 [action_horizon, 8]
        # 只返回前8维动作
        return {"actions": np.asarray(data["actions"][..., :8])}
