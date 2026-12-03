# LIBERO 策略模块 (LIBERO Policy Module)
#
# 本模块实现了 LIBERO 基准测试策略的数据转换功能。
# LIBERO (Lifelong Robot Learning Benchmark) 是一个用于评估
# 机器人终身学习能力的基准测试套件。
#
# 主要功能:
#     - make_libero_example: 生成随机的 LIBERO 策略输入示例
#     - LiberoInputs: 将 LIBERO 格式输入转换为模型期望格式
#     - LiberoOutputs: 将模型输出转换为 LIBERO 格式
#
# 自定义数据集参考:
#     本模块中的注释详细说明了如何为自己的数据集适配这些转换类。
#     关键修改点包括：
#     - 图像数据键名
#     - 状态维度
#     - 动作维度
#     - 掩码设置
#
# 模型支持:
#     - PI0: 标准 pi0 模型
#     - PI0_FAST: FAST 模型(对填充图像不掩码)
import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


def make_libero_example() -> dict:
    r"""创建一个随机的 LIBERO 策略输入示例，用于测试和演示。

    返回字典包含:
        - observation/state: 机器人状态，形状为 (8,)
        - observation/image: 外部视角图像 (H, W, C)
        - observation/wrist_image: 腕部视角图像 (H, W, C)
        - prompt: 语言指令

    Returns:
        LIBERO 策略的示例输入字典
    """
    return {
        # 8维状态向量
        "observation/state": np.random.rand(8),
        "observation/image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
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
class LiberoInputs(transforms.DataTransformFn):
    r"""
    LIBERO 策略的输入转换类 (Libero Inputs)

    此类用于将数据转换为模型期望的输入格式。同时用于训练和推理。

    对于自定义数据集，可以复制此类并根据以下注释修改键名，
    将数据集的正确元素输入到模型中。

    属性:
        model_type: 模型类型，决定图像掩码的设置方式
    """

    # 决定使用哪个模型。对于自定义数据集不要修改此项。
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        # 执行输入数据转换
        #
        # 转换步骤:
        # 1. 解析图像，从 LeRobot 格式转换为 uint8 (H,W,C)
        # 2. 构建图像字典和掩码
        # 3. 处理动作数据(训练时)
        # 4. 处理语言指令
        #
        # 对于自定义数据集:
        # - 修改图像键名以匹配你的数据集
        # - 如果不存在某种图像(如腕部图像)，可以用零填充
        #
        # Args:
        #     data: LIBERO 格式的原始输入数据字典
        #
        # Returns:
        #     转换后的输入字典，符合模型期望格式
        # 可能需要将图像解析为 uint8 (H,W,C)，因为 LeRobot 自动存储为 float32 (C,H,W)，
        # 在策略推理时会被跳过。
        # 对于自定义数据集保留此项，但如果图像存储在不同的键名中(不是 "observation/image"
        # 或 "observation/wrist_image")，应在下面修改。
        # Pi0 模型目前支持三种图像输入：一个第三人称视角和两个腕部视角(左右)。
        # 如果你的数据集没有某种类型的图像(如腕部图像)，可以在这里注释掉并用零填充，
        # 就像我们处理右腕图像那样。
        base_image = _parse_image(data["observation/image"])
        wrist_image = _parse_image(data["observation/wrist_image"])

        # 创建输入字典。不要修改下面字典中的键名。
        inputs = {
            "state": data["observation/state"],
            "image": {
                # 基础/第三人称视角
                "base_0_rgb": base_image,
                # 左腕视角
                "left_wrist_0_rgb": wrist_image,
                # 用适当形状的零数组填充任何不存在的图像
                # 右腕视角(填充)
                "right_wrist_0_rgb": np.zeros_like(base_image),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                # 我们只对 pi0 模型掩码填充图像，不对 pi0-FAST。对于自定义数据集不要修改此项。
                "right_wrist_0_rgb": np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_,
            },
        }

        # 将动作填充到模型动作维度。对于自定义数据集保留此项。
        # 动作仅在训练时可用。
        if "actions" in data:
            inputs["actions"] = data["actions"]

        # 将提示词(即语言指令)传递给模型。
        # 对于自定义数据集保留此项(但如果指令不存储在 "prompt" 中则修改键名；
        # 输出字典始终需要有 "prompt" 键)。
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class LiberoOutputs(transforms.DataTransformFn):
    r"""
    LIBERO 策略的输出转换类 (Libero Outputs)

    此类用于将模型输出转换回数据集特定格式。仅用于推理。

    对于自定义数据集，可以复制此类并根据注释修改动作维度。
    """

    def __call__(self, data: dict) -> dict:
        # 保留所有前导维度，只在最后一维截取 LIBERO 的前 7 个动作分量。
        # 执行输出数据转换
        #
        # 只返回前 N 个动作 —— 因为我们上面将动作填充以适应模型动作维度，
        # 现在需要从返回字典中解析出正确数量的动作。
        #
        # 对于 LIBERO，我们只返回前7个动作(因为其余是填充)。
        # 对于自定义数据集，将 `7` 替换为你数据集的动作维度。
        #
        # Args:
        #     data: 模型输出数据字典，包含动作序列
        #
        # Returns:
        #     转换后的输出字典，动作形状为 [action_horizon, action_dim]
        # 只返回前7维动作(LIBERO 的动作维度)
        return {"actions": np.asarray(data["actions"][..., :7])}
