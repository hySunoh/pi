# PyTorch 预处理模块
#
# 本模块提供用于机器人观测数据预处理的 PyTorch 实现。
# 主要功能包括图像尺寸调整、归一化和数据增强。
#
# 设计目标：
# - 与 torch.compile 兼容，支持 JIT 编译优化
# - 支持多种相机视角（底座、左腕、右腕）
# - 提供训练时的数据增强（几何变换、颜色变换）
#
# 预处理流程：
# 1. 格式转换：处理 [B, C, H, W] 和 [B, H, W, C] 两种格式
# 2. 尺寸调整：将图像调整为标准分辨率（默认 224x224）
# 3. 归一化：将像素值从 [-1, 1] 转换到 [0, 1]
# 4. 数据增强（仅训练）：
#    - 随机裁剪和缩放（非腕部相机）
#    - 随机旋转（非腕部相机）
#    - 亮度、对比度、饱和度调整（所有相机）
# 5. 反归一化：将像素值转换回 [-1, 1]
#
# 示例用法：
#     >>> observation = ...  # 原始观察数据
#     >>> processed = preprocess_observation_pytorch(observation, train=True)
#     >>> images = processed.images  # 预处理后的图像字典
#     >>> state = processed.state    # 机器人状态
from collections.abc import Sequence
import logging

import torch

from openpi.shared import image_tools

logger = logging.getLogger("openpi")

# 默认图像键（从 model.py 移动）
# 包含底座相机和两个腕部相机的图像键
IMAGE_KEYS = (
    # 底座相机 RGB 图像
    "base_0_rgb",
    # 左腕相机 RGB 图像
    "left_wrist_0_rgb",
    # 右腕相机 RGB 图像
    "right_wrist_0_rgb",
)

# 标准图像分辨率（高度, 宽度）
IMAGE_RESOLUTION = (224, 224)


def preprocess_observation_pytorch(
    observation,
    *,
    train: bool = False,
    image_keys: Sequence[str] = IMAGE_KEYS,
    image_resolution: tuple[int, int] = IMAGE_RESOLUTION,
):
    r"""torch.compile 兼容版本的观测数据预处理函数，使用简化的类型注解。

    该函数避免使用可能导致 torch.compile 问题的复杂类型注解。

    预处理流程：
    1. 验证必需的图像键是否存在
    2. 处理图像格式（channels-first vs channels-last）
    3. 调整图像尺寸到标准分辨率
    4. 数据增强（仅训练模式）：
       - 随机裁剪和缩放
       - 随机旋转
       - 颜色抖动
    5. 生成图像掩码

    参数:
        observation: 观察对象，包含 images, state, tokenized_prompt 等属性
        train: 是否为训练模式（决定是否应用数据增强）
        image_keys: 需要处理的图像键列表
        image_resolution: 目标图像分辨率 (height, width)

    返回:
        SimpleProcessedObservation: 包含预处理结果的对象
        - images: 预处理后的图像字典
        - image_masks: 图像掩码字典
        - state: 机器人状态
        - tokenized_prompt: 分词后的提示
        - tokenized_prompt_mask: 提示掩码
        - token_ar_mask: 自回归掩码
        - token_loss_mask: 损失掩码

    异常:
        ValueError: 如果必需的图像键缺失
    """
    # 验证图像键是否存在
    if not set(image_keys).issubset(observation.images):
        raise ValueError(f"images dict missing keys: expected {image_keys}, got {list(observation.images)}")

    # 获取批次形状（除了状态维度外的所有维度）
    batch_shape = observation.state.shape[:-1]

    # 处理每个图像
    out_images = {}
    for key in image_keys:
        image = observation.images[key]

        # TODO: This is a hack to handle both [B, C, H, W] and [B, H, W, C] formats
        # 处理两种格式：[B, C, H, W] 和 [B, H, W, C]
        # 检查通道是否在维度 1（channels-first）
        is_channels_first = image.shape[1] == 3

        if is_channels_first:
            # 将 [B, C, H, W] 转换为 [B, H, W, C] 以便处理
            image = image.permute(0, 2, 3, 1)

        # 如果需要，调整图像尺寸
        if image.shape[1:3] != image_resolution:
            logger.info(f"Resizing image {key} from {image.shape[1:3]} to {image_resolution}")
            image = image_tools.resize_with_pad_torch(image, *image_resolution)

        if train:
            # 从 [-1, 1] 转换到 [0, 1] 以应用 PyTorch 数据增强
            image = image / 2.0 + 0.5

            # 应用 PyTorch 数据增强
            if "wrist" not in key:
                # 对非腕部相机应用几何增强
                height, width = image.shape[1:3]

                # 随机裁剪和缩放参数
                crop_height = int(height * 0.95)
                crop_width = int(width * 0.95)

                # 随机裁剪
                max_h = height - crop_height
                max_w = width - crop_width
                if max_h > 0 and max_w > 0:
                    # 使用张量操作代替 .item() 以保持 torch.compile 兼容性
                    start_h = torch.randint(0, max_h + 1, (1,), device=image.device)
                    start_w = torch.randint(0, max_w + 1, (1,), device=image.device)
                    image = image[:, start_h : start_h + crop_height, start_w : start_w + crop_width, :]

                # 调整回原始尺寸
                image = torch.nn.functional.interpolate(
                    image.permute(0, 3, 1, 2),  # [b, h, w, c] -> [b, c, h, w]
                    size=(height, width),
                    mode="bilinear",
                    align_corners=False,
                ).permute(0, 2, 3, 1)  # [b, c, h, w] -> [b, h, w, c]

                # 随机旋转（小角度）
                # 使用张量操作代替 .item() 以保持 torch.compile 兼容性
                # -5 到 5 度之间的随机角度
                angle = torch.rand(1, device=image.device) * 10 - 5
                # 仅当角度显著时旋转
                if torch.abs(angle) > 0.1:
                    # 转换为弧度
                    angle_rad = angle * torch.pi / 180.0

                    # 创建旋转矩阵
                    cos_a = torch.cos(angle_rad)
                    sin_a = torch.sin(angle_rad)

                    # 使用 grid_sample 应用旋转
                    grid_x = torch.linspace(-1, 1, width, device=image.device)
                    grid_y = torch.linspace(-1, 1, height, device=image.device)

                    # 创建网格
                    grid_y, grid_x = torch.meshgrid(grid_y, grid_x, indexing="ij")

                    # 扩展到批次维度
                    grid_x = grid_x.unsqueeze(0).expand(image.shape[0], -1, -1)
                    grid_y = grid_y.unsqueeze(0).expand(image.shape[0], -1, -1)

                    # 应用旋转变换
                    grid_x_rot = grid_x * cos_a - grid_y * sin_a
                    grid_y_rot = grid_x * sin_a + grid_y * cos_a

                    # 堆叠并重塑以用于 grid_sample
                    grid = torch.stack([grid_x_rot, grid_y_rot], dim=-1)

                    image = torch.nn.functional.grid_sample(
                        image.permute(0, 3, 1, 2),  # [b, h, w, c] -> [b, c, h, w]
                        grid,
                        mode="bilinear",
                        padding_mode="zeros",
                        align_corners=False,
                    ).permute(0, 2, 3, 1)  # [b, c, h, w] -> [b, h, w, c]

            # 对所有相机应用颜色增强
            # 随机亮度
            # 0.7 到 1.3
            brightness_factor = 0.7 + torch.rand(1, device=image.device) * 0.6
            image = image * brightness_factor

            # 随机对比度
            # 0.6 到 1.4
            contrast_factor = 0.6 + torch.rand(1, device=image.device) * 0.8
            mean = image.mean(dim=[1, 2, 3], keepdim=True)
            image = (image - mean) * contrast_factor + mean

            # 随机饱和度
            # 0.5 到 1.5
            saturation_factor = 0.5 + torch.rand(1, device=image.device) * 1.0
            gray = image.mean(dim=-1, keepdim=True)
            image = gray + (image - gray) * saturation_factor

            # 将值限制在 [0, 1]
            image = torch.clamp(image, 0, 1)

            # 转换回 [-1, 1]
            image = image * 2.0 - 1.0

        # 如果原始格式是 channels-first，则转换回去
        if is_channels_first:
            image = image.permute(0, 3, 1, 2)  # [B, H, W, C] -> [B, C, H, W]

        out_images[key] = image

    # 生成掩码
    out_masks = {}
    for key in out_images:
        if key not in observation.image_masks:
            # 默认不掩码
            out_masks[key] = torch.ones(batch_shape, dtype=torch.bool, device=observation.state.device)
        else:
            out_masks[key] = observation.image_masks[key]

    # 创建简单对象以替代复杂的 Observation 类
    class SimpleProcessedObservation:
        # 简单的预处理观察结果容器类。
        #
        # 属性:
        #     images: 预处理后的图像字典
        #     image_masks: 图像掩码字典
        #     state: 机器人状态张量
        #     tokenized_prompt: 分词后的提示
        #     tokenized_prompt_mask: 提示掩码
        #     token_ar_mask: 自回归掩码
        #     token_loss_mask: 损失掩码
        def __init__(self, **kwargs):
            # 把预处理后的字段装进轻量对象，供模型用 .images/.state 等属性读取；这里不复制张量。
            for key, value in kwargs.items():
                setattr(self, key, value)

    return SimpleProcessedObservation(
        images=out_images,
        image_masks=out_masks,
        state=observation.state,
        tokenized_prompt=observation.tokenized_prompt,
        tokenized_prompt_mask=observation.tokenized_prompt_mask,
        token_ar_mask=observation.token_ar_mask,
        token_loss_mask=observation.token_loss_mask,
    )
