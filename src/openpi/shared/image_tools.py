# 图像处理工具模块。
#
# 此模块提供图像尺寸调整和填充的工具函数，支持 JAX 和 PyTorch 两种后端。
# 主要功能包括：
# - resize_with_pad: 使用 JAX 调整图像大小并填充
# - resize_with_pad_torch: 使用 PyTorch 调整图像大小并填充
#
# 这两个函数都实现了保持图像长宽比的无失真缩放，通过黑色填充（uint8）
# 或 -1 填充（float32）来达到目标尺寸。
#
# 支持的输入格式：
# - uint8 图像：值范围 [0, 255]，填充值为 0
# - float32 图像：值范围 [-1, 1]，填充值为 -1.0
#
# 示例：
#     import jax.numpy as jnp
#     from openpi.shared import image_tools
#
#     # JAX 版本
#     images = jnp.zeros((2, 100, 100, 3), dtype=jnp.uint8)  # 2张100x100的RGB图像
#     resized = image_tools.resize_with_pad(images, 224, 224)  # 调整为224x224
#
#     # PyTorch 版本
#     import torch
#     images = torch.zeros(2, 100, 100, 3, dtype=torch.uint8)
#     resized = image_tools.resize_with_pad_torch(images, 224, 224)
import functools

import jax
import jax.numpy as jnp
import torch
import torch.nn.functional as F  # noqa: N812

import openpi.shared.array_typing as at


# JIT编译，height, width, method为静态参数
@functools.partial(jax.jit, static_argnums=(1, 2, 3))
# 类型检查装饰器
@at.typecheck
def resize_with_pad(
    images: at.UInt8[at.Array, "*b h w c"] | at.Float[at.Array, "*b h w c"],
    height: int,
    width: int,
    method: jax.image.ResizeMethod = jax.image.ResizeMethod.LINEAR,
) -> at.UInt8[at.Array, "*b {height} {width} c"] | at.Float[at.Array, "*b {height} {width} c"]:
    r"""调整图像大小并填充到目标尺寸（JAX 版本）。

    复制 tf.image.resize_with_pad 的功能。通过黑色填充实现无失真缩放，
    保持原始图像的长宽比。如果输入是 float32，值必须在 [-1, 1] 范围内。

    Args:
        images: 输入图像张量，形状为 [*b, h, w, c]
                - *b: 任意数量的批次维度
                - h, w: 原始高度和宽度
                - c: 通道数（如 3 表示 RGB）
                支持 uint8 和 float32 数据类型
        height: 目标高度（像素）
        width: 目标宽度（像素）
        method: 插值方法，默认为 LINEAR（双线性插值）
                可选值：LINEAR, LANCZOS3, LANCZOS5, CUBIC 等

    Returns:
        调整大小并填充后的图像，形状为 [*b, height, width, c]

    Raises:
        ValueError: 如果输入数据类型不支持（非 uint8 或 float32）

    Example:
        >>> images = jnp.zeros((2, 100, 100, 3), dtype=jnp.uint8)
        >>> resized = resize_with_pad(images, 224, 224)
        >>> print(resized.shape)
        (2, 224, 224, 3)
    """
    # 检查是否有批次维度
    has_batch_dim = images.ndim == 4
    if not has_batch_dim:
        # 如果没有批次维度，添加一个批次维度
        images = images[None]  # type: ignore
    # 获取当前图像尺寸
    cur_height, cur_width = images.shape[1:3]
    # 计算缩放比例：选择高度和宽度比例中较大的一个
    # 这样可以确保图像填满目标尺寸的一边
    ratio = max(cur_width / width, cur_height / height)
    # 计算调整后的尺寸
    resized_height = int(cur_height / ratio)
    resized_width = int(cur_width / ratio)
    # 执行图像缩放
    resized_images = jax.image.resize(
        images, (images.shape[0], resized_height, resized_width, images.shape[3]), method=method
    )
    # 根据数据类型进行裁剪
    if images.dtype == jnp.uint8:
        # uint8 类型：从 float 四舍五入回 uint8，并限制在 [0, 255]
        resized_images = jnp.round(resized_images).clip(0, 255).astype(jnp.uint8)
    elif images.dtype == jnp.float32:
        # float32 类型：限制在 [-1.0, 1.0]
        resized_images = resized_images.clip(-1.0, 1.0)
    else:
        raise ValueError(f"Unsupported image dtype: {images.dtype}")

    # 计算填充量，使图像居中
    # divmod 返回商和余数，用于处理奇数尺寸的填充
    # 上下填充
    pad_h0, remainder_h = divmod(height - resized_height, 2)
    # 如果余数为1，底部多填充1像素
    pad_h1 = pad_h0 + remainder_h
    # 左右填充
    pad_w0, remainder_w = divmod(width - resized_width, 2)
    # 如果余数为1，右侧多填充1像素
    pad_w1 = pad_w0 + remainder_w
    # 执行填充
    # uint8 使用 0 填充，float32 使用 -1.0 填充
    padded_images = jnp.pad(
        resized_images,
        ((0, 0), (pad_h0, pad_h1), (pad_w0, pad_w1), (0, 0)),
        constant_values=0 if images.dtype == jnp.uint8 else -1.0,
    )

    # 如果原始输入没有批次维度，移除添加的批次维度
    if not has_batch_dim:
        padded_images = padded_images[0]
    return padded_images


def resize_with_pad_torch(
    images: torch.Tensor,
    height: int,
    width: int,
    mode: str = "bilinear",
) -> torch.Tensor:
    r"""调整图像大小并填充到目标尺寸（PyTorch 版本）。

    PyTorch 版本的 resize_with_pad。通过黑色填充实现无失真缩放，
    保持原始图像的长宽比。如果输入是 float32，值必须在 [-1, 1] 范围内。

    Args:
        images: 输入图像张量，支持两种格式：
                - channels-last: [*b, h, w, c]，最后一维 <= 4
                - channels-first: [*b, c, h, w]，最后一维 > 4
        height: 目标高度（像素）
        width: 目标宽度（像素）
        mode: 插值模式，默认为 'bilinear'（双线性插值）
              可选值：'bilinear', 'nearest', 'bicubic', 'area' 等

    Returns:
        调整大小并填充后的张量，格式与输入相同

    Raises:
        ValueError: 如果输入数据类型不支持

    Example:
        >>> images = torch.zeros(2, 100, 100, 3, dtype=torch.uint8)
        >>> resized = resize_with_pad_torch(images, 224, 224)
        >>> print(resized.shape)
        torch.Size([2, 224, 224, 3])
    """
    # 检查输入格式：channels-last 还是 channels-first
    # 如果最后一维 <= 4，假设为 channels-last 格式 [..., h, w, c]
    if images.shape[-1] <= 4:
        channels_last = True
        # 转换为 channels-first 格式以使用 PyTorch 操作
        if images.dim() == 3:
            # 如果没有批次维度，添加一个
            images = images.unsqueeze(0)
        # 转换维度：[b, h, w, c] -> [b, c, h, w]
        images = images.permute(0, 3, 1, 2)
    else:
        channels_last = False
        # 已经是 channels-first 格式
        if images.dim() == 3:
            images = images.unsqueeze(0)  # Add batch dimension

    # 获取当前图像尺寸
    batch_size, channels, cur_height, cur_width = images.shape

    # 计算缩放比例
    ratio = max(cur_width / width, cur_height / height)
    resized_height = int(cur_height / ratio)
    resized_width = int(cur_width / ratio)

    # 执行图像缩放
    resized_images = F.interpolate(
        images, size=(resized_height, resized_width), mode=mode, align_corners=False if mode == "bilinear" else None
    )

    # 根据数据类型进行裁剪
    if images.dtype == torch.uint8:
        # uint8 类型：四舍五入并限制范围
        resized_images = torch.round(resized_images).clamp(0, 255).to(torch.uint8)
    elif images.dtype == torch.float32:
        # float32 类型：限制在 [-1.0, 1.0]
        resized_images = resized_images.clamp(-1.0, 1.0)
    else:
        raise ValueError(f"Unsupported image dtype: {images.dtype}")

    # 计算填充量
    pad_h0, remainder_h = divmod(height - resized_height, 2)
    pad_h1 = pad_h0 + remainder_h
    pad_w0, remainder_w = divmod(width - resized_width, 2)
    pad_w1 = pad_w0 + remainder_w

    # 执行填充
    # PyTorch 的 F.pad 参数顺序：(left, right, top, bottom)
    constant_value = 0 if images.dtype == torch.uint8 else -1.0
    padded_images = F.pad(
        resized_images,
        (pad_w0, pad_w1, pad_h0, pad_h1),  # left, right, top, bottom
        mode="constant",
        value=constant_value,
    )

    # 如果需要，转换回原始格式
    if channels_last:
        # 转换回 channels-last 格式：[b, c, h, w] -> [b, h, w, c]
        padded_images = padded_images.permute(0, 2, 3, 1)
        # 如果原始输入没有批次维度，移除它
        if batch_size == 1 and images.shape[0] == 1:
            padded_images = padded_images.squeeze(0)  # Remove batch dimension if it was added

    return padded_images
