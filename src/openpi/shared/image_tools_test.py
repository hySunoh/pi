# 图像处理工具模块的测试文件。
#
# 此模块包含对 image_tools.py 中图像处理功能的单元测试，
# 主要测试 resize_with_pad 函数的各种场景：
# - 放大图像（小尺寸 -> 大尺寸）
# - 缩小图像（大尺寸 -> 小尺寸）
# - 保持尺寸不变
# - 奇数尺寸填充处理
#
# 测试使用 JAX NumPy 创建测试数据，并验证输出形状和像素值。
import jax.numpy as jnp

from openpi.shared import image_tools


def test_resize_with_pad_shapes():
    # 测试 resize_with_pad 函数的输出形状。
    #
    # 验证以下场景：
    # 1. 放大图像：小尺寸 -> 大尺寸
    # 2. 缩小图像：大尺寸 -> 小尺寸
    # 3. 保持尺寸不变
    # 4. 奇数尺寸填充：非对称填充场景
    #
    # 所有测试都验证：
    # - 输出形状与目标尺寸匹配
    # - 黑色区域（填充部分）的像素值为 0
    # 测试用例 1：放大图像（小尺寸 -> 大尺寸）
    # 输入：2张10x10的RGB图像
    # 形状: (batch_size, height, width, channels)
    images = jnp.zeros((2, 10, 10, 3), dtype=jnp.uint8)
    # 目标高度
    height = 20
    # 目标宽度
    width = 20
    resized_images = image_tools.resize_with_pad(images, height, width)
    # 验证输出形状正确
    assert resized_images.shape == (2, height, width, 3)
    # 验证填充区域为 0（黑色）
    assert jnp.all(resized_images == 0)

    # 测试用例 2：缩小图像（大尺寸 -> 小尺寸）
    # 输入：3张30x30的RGB图像
    images = jnp.zeros((3, 30, 30, 3), dtype=jnp.uint8)
    # 目标高度
    height = 15
    # 目标宽度
    width = 15
    resized_images = image_tools.resize_with_pad(images, height, width)
    # 验证输出形状正确
    assert resized_images.shape == (3, height, width, 3)
    # 验证填充区域为 0
    assert jnp.all(resized_images == 0)

    # 测试用例 3：保持尺寸不变
    # 输入：1张50x50的RGB图像
    images = jnp.zeros((1, 50, 50, 3), dtype=jnp.uint8)
    # 目标高度与原始相同
    height = 50
    # 目标宽度与原始相同
    width = 50
    resized_images = image_tools.resize_with_pad(images, height, width)
    # 验证输出形状不变
    assert resized_images.shape == (1, height, width, 3)
    # 验证像素值不变
    assert jnp.all(resized_images == 0)

    # 测试用例 4：奇数尺寸填充（非对称填充场景）
    # 输入：1张256x320的RGB图像（宽高比 0.8）
    # 目标：60x80（宽高比 0.75）
    # 这将导致非对称填充（一侧比另一侧多1像素）
    images = jnp.zeros((1, 256, 320, 3), dtype=jnp.uint8)
    # 目标高度
    height = 60
    # 目标宽度
    width = 80
    resized_images = image_tools.resize_with_pad(images, height, width)
    # 验证输出形状正确
    assert resized_images.shape == (1, height, width, 3)
    # 验证填充区域为 0
    assert jnp.all(resized_images == 0)
