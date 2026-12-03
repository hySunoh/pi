# Copyright 2024 Big Vision Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

r"""SigLIP 视觉编码器（基于 big_vision 的重构简化版）。

本模块实现了 SigLIP 视觉编码器，用于 OpenPI 项目中的图像特征提取。
SigLIP 是一个基于 Vision Transformer 的图像编码器，被设计为与语言模型对齐。

主要组件：
- posemb_sincos_2d: 2D 正弦-余弦位置编码
- get_posemb: 获取位置编码
- MlpBlock: MLP 块
- Encoder1DBlock: Transformer 编码器块
- Encoder: Transformer 编码器
- MAPHead: 多头注意力池化
- _Module: ViT 模型
- Module: 工厂函数
- decode_variant: 变体解码函数
"""

from collections.abc import Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

import openpi.training.sharding as sharding


def posemb_sincos_2d(h, w, width, temperature=10_000.0, dtype=jnp.float32):
    r"""2D 正弦-余弦位置编码（遵循 MoCo v3 逻辑）。

    参数:
        h: 高度
        w: 宽度
        width: 嵌入维度
        temperature: 温度参数
        dtype: 数据类型

    返回:
        位置编码，形状 [1, h*w, width]
    """
    y, x = jnp.mgrid[:h, :w]

    assert width % 4 == 0, "Width must be mult of 4 for sincos posemb"
    omega = jnp.arange(width // 4) / (width // 4 - 1)
    omega = 1.0 / (temperature**omega)
    y = jnp.einsum("m,d->md", y.flatten(), omega)
    x = jnp.einsum("m,d->md", x.flatten(), omega)
    pe = jnp.concatenate([jnp.sin(x), jnp.cos(x), jnp.sin(y), jnp.cos(y)], axis=1)
    return jnp.asarray(pe, dtype)[None, :, :]


def get_posemb(self, typ, seqshape, width, name, dtype=jnp.float32):
    # 获取位置编码。
    #
    # 参数:
    #     self: 模块实例
    #     typ: 位置编码类型（"learn" 或 "sincos2d"）
    #     seqshape: 序列形状
    #     width: 嵌入维度
    #     name: 参数名称
    #     dtype: 数据类型
    #
    # 返回:
    #     位置编码
    if typ == "learn":
        # 可学习的位置编码
        return self.param(
            name,
            nn.initializers.normal(stddev=1 / np.sqrt(width)),
            (1, np.prod(seqshape), width),
            dtype,
        )
    if typ == "sincos2d":
        # 2D 正弦-余弦位置编码
        return posemb_sincos_2d(*seqshape, width, dtype=dtype)
    raise ValueError(f"Unknown posemb type: {typ}")


class MlpBlock(nn.Module):
    r"""Transformer MLP / 前馈块。

    属性:
        mlp_dim: MLP 隐藏层维度（默认为输入维度的 4 倍）
        dropout: Dropout 率
        dtype_mm: 矩阵乘法数据类型
    """

    mlp_dim: int | None = None  # Defaults to 4x input dim
    dropout: float = 0.0
    dtype_mm: str = "float32"

    @nn.compact
    def __call__(self, x, deterministic=True):  # noqa: FBT002
        r"""应用 Transformer MlpBlock 模块。

        参数:
            x: 输入张量
            deterministic: 是否确定性模式

        返回:
            输出张量
        """
        inits = {
            "kernel_init": nn.initializers.xavier_uniform(),
            "bias_init": nn.initializers.normal(stddev=1e-6),
        }

        _, _, d = x.shape  # n,l,d
        x = nn.Dense(self.mlp_dim or 4 * d, dtype=self.dtype_mm, **inits)(x)
        x = nn.gelu(x)
        x = nn.Dropout(rate=self.dropout)(x, deterministic)
        return nn.Dense(d, dtype=self.dtype_mm, **inits)(x)


class Encoder1DBlock(nn.Module):
    r"""单个 Transformer 编码器块（多头自注意力 + MLP）。

    属性:
        mlp_dim: MLP 隐藏层维度
        num_heads: 注意力头数
        dropout: Dropout 率
        dtype_mm: 矩阵乘法数据类型
    """

    mlp_dim: int | None = None  # Defaults to 4x input dim
    num_heads: int = 12
    dropout: float = 0.0
    dtype_mm: str = "float32"

    @nn.compact
    def __call__(self, x, deterministic=True):  # noqa: FBT002
        # 应用 Encoder1DBlock 模块。
        #
        # 参数:
        #     x: 输入张量
        #     deterministic: 是否确定性模式
        #
        # 返回:
        #     (输出张量, 中间输出字典) 元组
        out = {}
        x = sharding.activation_sharding_constraint(x)
        # 层归一化
        y = nn.LayerNorm(dtype=self.dtype_mm)(x)
        # 多头自注意力
        y = out["sa"] = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads,
            kernel_init=nn.initializers.xavier_uniform(),
            deterministic=deterministic,
            dtype=self.dtype_mm,
        )(y, y)
        y = sharding.activation_sharding_constraint(y)
        y = nn.Dropout(rate=self.dropout)(y, deterministic)
        x = out["+sa"] = x + y

        # MLP 块
        y = nn.LayerNorm(dtype=self.dtype_mm)(x)
        y = out["mlp"] = MlpBlock(
            mlp_dim=self.mlp_dim,
            dropout=self.dropout,
            dtype_mm=self.dtype_mm,
        )(y, deterministic)
        y = sharding.activation_sharding_constraint(y)
        y = nn.Dropout(rate=self.dropout)(y, deterministic)
        x = out["+mlp"] = x + y
        x = sharding.activation_sharding_constraint(x)
        return x, out


class Encoder(nn.Module):
    r"""Transformer 模型编码器（用于序列到序列翻译）。

    属性:
        depth: 层数
        mlp_dim: MLP 隐藏层维度
        num_heads: 注意力头数
        dropout: Dropout 率
        scan: 是否使用扫描
        remat_policy: 重计算策略
        dtype_mm: 矩阵乘法数据类型
    """

    depth: int
    mlp_dim: int | None = None  # Defaults to 4x input dim
    num_heads: int = 12
    dropout: float = 0.0
    scan: bool = False
    remat_policy: str = "nothing_saveable"
    dtype_mm: str = "float32"

    @nn.compact
    def __call__(self, x, deterministic=True):  # noqa: FBT002
        # 应用 Transformer 编码器。
        #
        # 参数:
        #     x: 输入张量
        #     deterministic: 是否确定性模式
        #
        # 返回:
        #     (输出张量, 中间输出字典) 元组
        out = {}

        if self.scan:
            # 使用扫描实现层循环
            block = nn.remat(
                Encoder1DBlock,
                prevent_cse=False,
                static_argnums=(2,),  # 0=self, 2=deterministic
                policy=getattr(jax.checkpoint_policies, self.remat_policy, None),
            )
            x, scan_out = nn.scan(
                block,
                variable_axes={"params": 0},
                split_rngs={"params": True, "dropout": True},
                in_axes=nn.broadcast,
                length=self.depth,
            )(
                name="encoderblock",
                dtype_mm=self.dtype_mm,
                mlp_dim=self.mlp_dim,
                num_heads=self.num_heads,
                dropout=self.dropout,
            )(x, deterministic)
            for lyr in range(self.depth):
                out[f"block{lyr:02d}"] = jax.tree.map(lambda o, lyr=lyr: o[lyr], scan_out)
        else:
            # 常规循环实现
            for lyr in range(self.depth):
                block_cur = Encoder1DBlock(
                    name=f"encoderblock_{lyr}",
                    dtype_mm=self.dtype_mm,
                    mlp_dim=self.mlp_dim,
                    num_heads=self.num_heads,
                    dropout=self.dropout,
                )
                x, out[f"block{lyr:02d}"] = block_cur(x, deterministic)
            # 最后一个块的别名，但不含数字
            out["pre_ln"] = x

        return nn.LayerNorm(name="encoder_norm", dtype=self.dtype_mm)(x), out


class MAPHead(nn.Module):
    r"""多头注意力池化。

    属性:
        mlp_dim: MLP 隐藏层维度
        num_heads: 注意力头数
        dtype_mm: 矩阵乘法数据类型
    """

    mlp_dim: int | None = None  # Defaults to 4x input dim
    num_heads: int = 12
    dtype_mm: str = "float32"

    @nn.compact
    def __call__(self, x):
        # 应用 MAPHead。
        #
        # 参数:
        #     x: 输入张量，形状 [n, l, d]
        #
        # 返回:
        #     池化后的输出，形状 [n, d]
        n, _, d = x.shape  # n,l,d
        # 可学习的查询 probe
        probe = self.param("probe", nn.initializers.xavier_uniform(), (1, 1, d), x.dtype)
        probe = jnp.tile(probe, [n, 1, 1])

        # 多头注意力
        x = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads,
            dtype=self.dtype_mm,
            kernel_init=nn.initializers.xavier_uniform(),
        )(probe, x)

        y = nn.LayerNorm(dtype=self.dtype_mm)(x)
        x = x + MlpBlock(mlp_dim=self.mlp_dim, dtype=self.dtype_mm)(y)
        return x[:, 0]


class _Module(nn.Module):
    r"""ViT 模型。

    属性:
        num_classes: 类别数
        patch_size: Patch 大小
        width: 模型维度
        depth: 层数
        mlp_dim: MLP 隐藏层维度
        num_heads: 注意力头数
        posemb: 位置编码类型（"learn" 或 "sincos2d"）
        rep_size: 表示层大小
        dropout: Dropout 率
        pool_type: 池化类型（"gap", "map", "tok", "0", "none"）
        head_zeroinit: 是否零初始化头部
        scan: 是否使用扫描
        remat_policy: 重计算策略
        dtype_mm: 矩阵乘法数据类型
    """

    num_classes: int | None = None
    patch_size: Sequence[int] = (16, 16)
    width: int = 768
    depth: int = 12
    mlp_dim: int | None = None  # Defaults to 4x input dim
    num_heads: int = 12
    posemb: str = "learn"  # Can also be "sincos2d"
    rep_size: int | bool = False
    dropout: float = 0.0
    pool_type: str = "gap"  # Can also be "map" or "tok"
    head_zeroinit: bool = True
    scan: bool = False
    # or "dots_with_no_batch_dims_saveable" for more speed (memory costly)
    remat_policy: str = "nothing_saveable"
    dtype_mm: str = "float32"

    @nn.compact
    def __call__(self, image, *, train=False):
        # 应用 ViT 模型。
        #
        # 参数:
        #     image: 输入图像
        #     train: 是否为训练模式
        #
        # 返回:
        #     (输出, 中间结果字典) 元组
        out = {}

        # Kevin edit: 在 float32 中进行 patch 提取和位置编码，更安全
        image = jnp.asarray(image, jnp.float32)

        # Patch 提取
        x = out["stem"] = nn.Conv(
            self.width,
            self.patch_size,
            strides=self.patch_size,
            padding="VALID",
            name="embedding",
            dtype=jnp.float32,
        )(image)

        n, h, w, c = x.shape
        x = jnp.reshape(x, [n, h * w, c])

        # 添加位置编码
        x = out["with_posemb"] = x + get_posemb(self, self.posemb, (h, w), c, "pos_embedding", jnp.float32)

        if self.pool_type == "tok":
            # 类别 token
            cls = self.param("cls", nn.initializers.zeros, (1, 1, c), x.dtype)
            x = jnp.concatenate([jnp.tile(cls, [n, 1, 1]), x], axis=1)

        n, _, c = x.shape  # n,l,d
        x = nn.Dropout(rate=self.dropout)(x, not train)

        # Kevin edit: 现在转换回 dtype_mm（可能是半精度）
        x = x.astype(self.dtype_mm)

        # Transformer 编码器
        x, out["encoder"] = Encoder(
            depth=self.depth,
            mlp_dim=self.mlp_dim,
            num_heads=self.num_heads,
            dropout=self.dropout,
            scan=self.scan,
            remat_policy=self.remat_policy,
            dtype_mm=self.dtype_mm,
            name="Transformer",
        )(x, deterministic=not train)
        encoded = out["encoded"] = x

        # 池化
        if self.pool_type == "map":
            x = out["head_input"] = MAPHead(
                num_heads=self.num_heads,
                mlp_dim=self.mlp_dim,
                dtype=self.dtype_mm,
            )(x)
        elif self.pool_type == "gap":
            # 全局平均池化
            x = out["head_input"] = jnp.mean(x, axis=1)
        elif self.pool_type == "0":
            x = out["head_input"] = x[:, 0]
        elif self.pool_type == "tok":
            x = out["head_input"] = x[:, 0]
            encoded = encoded[:, 1:]
        elif self.pool_type == "none":
            pass
        else:
            raise ValueError(f"Unknown pool type: '{self.pool_type}'")

        x_2d = jnp.reshape(encoded, [n, h, w, -1])

        if self.rep_size:
            rep_size = self.width if self.rep_size is True else self.rep_size
            hid = nn.Dense(rep_size, dtype=self.dtype_mm, name="pre_logits")
            # NOTE:
            # 注意：过去我们不在 pre_logits 中包含 tanh
            # 对于少样本，应该不重要，因为它反正会白化
            x_2d = nn.tanh(hid(x_2d))
            x = nn.tanh(hid(x))

        out["pre_logits_2d"] = x_2d
        out["pre_logits"] = x

        if self.num_classes:
            kw = {"kernel_init": nn.initializers.zeros} if self.head_zeroinit else {}
            head = nn.Dense(self.num_classes, dtype=self.dtype_mm, name="head", **kw)
            x_2d = out["logits_2d"] = head(x_2d)
            x = out["logits"] = head(x)

        return x, out


def Module(num_classes=None, *, variant=None, **kw):  # pylint: disable=invalid-name  # noqa: N802
    r"""工厂函数，因为 linen 真的不喜欢我在做的事情！

    参数:
        num_classes: 类别数
        variant: 模型变体（如 "B/32"）
        **kw: 额外参数

    返回:
        _Module 实例
    """
    return _Module(num_classes, **{**decode_variant(variant), **kw})


def decode_variant(variant):
    r"""将字符串如 "B" 或 "B/32" 转换为参数字典。

    参数:
        variant: 变体字符串

    返回:
        参数字典
    """
    if variant is None:
        return {}

    v, patch = variant, {}
    if "/" in variant:
        v, patch = variant.split("/")
        patch = {"patch_size": (int(patch), int(patch))}

    return {
        # pylint:disable=line-too-long
        # Reference: Table 2 of https://arxiv.org/abs/2106.04560.
        "width": {
            "mu": 32,
            "Ti": 192,
            "S": 384,
            "M": 512,
            "B": 768,
            "L": 1024,
            "So400m": 1152,
            "H": 1280,
            "g": 1408,
            "g-opt": 1536,
            "G": 1664,
            "G-opt": 1536,
            "e": 1792,
        }[v],
        "depth": {
            "mu": 1,
            "Ti": 12,
            "S": 12,
            "M": 12,
            "B": 12,
            "L": 24,
            "So400m": 27,
            "H": 32,
            "g": 40,
            "g-opt": 40,
            "G": 48,
            "G-opt": 48,
            "e": 56,
        }[v],
        "mlp_dim": {
            "mu": 128,
            "Ti": 768,
            "S": 1536,
            "M": 2048,
            "B": 3072,
            "L": 4096,
            "So400m": 4304,
            "H": 5120,
            "g": 6144,
            "g-opt": 6144,
            "G": 8192,
            "G-opt": 8192,
            "e": 15360,
        }[v],
        "num_heads": {
            "mu": 2,
            "Ti": 3,
            "S": 6,
            "M": 8,
            "B": 12,
            "L": 16,
            "So400m": 16,
            "H": 16,
            "g": 16,
            "g-opt": 16,
            "G": 16,
            "G-opt": 16,
            "e": 16,
        }[v],
        # pylint:enable=line-too-long
        **patch,
    }
