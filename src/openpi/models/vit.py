# Copyright 2024 Google LLC.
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
# Vision Transformer (ViT) 实现。
#
# 本模块改编自 https://github.com/google-research/vision_transformer/blob/main/vit_jax/models_vit.py
#
# Vision Transformer 是一种将 Transformer 架构应用于图像分类任务的模型。
# 它将图像分割成固定大小的 patches，然后将这些 patches 作为序列输入到 Transformer 编码器中。
#
# 主要组件：
# - IdentityLayer: 恒等层
# - AddPositionEmbs: 添加位置嵌入
# - MlpBlock: MLP 块
# - Encoder1DBlock: Transformer 编码器块
# - Encoder: Transformer 编码器
# - VisionTransformer: 完整的 ViT 模型
"""ViT implementation adapted from https://github.com/google-research/vision_transformer/blob/main/vit_jax/models_vit.py."""

from collections.abc import Callable
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp

from openpi.models import resnet as models_resnet

# 类型别名
Array = Any
PRNGKey = Any
Shape = tuple[int]
Dtype = Any


class IdentityLayer(nn.Module):
    r"""恒等层，方便给数组命名。
    """

    @nn.compact
    def __call__(self, x):
        # 返回输入不变。
        #
        # Args:
        #
        # Returns:
        return x


class AddPositionEmbs(nn.Module):
    r"""添加可学习的位置嵌入到输入。

    属性:
      posemb_init: 位置嵌入初始化函数。
      param_dtype: 参数数据类型。
    """

    posemb_init: Callable[[PRNGKey, Shape, Dtype], Array]
    param_dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(self, inputs):
        r"""应用 AddPositionEmbs 模块。

        参数:
          inputs: 层输入，形状 (batch_size, seq_len, emb_dim)。

        返回:
          输出张量，形状 (batch_size, seq_len, emb_dim)。
        """
        # inputs.shape is (batch_size, seq_len, emb_dim).
        assert inputs.ndim == 3, f"Number of dimensions should be 3, but it is: {inputs.ndim}"
        pos_emb_shape = (1, inputs.shape[1], inputs.shape[2])
        pe = self.param("pos_embedding", self.posemb_init, pos_emb_shape, self.param_dtype)
        return inputs + pe


class MlpBlock(nn.Module):
    r"""Transformer MLP / 前馈块。

    属性:
      mlp_dim: MLP 隐藏层维度。
      dtype: 计算的数据类型（默认：float32）。
      param_dtype: 参数的数据类型。
      out_dim: 输出维度（如果为 None 则使用输入维度）。
      dropout_rate: Dropout 率。
      kernel_init: 核初始化函数。
      bias_init: 偏置初始化函数。
    """

    mlp_dim: int
    dtype: Dtype = jnp.float32
    param_dtype: Dtype = jnp.float32
    out_dim: int | None = None
    dropout_rate: float = 0.1
    kernel_init: Callable[[PRNGKey, Shape, Dtype], Array] = nn.initializers.xavier_uniform()
    bias_init: Callable[[PRNGKey, Shape, Dtype], Array] = nn.initializers.normal(stddev=1e-6)

    @nn.compact
    def __call__(self, inputs, *, deterministic):
        r"""应用 Transformer MlpBlock 模块。

        参数:
          inputs: 层输入。
          deterministic: 设置为 True 时不应用 dropout。

        返回:
          输出张量。
        """
        actual_out_dim = inputs.shape[-1] if self.out_dim is None else self.out_dim
        x = nn.Dense(
            features=self.mlp_dim,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
            bias_init=self.bias_init,
        )(  # pytype: disable=wrong-arg-types
            inputs
        )
        x = nn.gelu(x)
        x = nn.Dropout(rate=self.dropout_rate)(x, deterministic=deterministic)
        output = nn.Dense(
            features=actual_out_dim,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
            bias_init=self.bias_init,
        )(  # pytype: disable=wrong-arg-types
            x
        )
        return nn.Dropout(rate=self.dropout_rate)(output, deterministic=deterministic)


class Encoder1DBlock(nn.Module):
    r"""Transformer 编码器层。

    属性:
      mlp_dim: 注意力块顶部 MLP 的维度。
      dtype: 计算的数据类型（默认：float32）。
      dropout_rate: Dropout 率。
      attention_dropout_rate: 注意力头的 dropout。
      num_heads: nn.MultiHeadDotProductAttention 中的头数。
    """

    mlp_dim: int
    num_heads: int
    dtype: Dtype = jnp.float32
    dropout_rate: float = 0.1
    attention_dropout_rate: float = 0.1

    @nn.compact
    def __call__(self, inputs, deterministic):
        r"""应用 Encoder1DBlock 模块。

        参数:
          inputs: 层输入。
          deterministic: 设置为 True 时不应用 dropout。

        返回:
          Transformer 编码器块后的输出。
        """

        # 注意力块。
        assert inputs.ndim == 3, f"Expected (batch, seq, hidden) got {inputs.shape}"
        x = nn.LayerNorm(dtype=self.dtype)(inputs)
        x = nn.MultiHeadDotProductAttention(
            dtype=self.dtype,
            kernel_init=nn.initializers.xavier_uniform(),
            broadcast_dropout=False,
            deterministic=deterministic,
            dropout_rate=self.attention_dropout_rate,
            num_heads=self.num_heads,
            # 为什么默认不是 True？？？
            force_fp32_for_softmax=True,
        )(x, x)
        x = nn.Dropout(rate=self.dropout_rate)(x, deterministic=deterministic)
        x = x + inputs

        # MLP 块。
        y = nn.LayerNorm(dtype=self.dtype)(x)
        y = MlpBlock(mlp_dim=self.mlp_dim, dtype=self.dtype, dropout_rate=self.dropout_rate)(
            y, deterministic=deterministic
        )

        return x + y, None


class Encoder(nn.Module):
    r"""Transformer 模型编码器（用于序列到序列转换）。

    属性:
      num_layers: 层数。
      mlp_dim: 注意力块顶部 MLP 的维度。
      num_heads: nn.MultiHeadDotProductAttention 中的头数。
      dropout_rate: Dropout 率。
      attention_dropout_rate: 自注意力中的 dropout 率。
    """

    dtype: jax.typing.DTypeLike
    num_layers: int
    mlp_dim: int
    num_heads: int
    dropout_rate: float = 0.1
    attention_dropout_rate: float = 0.1
    add_position_embedding: bool = True

    @nn.compact
    def __call__(self, x, *, train):
        r"""在输入上应用 Transformer 模型。

        参数:
          x: 层输入。
          train: 训练时设置为 `True`。

        返回:
          Transformer 编码器的输出。
        """
        assert x.ndim == 3  # (batch, len, emb)

        if self.add_position_embedding:
            # 添加位置嵌入
            x = AddPositionEmbs(
                posemb_init=nn.initializers.normal(stddev=0.02),  # from BERT.
                name="posembed_input",
            )(x)
            x = nn.Dropout(rate=self.dropout_rate)(x, deterministic=not train)

        x = x.astype(self.dtype)
        # 输入编码器
        block = nn.remat(Encoder1DBlock, prevent_cse=False, static_argnums=(2,))
        x, _ = nn.scan(
            block,
            variable_axes={"params": 0},
            split_rngs={"params": True, "dropout": True},
            in_axes=nn.broadcast,
            length=self.num_layers,
        )(
            name="encoderblock",
            mlp_dim=self.mlp_dim,
            dropout_rate=self.dropout_rate,
            attention_dropout_rate=self.attention_dropout_rate,
            dtype=self.dtype,
            num_heads=self.num_heads,
        )(x, not train)
        return nn.LayerNorm(name="encoder_norm", dtype=self.dtype)(x)


class VisionTransformer(nn.Module):
    r"""Vision Transformer 模型。

    属性:
      dtype: 计算的数据类型。
      num_classes: 类别数。
      patches: Patch 配置。
      transformer: Transformer 配置。
      hidden_size: 隐藏层大小。
      resnet: 可选的 ResNet 根配置。
      representation_size: 表示层大小。
      classifier: 分类器类型（"token" 或 "gap"）。
      head_bias_init: 头部偏置初始化值。
      encoder: 编码器类。
      model_name: 模型名称。
    """

    dtype: jax.typing.DTypeLike
    num_classes: int
    patches: Any
    transformer: Any
    hidden_size: int
    resnet: Any | None = None
    representation_size: int | None = None
    classifier: str = "token"
    head_bias_init: float = 0.0
    encoder: type[nn.Module] = Encoder
    model_name: str | None = None

    @nn.compact
    def __call__(self, inputs, *, train):
        # 应用 Vision Transformer。
        #
        # 参数:
        #   inputs: 输入图像。
        #   train: 训练时设置为 `True`。
        #
        # 返回:
        #   输出 logits。
        x = inputs
        # （可能部分的）ResNet 根。
        if self.resnet is not None:
            width = int(64 * self.resnet.width_factor)

            # 根块。
            x = models_resnet.StdConv(
                features=width, kernel_size=(7, 7), strides=(2, 2), use_bias=False, name="conv_root"
            )(x)
            x = nn.GroupNorm(name="gn_root")(x)
            x = nn.relu(x)
            x = nn.max_pool(x, window_shape=(3, 3), strides=(2, 2), padding="SAME")

            # ResNet 阶段。
            if self.resnet.num_layers:
                x = models_resnet.ResNetStage(
                    block_size=self.resnet.num_layers[0], nout=width, first_stride=(1, 1), name="block1"
                )(x)
                for i, block_size in enumerate(self.resnet.num_layers[1:], 1):
                    x = models_resnet.ResNetStage(
                        block_size=block_size, nout=width * 2**i, first_stride=(2, 2), name=f"block{i + 1}"
                    )(x)

        n, h, w, c = x.shape

        # 我们可以将 s2d+emb 合并为单个卷积；它们是相同的。
        x = nn.Conv(
            features=self.hidden_size,
            kernel_size=self.patches.size,
            strides=self.patches.size,
            padding="VALID",
            name="embedding",
        )(x)

        # Here, x is a grid of embeddings.

        # 这里，x 是嵌入的网格。
        # （可能部分的）Transformer。
        if self.transformer is not None:
            n, h, w, c = x.shape
            x = jnp.reshape(x, [n, h * w, c])

            # 如果我们想添加类别 token，在这里添加。
            if self.classifier in ["token", "token_unpooled"]:
                cls = self.param("cls", nn.initializers.zeros, (1, 1, c))
                cls = jnp.tile(cls, [n, 1, 1])
                x = jnp.concatenate([cls, x], axis=1)

            x = self.encoder(name="Transformer", **self.transformer, dtype=self.dtype)(x, train=train)

        if self.classifier == "token":
            x = x[:, 0]
        elif self.classifier == "gap":
            # (1,) 或 (1,2)
            x = jnp.mean(x, axis=list(range(1, x.ndim - 1)))
        elif self.classifier in ["unpooled", "token_unpooled"]:
            pass
        else:
            raise ValueError(f"Invalid classifier={self.classifier}")

        if self.representation_size is not None:
            x = nn.Dense(features=self.representation_size, name="pre_logits")(x)
            x = nn.tanh(x)
        else:
            x = IdentityLayer(name="pre_logits")(x)

        if self.num_classes:
            x = nn.Dense(
                features=self.num_classes,
                name="head",
                kernel_init=nn.initializers.zeros,
                bias_init=nn.initializers.constant(self.head_bias_init),
            )(x)
        return x
