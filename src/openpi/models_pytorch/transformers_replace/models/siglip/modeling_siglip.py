# coding=utf-8
# Copyright 2024 Google AI and The HuggingFace Team. All rights reserved.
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
# PyTorch SigLIP 模型模块
#
# 本模块实现了 SigLIP (Sigmoid Loss for Language Image Pre-Training) 模型的 PyTorch 版本。
#
# SigLIP 是一种视觉-语言预训练模型，与 CLIP 类似，但使用 sigmoid 损失函数
# 而不是对比损失函数，提供更好的训练稳定性和性能。
#
# 模型架构：
# 1. Vision Model (SiglipVisionModel): 基于 Vision Transformer 的图像编码器
#    - Patch Embedding: 将图像分割为 patches 并嵌入
#    - Transformer Encoder: 处理 patch 嵌入
#    - Multi-head Attention Pooling: 聚合特征
#
# 2. Text Model (SiglipTextModel): 基于 Transformer 的文本编码器
#    - Token Embedding: 文本 token 嵌入
#    - Transformer Encoder: 处理 token 嵌入
#    - Pooling: 提取句子表示
#
# 3. SiglipModel: 组合视觉和文本模型，计算图像-文本相似度
#
# 主要特点：
# - 使用 sigmoid 损失进行训练（而非对比损失）
# - 支持可学习的温度参数 (logit_scale) 和偏置 (logit_bias)
# - 支持多种注意力后端（Flash Attention 2, SDPA, Flex Attention）
# - 支持图像分类（SiglipForImageClassification）
#
# 示例用法：
#     >>> from transformers import SiglipModel, SiglipProcessor
#     >>> model = SiglipModel.from_pretrained("google/siglip-base-patch16-224")
#     >>> processor = SiglipProcessor.from_pretrained("google/siglip-base-patch16-224")
#     >>>
#     >>> # 计算图像-文本相似度
#     >>> inputs = processor(text=["a photo of a cat"], images=image, return_tensors="pt")
#     >>> outputs = model(**inputs)
#     >>> logits_per_image = outputs.logits_per_image
# coding=utf-8
# Copyright 2024 Google AI and The HuggingFace Team. All rights reserved.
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
"""PyTorch Siglip model."""

import math
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Optional, Union

import numpy as np
import torch
import torch.utils.checkpoint
from torch import nn
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss
from torch.nn.init import _calculate_fan_in_and_fan_out

from ...activations import ACT2FN
from ...modeling_attn_mask_utils import _prepare_4d_attention_mask
from ...modeling_layers import GradientCheckpointingLayer
from ...modeling_outputs import BaseModelOutput, BaseModelOutputWithPooling, ImageClassifierOutput
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from ...utils import ModelOutput, auto_docstring, can_return_tuple, logging, torch_int
from .configuration_siglip import SiglipConfig, SiglipTextConfig, SiglipVisionConfig


logger = logging.get_logger(__name__)


def _trunc_normal_(tensor, mean, std, a, b):
    # Method based on https://people.sc.fsu.edu/~jburkardt/presentations/truncated_normal.pdf
    # Method based on https://people.sc.fsu.edu/~jburkardt/presentations/truncated_normal.pdf
    # 截断正态分布初始化。
    #
    # 从 PyTorch 官方主分支复制，直到它在几个官方版本中可用 - RW
    # 方法基于 https://people.sc.fsu.edu/~jburkardt/presentations/truncated_normal.pdf
    def norm_cdf(x):
        # 计算标准正态累积分布函数
        return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        warnings.warn(
            "mean is more than 2 std from [a, b] in nn.init.trunc_normal_. "
            "The distribution of values may be incorrect.",
            stacklevel=2,
        )

    # 值是通过使用截断均匀分布生成的，
    # 然后使用正态分布的逆 CDF。
    # 获取上下 cdf 值
    l = norm_cdf((a - mean) / std)
    u = norm_cdf((b - mean) / std)

    # [2l-1, 2u-1].
    # [2l-1, 2u-1].
    # 用 [l, u] 中的值均匀填充张量，然后平移到
    tensor.uniform_(2 * l - 1, 2 * u - 1)

    # 使用正态分布的逆 cdf 变换获得截断
    # 标准正态
    tensor.erfinv_()

    # 变换到正确的均值和标准差
    tensor.mul_(std * math.sqrt(2.0))
    tensor.add_(mean)

    # 裁剪以确保它在正确范围内
    tensor.clamp_(min=a, max=b)


def trunc_normal_tf_(
    tensor: torch.Tensor, mean: float = 0.0, std: float = 1.0, a: float = -2.0, b: float = 2.0
) -> torch.Tensor:
    r"""用从截断正态分布中抽取的值填充输入张量。

    值实际上是从正态分布 :math:`\mathcal{N}(      ext{mean},      ext{std}^2)`
    中抽取的，范围 :math:`[a, b]` 外的值会重新抽取直到在范围内。
    用于生成随机值的方法在 :math:`a \leq   ext{mean} \leq b` 时效果最好。

    注意：这个 'tf' 变体的行为更接近 Tensorflow / JAX 实现，其中
    边界 [a, b] 在使用 mean=0, std=1.0 采样正态分布时应用，
    结果随后由 mean 和 std 参数缩放和平移。

    参数:
        tensor: n维 `torch.Tensor`
        mean: 正态分布的均值
        std: 正态分布的标准差
        a: 最小截止值
        b: 最大截止值
    """
    with torch.no_grad():
        _trunc_normal_(tensor, 0, 1.0, a, b)
        tensor.mul_(std).add_(mean)


def variance_scaling_(tensor, scale=1.0, mode="fan_in", distribution="normal"):
    # 方差缩放初始化。
    #
    # 根据模式（fan_in, fan_out, fan_avg）计算方差，
    # 并使用指定的分布初始化张量。
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    if mode == "fan_in":
        denom = fan_in
    elif mode == "fan_out":
        denom = fan_out
    elif mode == "fan_avg":
        denom = (fan_in + fan_out) / 2

    variance = scale / denom

    if distribution == "truncated_normal":
        # 常数是截断到 (-2, 2) 的标准正态的标准差
        trunc_normal_tf_(tensor, std=math.sqrt(variance) / 0.87962566103423978)
    elif distribution == "normal":
        with torch.no_grad():
            tensor.normal_(std=math.sqrt(variance))
    elif distribution == "uniform":
        bound = math.sqrt(3 * variance)
        with torch.no_grad():
            tensor.uniform_(-bound, bound)
    else:
        raise ValueError(f"invalid distribution {distribution}")


def lecun_normal_(tensor):
    # LeCun 正态初始化。
    #
    # 使用 fan_in 模式和截断正态分布的方差缩放初始化。
    variance_scaling_(tensor, mode="fan_in", distribution="truncated_normal")


def default_flax_embed_init(tensor):
    # 默认的 Flax 嵌入初始化。
    #
    # 使用 fan_in 模式和正态分布的方差缩放初始化。
    variance_scaling_(tensor, mode="fan_in", distribution="normal")


# 视觉模型输出的基类，还包含最后一层隐藏状态池化的图像嵌入。
@dataclass
@auto_docstring(
    custom_intro="""
    Base class for vision model's outputs that also contains image embeddings of the pooling of the last hidden states.
    """
)
# 从 transformers.models.clip.modeling_clip.CLIPVisionModelOutput 复制，CLIP->Siglip
class SiglipVisionModelOutput(ModelOutput):
    r"""
    image_embeds (`torch.FloatTensor` of shape `(batch_size, output_dim)` *optional* returned when model is initialized with `with_projection=True`):
        通过将投影层应用于 pooler_output 获得的图像嵌入。
    """

    image_embeds: Optional[torch.FloatTensor] = None
    last_hidden_state: Optional[torch.FloatTensor] = None
    hidden_states: Optional[tuple[torch.FloatTensor, ...]] = None
    attentions: Optional[tuple[torch.FloatTensor, ...]] = None


# 文本模型输出的基类，还包含最后一层隐藏状态的池化。
@dataclass
@auto_docstring(
    custom_intro="""
    Base class for text model's outputs that also contains a pooling of the last hidden states.
    """
)
# 从 transformers.models.clip.modeling_clip.CLIPTextModelOutput 复制，CLIP->Siglip
class SiglipTextModelOutput(ModelOutput):
    r"""
    text_embeds (`torch.FloatTensor` of shape `(batch_size, output_dim)` *optional* returned when model is initialized with `with_projection=True`):
        通过将投影层应用于 pooler_output 获得的文本嵌入。
    """

    text_embeds: Optional[torch.FloatTensor] = None
    last_hidden_state: Optional[torch.FloatTensor] = None
    hidden_states: Optional[tuple[torch.FloatTensor, ...]] = None
    attentions: Optional[tuple[torch.FloatTensor, ...]] = None


@dataclass
@auto_docstring
# 从 transformers.models.clip.modeling_clip.CLIPOutput 复制，CLIP->Siglip
class SiglipOutput(ModelOutput):
    r"""
    loss (`torch.FloatTensor` of shape `(1,)`, *optional*, returned when `return_loss` is `True`):
        图像-文本相似度的对比损失。
    logits_per_image (`torch.FloatTensor` of shape `(image_batch_size, text_batch_size)`):
        `image_embeds` 和 `text_embeds` 之间的缩放点积分数。这表示图像-文本
        相似度分数。
    logits_per_text (`torch.FloatTensor` of shape `(text_batch_size, image_batch_size)`):
        `text_embeds` 和 `image_embeds` 之间的缩放点积分数。这表示文本-图像
        相似度分数。
    text_embeds (`torch.FloatTensor` of shape `(batch_size, output_dim`):
        通过将投影层应用于 [`SiglipTextModel`] 的池化输出获得的文本嵌入。
    image_embeds (`torch.FloatTensor` of shape `(batch_size, output_dim`):
        通过将投影层应用于 [`SiglipVisionModel`] 的池化输出获得的图像嵌入。
    text_model_output (`BaseModelOutputWithPooling`):
        [`SiglipTextModel`] 的输出。
    vision_model_output (`BaseModelOutputWithPooling`):
        [`SiglipVisionModel`] 的输出。
    """

    loss: Optional[torch.FloatTensor] = None
    logits_per_image: Optional[torch.FloatTensor] = None
    logits_per_text: Optional[torch.FloatTensor] = None
    text_embeds: Optional[torch.FloatTensor] = None
    image_embeds: Optional[torch.FloatTensor] = None
    text_model_output: BaseModelOutputWithPooling = None
    vision_model_output: BaseModelOutputWithPooling = None

    def to_tuple(self) -> tuple[Any]:
        # 把 ModelOutput 转成元组；嵌套的文本/视觉输出也调用各自的 to_tuple，保留当前键的顺序。
        return tuple(
            self[k] if k not in ["text_model_output", "vision_model_output"] else getattr(self, k).to_tuple()
            for k in self.keys()
        )


class SiglipVisionEmbeddings(nn.Module):
    # SigLIP 视觉嵌入层。
    #
    # 将输入图像转换为 patch 嵌入，并添加位置嵌入。
    #
    # 处理流程：
    # 1. Patch Embedding: 使用 Conv2d 将图像分割为 patches 并投影
    # 2. Position Embedding: 为每个 patch 添加可学习的位置嵌入
    #
    # 属性:
    #     patch_embedding: Patch 嵌入卷积层
    #     position_embedding: 位置嵌入层
    #     position_ids: 位置 IDs 缓冲区
    #
    # 示例:
    #     >>> embeddings = SiglipVisionEmbeddings(config)
    #     >>> embeddings_output = embeddings(pixel_values)
    def __init__(self, config: SiglipVisionConfig):
        # 初始化 SiglipVisionEmbeddings。
        #
        # 参数:
        #     config: SiglipVisionConfig 配置对象
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.image_size = config.image_size
        self.patch_size = config.patch_size

        self.patch_embedding = nn.Conv2d(
            in_channels=config.num_channels,
            out_channels=self.embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            padding="valid",
        )

        self.num_patches = (self.image_size // self.patch_size) ** 2
        self.num_positions = self.num_patches
        self.position_embedding = nn.Embedding(self.num_positions, self.embed_dim)
        self.register_buffer("position_ids", torch.arange(self.num_positions).expand((1, -1)), persistent=False)

    def interpolate_pos_encoding(self, embeddings: torch.Tensor, height: int, width: int) -> torch.Tensor:
        r"""
        此方法允许对预训练的位置编码进行插值，以便能够在更高分辨率
        图像上使用模型。此方法还适用于支持 torch.jit 追踪且没有类别嵌入。

        改编自：
        - https://github.com/facebookresearch/dino/blob/de9ee3df6cf39fac952ab558447af1fa1365362a/vision_transformer.py#L174-L194, and
        - https://github.com/facebookresearch/dinov2/blob/e1277af2ba9496fbadf7aec6eba56e8d882d1e35/dinov2/models/vision_transformer.py#L179-L211
        """

        num_patches = embeddings.shape[1]
        num_positions = self.position_embedding.weight.shape[0]

        # 追踪时始终插值以确保导出的模型适用于动态输入形状
        if not torch.jit.is_tracing() and num_patches == num_positions and height == width:
            return self.position_embedding(self.position_ids)

        patch_pos_embed = self.position_embedding.weight.unsqueeze(0)

        dim = embeddings.shape[-1]

        new_height = height // self.patch_size
        new_width = width // self.patch_size

        sqrt_num_positions = torch_int(num_positions**0.5)
        patch_pos_embed = patch_pos_embed.reshape(1, sqrt_num_positions, sqrt_num_positions, dim)
        patch_pos_embed = patch_pos_embed.permute(0, 3, 1, 2)

        patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed,
            size=(new_height, new_width),
            mode="bicubic",
            align_corners=False,
        )

        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        return patch_pos_embed

    def forward(self, pixel_values: torch.FloatTensor, interpolate_pos_encoding=False) -> torch.Tensor:
        # 前向传播。
        #
        # 参数:
        #     pixel_values: 输入图像像素值，形状为 (batch, channels, height, width)
        #     interpolate_pos_encoding: 是否对位置编码进行插值
        #
        # 返回:
        #     Patch 嵌入与位置编码的和，形状为 (batch, num_patches, embed_dim)
        _, _, height, width = pixel_values.shape
        target_dtype = self.patch_embedding.weight.dtype
        patch_embeds = self.patch_embedding(pixel_values.to(dtype=target_dtype))  # shape = [*, width, grid, grid]
        embeddings = patch_embeds.flatten(2).transpose(1, 2)

        if interpolate_pos_encoding:
            embeddings = embeddings + self.interpolate_pos_encoding(embeddings, height, width)
        else:
            embeddings = embeddings + self.position_embedding(self.position_ids)
        return embeddings


# 从 transformers.models.clip.modeling_clip.CLIPTextEmbeddings 复制，CLIP->Siglip
class SiglipTextEmbeddings(nn.Module):
    # SigLIP 文本嵌入层。
    #
    # 将输入文本 token 转换为嵌入，并添加位置嵌入。
    #
    # 属性:
    #     token_embedding: Token 嵌入层
    #     position_embedding: 位置嵌入层
    #     position_ids: 位置 IDs 缓冲区
    def __init__(self, config: SiglipTextConfig):
        # 初始化 SiglipTextEmbeddings。
        #
        # 参数:
        #     config: SiglipTextConfig 配置对象
        super().__init__()
        embed_dim = config.hidden_size

        self.token_embedding = nn.Embedding(config.vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(config.max_position_embeddings, embed_dim)

        # position_ids (1, len position emb) 在内存中是连续的，序列化时导出
        self.register_buffer(
            "position_ids", torch.arange(config.max_position_embeddings).expand((1, -1)), persistent=False
        )

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
    ) -> torch.Tensor:
        # 前向传播。
        #
        # 参数:
        #     input_ids: 输入 token IDs
        #     position_ids: 位置 IDs
        #     inputs_embeds: 输入嵌入（替代 input_ids）
        #
        # 返回:
        #     Token 嵌入与位置编码的和
        seq_length = input_ids.shape[-1] if input_ids is not None else inputs_embeds.shape[-2]
        max_position_embedding = self.position_embedding.weight.shape[0]

        if seq_length > max_position_embedding:
            raise ValueError(
                f"Sequence length must be less than max_position_embeddings (got `sequence length`: "
                f"{seq_length} and max_position_embeddings: {max_position_embedding}"
            )

        if position_ids is None:
            position_ids = self.position_ids[:, :seq_length]

        if inputs_embeds is None:
            inputs_embeds = self.token_embedding(input_ids)

        position_embeddings = self.position_embedding(position_ids)
        embeddings = inputs_embeds + position_embeddings

        return embeddings


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    # 标准的 eager 注意力计算。
    #
    # 计算流程：
    # 1. 计算注意力分数: Q @ K^T * scaling
    # 2. 应用注意力掩码
    # 3. Softmax 归一化
    # 4. Dropout
    # 5. 加权求和: softmax(QK^T) @ V
    #
    # 参数:
    #     module: 注意力模块
    #     query: 查询张量
    #     key: 键张量
    #     value: 值张量
    #     attention_mask: 注意力掩码
    #     scaling: 缩放因子
    #     dropout: dropout 概率
    #
    # 返回:
    #     tuple: (attn_output, attn_weights)
    attn_weights = torch.matmul(query, key.transpose(-1, -2)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)

    attn_output = torch.matmul(attn_weights, value)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights


class SiglipAttention(nn.Module):
    r"""多头注意力机制，来自论文 "Attention Is All You Need"。

    属性:
        num_heads: 注意力头数
        head_dim: 每个头的维度
        scale: 注意力分数缩放因子
        dropout: dropout 概率

    示例:
        >>> attn = SiglipAttention(config)
        >>> output, weights = attn(hidden_states, attention_mask)
    """

    def __init__(self, config):
        # 初始化 SiglipAttention。
        #
        # 参数:
        #     config: 配置对象
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        if self.head_dim * self.num_heads != self.embed_dim:
            raise ValueError(
                f"embed_dim must be divisible by num_heads (got `embed_dim`: {self.embed_dim} and `num_heads`:"
                f" {self.num_heads})."
            )
        self.scale = self.head_dim**-0.5
        self.dropout = config.attention_dropout
        self.is_causal = False

        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        r"""输入形状: Batch x Time x Channel
        """

        batch_size, seq_length, embed_dim = hidden_states.shape

        queries = self.q_proj(hidden_states)
        keys = self.k_proj(hidden_states)
        values = self.v_proj(hidden_states)

        queries = queries.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        keys = keys.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        values = values.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            if self.config._attn_implementation == "sdpa" and output_attentions:
                logger.warning_once(
                    "`torch.nn.functional.scaled_dot_product_attention` does not support `output_attentions=True`. Falling back to "
                    'eager attention. This warning can be removed using the argument `attn_implementation="eager"` when loading the model.'
                )
            else:
                attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        attn_output, attn_weights = attention_interface(
            self,
            queries,
            keys,
            values,
            attention_mask,
            is_causal=self.is_causal,
            scaling=self.scale,
            dropout=0.0 if not self.training else self.dropout,
        )

        attn_output = attn_output.reshape(batch_size, seq_length, embed_dim).contiguous()
        attn_output = self.out_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights


# 从 transformers.models.clip.modeling_clip.CLIPMLP 复制，CLIP->Siglip
class SiglipMLP(nn.Module):
    # SigLIP MLP 层。
    #
    # 使用门控激活函数（通常是 GELU）的前馈网络。
    #
    # 架构:
    #     hidden = activation(fc1(x)) * fc1_gate(x) [近似]
    #     output = fc2(hidden)
    #
    # 实际上 SigLIP 使用：fc2(activation(fc1(x)))
    def __init__(self, config):
        # 初始化 SiglipMLP。
        #
        # 参数:
        #     config: 配置对象
        super().__init__()
        self.config = config
        self.activation_fn = ACT2FN[config.hidden_act]
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # 前向传播。
        #
        # 参数:
        #     hidden_states: 隐藏状态
        #
        # 返回:
        #     MLP 输出
        hidden_states = self.fc1(hidden_states)
        hidden_states = self.activation_fn(hidden_states)
        hidden_states = self.fc2(hidden_states)
        return hidden_states


class SiglipEncoderLayer(GradientCheckpointingLayer):
    # SigLIP 编码器层。
    #
    # 每个编码器层包含：
    # 1. 层归一化 1
    # 2. 自注意力
    # 3. 残差连接
    # 4. 层归一化 2
    # 5. MLP
    # 6. 残差连接
    #
    # 继承 GradientCheckpointingLayer 以支持梯度检查点。
    def __init__(self, config: Union[SiglipVisionConfig, SiglipTextConfig]):
        # 初始化 SiglipEncoderLayer。
        #
        # 参数:
        #     config: SiglipVisionConfig 或 SiglipTextConfig 配置对象
        super().__init__()
        self.embed_dim = config.hidden_size
        self.layer_norm1 = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_eps)
        self.self_attn = SiglipAttention(config)
        self.layer_norm2 = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_eps)
        self.mlp = SiglipMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        output_attentions: Optional[bool] = False,
    ) -> tuple[torch.FloatTensor]:
        r"""
        前向传播。

        参数:
        Args:
            hidden_states (`torch.FloatTensor`):
                层输入，形状为 `(batch, seq_len, embed_dim)`
            attention_mask (`torch.FloatTensor`):
                注意力掩码，形状为 `(batch, 1, q_len, k_v_seq_len)`，
                填充元素由非常大的负值指示
            output_attentions (`bool`, *optional*, defaults to `False`):
                是否返回所有注意力层的注意力张量

        Returns:
        返回:
            元组，包含隐藏状态和可选的注意力权重
        """
        residual = hidden_states

        hidden_states = self.layer_norm1(hidden_states)
        hidden_states, attn_weights = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.layer_norm2(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (attn_weights,)

        return outputs


@auto_docstring
class SiglipPreTrainedModel(PreTrainedModel):
    # SigLIP 预训练模型的抽象基类。
    #
    # 提供权重初始化和其他共享功能。
    #
    # 支持的功能：
    # - 梯度检查点
    config_class = SiglipConfig
    base_model_prefix = "siglip"
    supports_gradient_checkpointing = True

    _no_split_modules = [
        "SiglipTextEmbeddings",
        "SiglipEncoderLayer",
        "SiglipVisionEmbeddings",
        "SiglipEncoderLayer",
        "SiglipMultiheadAttentionPoolingHead",
    ]
    _supports_flash_attn_2 = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _supports_attention_backend = True

    def _init_weights(self, module):
        r"""初始化权重
        """
        if isinstance(module, SiglipVisionEmbeddings):
            width = (
                self.config.vision_config.hidden_size
                if isinstance(self.config, SiglipConfig)
                else self.config.hidden_size
            )
            nn.init.normal_(module.position_embedding.weight, std=1 / np.sqrt(width))
        elif isinstance(module, nn.Embedding):
            default_flax_embed_init(module.weight)
        elif isinstance(module, SiglipAttention):
            nn.init.xavier_uniform_(module.q_proj.weight)
            nn.init.xavier_uniform_(module.k_proj.weight)
            nn.init.xavier_uniform_(module.v_proj.weight)
            nn.init.xavier_uniform_(module.out_proj.weight)
            nn.init.zeros_(module.q_proj.bias)
            nn.init.zeros_(module.k_proj.bias)
            nn.init.zeros_(module.v_proj.bias)
            nn.init.zeros_(module.out_proj.bias)
        elif isinstance(module, SiglipMLP):
            nn.init.xavier_uniform_(module.fc1.weight)
            nn.init.xavier_uniform_(module.fc2.weight)
            nn.init.normal_(module.fc1.bias, std=1e-6)
            nn.init.normal_(module.fc2.bias, std=1e-6)
        elif isinstance(module, SiglipMultiheadAttentionPoolingHead):
            nn.init.xavier_uniform_(module.probe.data)
            nn.init.xavier_uniform_(module.attention.in_proj_weight.data)
            nn.init.zeros_(module.attention.in_proj_bias.data)
        elif isinstance(module, SiglipModel):
            logit_scale_init = torch.log(torch.tensor(1.0))
            module.logit_scale.data.fill_(logit_scale_init)
            module.logit_bias.data.zero_()
        elif isinstance(module, SiglipForImageClassification):
            nn.init.normal_(
                module.classifier.weight,
                std=self.config.vision_config.hidden_size**-0.5 * self.config.initializer_factor,
            )
        elif isinstance(module, (nn.Linear, nn.Conv2d)):
            lecun_normal_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)


# 从 transformers.models.altclip.modeling_altclip.AltCLIPEncoder 复制，AltCLIP->Siglip
class SiglipEncoder(nn.Module):
    r"""
    Transformer 编码器，由 `config.num_hidden_layers` 个自注意力层组成。
    每个层是一个 [`SiglipEncoderLayer`]。

    参数:
    """

    def __init__(self, config: SiglipConfig):
        # 初始化 SiglipEncoder。
        #
        # 参数:
        #     config: SiglipConfig 配置对象
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList([SiglipEncoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.gradient_checkpointing = False

    # 忽略复制
    @can_return_tuple
    def forward(
        self,
        inputs_embeds,
        attention_mask: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
    ) -> BaseModelOutput:
        r"""
        参数:
            inputs_embeds (`torch.FloatTensor` of shape `(batch_size, sequence_length, hidden_size)`):
                可选地，您可以选择直接传递嵌入表示，而不是传递 `input_ids`。
                如果您想要更多控制如何将 `input_ids` 索引转换为相关向量，
                而不是使用模型的内部嵌入查找矩阵，这很有用。
            attention_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
                用于避免在填充 token 索引上执行注意力的掩码。掩码值选择在 `[0, 1]` 中：

                - 1 表示 **未掩码** 的 token，
                - 0 表示 **掩码** 的 token。

                [什么是注意力掩码？](../glossary#attention-mask)
            output_attentions (`bool`, *optional*):
                是否返回所有注意力层的注意力张量。有关更多详细信息，请参阅返回张量下的 `attentions`。
            output_hidden_states (`bool`, *optional*):
                是否返回所有层的隐藏状态。有关更多详细信息，请参阅返回张量下的 `hidden_states`。
            return_dict (`bool`, *optional*):
                是否返回 [`~utils.ModelOutput`] 而不是普通元组。
        """
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )

        encoder_states = () if output_hidden_states else None
        all_attentions = () if output_attentions else None

        hidden_states = inputs_embeds
        for encoder_layer in self.layers:
            if output_hidden_states:
                encoder_states = encoder_states + (hidden_states,)

            layer_outputs = encoder_layer(
                hidden_states,
                attention_mask,
                output_attentions=output_attentions,
            )

            hidden_states = layer_outputs[0]

            if output_attentions:
                all_attentions = all_attentions + (layer_outputs[1],)

        if output_hidden_states:
            encoder_states = encoder_states + (hidden_states,)

        return BaseModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=encoder_states,
            attentions=all_attentions,
        )


class SiglipTextTransformer(nn.Module):
    # SigLIP 文本 Transformer。
    #
    # 包含文本嵌入、Transformer 编码器和最终层归一化。
    #
    # 属性:
    #     embeddings: 文本嵌入层
    #     encoder: Transformer 编码器
    #     final_layer_norm: 最终层归一化
    #     head: 投影头
    def __init__(self, config: SiglipTextConfig):
        # 初始化 SiglipTextTransformer。
        #
        # 参数:
        #     config: SiglipTextConfig 配置对象
        super().__init__()
        self.config = config
        embed_dim = config.hidden_size
        self.embeddings = SiglipTextEmbeddings(config)
        self.encoder = SiglipEncoder(config)
        self.final_layer_norm = nn.LayerNorm(embed_dim, eps=config.layer_norm_eps)

        self.head = nn.Linear(embed_dim, config.projection_size)
        self._use_flash_attention_2 = config._attn_implementation == "flash_attention_2"

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
    ) -> BaseModelOutputWithPooling:
        # 前向传播。
        #
        # 参数:
        #     input_ids: 输入 token IDs
        #     attention_mask: 注意力掩码
        #     position_ids: 位置 IDs
        #     output_attentions: 是否输出注意力权重
        #     output_hidden_states: 是否输出隐藏状态
        #
        # 返回:
        #     BaseModelOutputWithPooling: 包含最后一层隐藏状态、池化输出等的对象
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )

        if input_ids is None:
            raise ValueError("You have to specify input_ids")

        input_shape = input_ids.size()
        input_ids = input_ids.view(-1, input_shape[-1])

        hidden_states = self.embeddings(input_ids=input_ids, position_ids=position_ids)

        # note:
        # 注意：SigLIP 的文本模型不使用因果掩码，与原始 CLIP 模型不同。
        # 扩展 attention_mask
        if attention_mask is not None and not self._use_flash_attention_2:
            # [batch_size, seq_len] -> [batch_size, 1, tgt_seq_len, src_seq_len]
            attention_mask = _prepare_4d_attention_mask(attention_mask, hidden_states.dtype)

        encoder_outputs: BaseModelOutput = self.encoder(
            inputs_embeds=hidden_states,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        last_hidden_state = encoder_outputs.last_hidden_state
        last_hidden_state = self.final_layer_norm(last_hidden_state)

        # 假设 "sticky" EOS tokenization，最后一个 token 始终是 EOS。
        pooled_output = last_hidden_state[:, -1, :]
        pooled_output = self.head(pooled_output)

        return BaseModelOutputWithPooling(
            last_hidden_state=last_hidden_state,
            pooler_output=pooled_output,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )


# 没有顶部任何头或投影的 SigLIP 文本模型。
@auto_docstring(
    custom_intro="""
    The text model from SigLIP without any head or projection on top.
    """
)
class SiglipTextModel(SiglipPreTrainedModel):
    # SigLIP 文本模型。
    #
    # 包装 SiglipTextTransformer，提供文本编码功能。
    #
    # 示例:
    #     >>> model = SiglipTextModel.from_pretrained("google/siglip-base-patch16-224")
    #     >>> outputs = model(**inputs)
    #     >>> last_hidden_state = outputs.last_hidden_state
    #     >>> pooled_output = outputs.pooler_output
    config_class = SiglipTextConfig

    def __init__(self, config: SiglipTextConfig):
        # 初始化 SiglipTextModel。
        #
        # 参数:
        #     config: SiglipTextConfig 配置对象
        super().__init__(config)
        self.text_model = SiglipTextTransformer(config)
        # 初始化权重并应用最终处理
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        # 获取输入嵌入层。
        return self.text_model.embeddings.token_embedding

    def set_input_embeddings(self, value):
        # 设置输入嵌入层。
        self.text_model.embeddings.token_embedding = value

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
    ) -> BaseModelOutputWithPooling:
        r"""
        示例:

        ```python
        >>> from transformers import AutoTokenizer, SiglipTextModel

        >>> model = SiglipTextModel.from_pretrained("google/siglip-base-patch16-224")
        >>> tokenizer = AutoTokenizer.from_pretrained("google/siglip-base-patch16-224")

        >>> # 重要：确保设置 padding="max_length"，因为模型是这样训练的
        >>> inputs = tokenizer(["a photo of a cat", "a photo of a dog"], padding="max_length", return_tensors="pt")

        >>> outputs = model(**inputs)
        >>> last_hidden_state = outputs.last_hidden_state
        >>> pooled_output = outputs.pooler_output  # 池化的 (EOS token) 状态
        ```
        """

        return self.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )


class SiglipVisionTransformer(nn.Module):
    # SigLIP 视觉 Transformer。
    #
    # 包含视觉嵌入、Transformer 编码器、后层归一化和池化头。
    #
    # 属性:
    #     embeddings: 视觉嵌入层
    #     encoder: Transformer 编码器
    #     post_layernorm: 后层归一化
    #     head: 多头注意力池化头（可选）
    def __init__(self, config: SiglipVisionConfig):
        # 初始化 SiglipVisionTransformer。
        #
        # 参数:
        #     config: SiglipVisionConfig 配置对象
        super().__init__()
        self.config = config
        embed_dim = config.hidden_size

        self.embeddings = SiglipVisionEmbeddings(config)
        self.encoder = SiglipEncoder(config)
        self.post_layernorm = nn.LayerNorm(embed_dim, eps=config.layer_norm_eps)
        self.use_head = True if not hasattr(config, "vision_use_head") else config.vision_use_head
        if self.use_head:
            self.head = SiglipMultiheadAttentionPoolingHead(config)

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        pixel_values,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        interpolate_pos_encoding: Optional[bool] = False,
    ) -> BaseModelOutputWithPooling:
        # 前向传播。
        #
        # 参数:
        #     pixel_values: 输入图像像素值
        #     output_attentions: 是否输出注意力权重
        #     output_hidden_states: 是否输出隐藏状态
        #     interpolate_pos_encoding: 是否对位置编码进行插值
        #
        # 返回:
        #     BaseModelOutputWithPooling: 包含最后一层隐藏状态、池化输出等的对象
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )

        hidden_states = self.embeddings(pixel_values, interpolate_pos_encoding=interpolate_pos_encoding)
        # 如果编码器使用 bfloat16，则转换为 bfloat16
        if len(self.encoder.layers) > 0 and self.encoder.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16:
            hidden_states = hidden_states.to(torch.bfloat16)

        encoder_outputs: BaseModelOutput = self.encoder(
            inputs_embeds=hidden_states,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        last_hidden_state = encoder_outputs.last_hidden_state
        last_hidden_state = self.post_layernorm(last_hidden_state)

        pooler_output = self.head(last_hidden_state) if self.use_head else None

        return BaseModelOutputWithPooling(
            last_hidden_state=last_hidden_state,
            pooler_output=pooler_output,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )


class SiglipMultiheadAttentionPoolingHead(nn.Module):
    r"""多头注意力池化头。

    使用可学习的 query 向量通过注意力机制聚合序列信息。

    属性:
        probe: 可学习的 query 向量
        attention: 多头注意力层
        layernorm: 层归一化
        mlp: MLP 层
    """

    def __init__(self, config: SiglipVisionConfig):
        # 初始化 SiglipMultiheadAttentionPoolingHead。
        #
        # 参数:
        #     config: SiglipVisionConfig 配置对象
        super().__init__()

        self.probe = nn.Parameter(torch.randn(1, 1, config.hidden_size))
        self.attention = torch.nn.MultiheadAttention(config.hidden_size, config.num_attention_heads, batch_first=True)
        self.layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = SiglipMLP(config)

    def forward(self, hidden_state):
        # 前向传播。
        #
        # 参数:
        #     hidden_state: 隐藏状态，形状为 (batch, seq_len, hidden_size)
        #
        # 返回:
        #     池化后的特征，形状为 (batch, hidden_size)
        batch_size = hidden_state.shape[0]
        probe = self.probe.repeat(batch_size, 1, 1)

        hidden_state = self.attention(probe, hidden_state, hidden_state)[0]

        residual = hidden_state
        hidden_state = self.layernorm(hidden_state)
        hidden_state = residual + self.mlp(hidden_state)

        return hidden_state[:, 0]


# 没有顶部任何头或投影的 SigLIP 视觉模型。
@auto_docstring(
    custom_intro="""
    The vision model from SigLIP without any head or projection on top.
    """
)
class SiglipVisionModel(SiglipPreTrainedModel):
    # SigLIP 视觉模型。
    #
    # 包装 SiglipVisionTransformer，提供图像编码功能。
    #
    # 示例:
    #     >>> model = SiglipVisionModel.from_pretrained("google/siglip-base-patch16-224")
    #     >>> outputs = model(**inputs)
    #     >>> last_hidden_state = outputs.last_hidden_state
    #     >>> pooled_output = outputs.pooler_output
    config_class = SiglipVisionConfig
    main_input_name = "pixel_values"

    def __init__(self, config: SiglipVisionConfig):
        # 初始化 SiglipVisionModel。
        #
        # 参数:
        #     config: SiglipVisionConfig 配置对象
        super().__init__(config)

        self.vision_model = SiglipVisionTransformer(config)

        # 初始化权重并应用最终处理
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        # 获取输入嵌入层（patch 嵌入）。
        return self.vision_model.embeddings.patch_embedding

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        pixel_values,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        interpolate_pos_encoding: bool = False,
    ) -> BaseModelOutputWithPooling:
        r"""
        示例:

        ```python
        >>> from PIL import Image
        >>> import requests
        >>> from transformers import AutoProcessor, SiglipVisionModel

        >>> model = SiglipVisionModel.from_pretrained("google/siglip-base-patch16-224")
        >>> processor = AutoProcessor.from_pretrained("google/siglip-base-patch16-224")

        >>> url = "http://images.cocodataset.org/val2017/000000039769.jpg"
        >>> image = Image.open(requests.get(url, stream=True).raw)

        >>> inputs = processor(images=image, return_tensors="pt")

        >>> outputs = model(**inputs)
        >>> last_hidden_state = outputs.last_hidden_state
        >>> pooled_output = outputs.pooler_output  # 池化特征
        ```
        """

        return self.vision_model(
            pixel_values=pixel_values,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            interpolate_pos_encoding=interpolate_pos_encoding,
        )


@auto_docstring
class SiglipModel(SiglipPreTrainedModel):
    # 完整的 SigLIP 模型，结合视觉和文本编码器。
    #
    # 计算图像和文本之间的相似度分数，使用 sigmoid 损失进行训练。
    #
    # 属性:
    #     text_model: 文本模型
    #     vision_model: 视觉模型
    #     logit_scale: 可学习的温度参数
    #     logit_bias: 可学习的偏置参数
    #
    # 示例:
    #     >>> model = SiglipModel.from_pretrained("google/siglip-base-patch16-224")
    #     >>> outputs = model(**inputs)
    #     >>> logits_per_image = outputs.logits_per_image
    #     >>> probs = torch.sigmoid(logits_per_image)
    config_class = SiglipConfig

    def __init__(self, config: SiglipConfig):
        # 初始化 SiglipModel。
        #
        # 参数:
        #     config: SiglipConfig 配置对象
        super().__init__(config)

        if not isinstance(config.text_config, SiglipTextConfig):
            raise TypeError(
                "config.text_config is expected to be of type SiglipTextConfig but is of type"
                f" {type(config.text_config)}."
            )

        if not isinstance(config.vision_config, SiglipVisionConfig):
            raise TypeError(
                "config.vision_config is expected to be of type SiglipVisionConfig but is of type"
                f" {type(config.vision_config)}."
            )

        text_config = config.text_config
        vision_config = config.vision_config

        # 首先，使用正确的注意力实现初始化文本和视觉模型
        text_model = SiglipTextModel._from_config(text_config)
        vision_model = SiglipVisionModel._from_config(vision_config)

        # 其次，获取文本和视觉子模块（为了向后兼容）
        self.text_model = text_model.text_model
        self.vision_model = vision_model.vision_model

        self.logit_scale = nn.Parameter(torch.randn(1))
        self.logit_bias = nn.Parameter(torch.randn(1))

        # 初始化权重并应用最终处理
        self.post_init()

    @auto_docstring
    def get_text_features(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
    ) -> torch.FloatTensor:
        r"""
        返回:
            text_features (`torch.FloatTensor` of shape `(batch_size, output_dim`): 通过
            将投影层应用于 [`SiglipTextModel`] 的池化输出获得的文本嵌入。

        示例:

        ```python
        >>> from transformers import AutoTokenizer, AutoModel
        >>> import torch

        >>> model = AutoModel.from_pretrained("google/siglip-base-patch16-224")
        >>> tokenizer = AutoTokenizer.from_pretrained("google/siglip-base-patch16-224")

        >>> # 重要：确保设置 padding="max_length"，因为模型是这样训练的
        >>> inputs = tokenizer(["a photo of a cat", "a photo of a dog"], padding="max_length", return_tensors="pt")
        >>> with torch.no_grad():
        ...     text_features = model.get_text_features(**inputs)
        ```
        """
        # 对于某些字段（如果指定），使用 SigLIP 模型的配置而不是视觉和文本组件的配置。
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )

        text_outputs: BaseModelOutputWithPooling = self.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        pooled_output = text_outputs.pooler_output

        return pooled_output

    @auto_docstring
    def get_image_features(
        self,
        pixel_values: Optional[torch.FloatTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        interpolate_pos_encoding: bool = False,
    ) -> torch.FloatTensor:
        r"""
        返回:
            image_features (`torch.FloatTensor` of shape `(batch_size, output_dim`): 通过
            将投影层应用于 [`SiglipVisionModel`] 的池化输出获得的图像嵌入。

        示例:

        ```python
        >>> from PIL import Image
        >>> import requests
        >>> from transformers import AutoProcessor, AutoModel
        >>> import torch

        >>> model = AutoModel.from_pretrained("google/siglip-base-patch16-224")
        >>> processor = AutoProcessor.from_pretrained("google/siglip-base-patch16-224")

        >>> url = "http://images.cocodataset.org/val2017/000000039769.jpg"
        >>> image = Image.open(requests.get(url, stream=True).raw)

        >>> inputs = processor(images=image, return_tensors="pt")

        >>> with torch.no_grad():
        ...     image_features = model.get_image_features(**inputs)
        ```
        """
        # 对于某些字段（如果指定），使用 SiglipModel 的配置而不是视觉和文本组件的配置。
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )

        vision_outputs: BaseModelOutputWithPooling = self.vision_model(
            pixel_values=pixel_values,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            interpolate_pos_encoding=interpolate_pos_encoding,
        )

        pooled_output = vision_outputs.pooler_output

        return pooled_output

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        return_loss: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        interpolate_pos_encoding: bool = False,
    ) -> SiglipOutput:
        r"""
        return_loss (`bool`, *optional*):
            是否返回对比损失。

        示例:

        ```python
        >>> from PIL import Image
        >>> import requests
        >>> from transformers import AutoProcessor, AutoModel
        >>> import torch

        >>> model = AutoModel.from_pretrained("google/siglip-base-patch16-224")
        >>> processor = AutoProcessor.from_pretrained("google/siglip-base-patch16-224")

        >>> url = "http://images.cocodataset.org/val2017/000000039769.jpg"
        >>> image = Image.open(requests.get(url, stream=True).raw)

        >>> texts = ["a photo of 2 cats", "a photo of 2 dogs"]
        >>> # 重要：我们传递 `padding=max_length`，因为模型是这样训练的
        >>> inputs = processor(text=texts, images=image, padding="max_length", return_tensors="pt")

        >>> with torch.no_grad():
        ...     outputs = model(**inputs)

        >>> logits_per_image = outputs.logits_per_image
        >>> probs = torch.sigmoid(logits_per_image) # 这些是概率
        >>> print(f"{probs[0][0]:.1%} that image 0 is '{texts[0]}'")
        31.9% that image 0 is 'a photo of 2 cats'
        ```
        """
        # 对于某些字段（如果指定），使用 SigLIP 模型的配置而不是视觉和文本组件的配置。
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )

        vision_outputs: BaseModelOutputWithPooling = self.vision_model(
            pixel_values=pixel_values,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            interpolate_pos_encoding=interpolate_pos_encoding,
        )

        text_outputs: BaseModelOutputWithPooling = self.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        image_embeds = vision_outputs.pooler_output
        text_embeds = text_outputs.pooler_output

        # 归一化特征
        image_embeds = image_embeds / image_embeds.norm(p=2, dim=-1, keepdim=True)
        text_embeds = text_embeds / text_embeds.norm(p=2, dim=-1, keepdim=True)

        # 余弦相似度作为 logits
        logits_per_text = torch.matmul(text_embeds, image_embeds.t().to(text_embeds.device))

        logit_scale, logit_bias = self.logit_scale.to(text_embeds.device), self.logit_bias.to(text_embeds.device)
        logits_per_text = logits_per_text * logit_scale.exp() + logit_bias

        logits_per_image = logits_per_text.t()

        loss = None
        if return_loss:
            # Adapted from https://github.com/google-research/big_vision/blob/01edb81a4716f93a48be43b3a4af14e29cdb3a7f/big_vision/trainers/proj/image_text/siglip.py#L287
            # Adapted from https://github.com/google-research/big_vision/blob/01edb81a4716f93a48be43b3a4af14e29cdb3a7f/big_vision/trainers/proj/image_text/siglip.py#L287
            # 改编自 https://github.com/google-research/big_vision/blob/01edb81a4716f93a48be43b3a4af14e29cdb3a7f/big_vision/trainers/proj/image_text/siglip.py#L287
            eye = torch.eye(logits_per_text.size(0), device=logits_per_text.device)
            m1_diag1 = -torch.ones_like(logits_per_text) + 2 * eye
            loglik = torch.nn.functional.logsigmoid(m1_diag1 * logits_per_text)
            nll = -torch.sum(loglik, dim=-1)
            loss = nll.mean()

        return SiglipOutput(
            loss=loss,
            logits_per_image=logits_per_image,
            logits_per_text=logits_per_text,
            text_embeds=text_embeds,
            image_embeds=image_embeds,
            text_model_output=text_outputs,
            vision_model_output=vision_outputs,
        )


# 顶部带有图像分类头的 SigLIP 视觉编码器（在 patch token 的池化最终隐藏状态之上的线性层），
#     例如用于 ImageNet。
@auto_docstring(
    custom_intro="""
    SigLIP vision encoder with an image classification head on top (a linear layer on top of the pooled final hidden states of
    the patch tokens) e.g. for ImageNet.
    """
)
class SiglipForImageClassification(SiglipPreTrainedModel):
    # 用于图像分类的 SigLIP 模型。
    #
    # 在 SiglipVisionModel 的基础上添加了分类头，用于图像分类任务。
    #
    # 属性:
    #     vision_model: 视觉模型
    #     classifier: 分类头
    #     num_labels: 标签数量
    #
    # 示例:
    #     >>> model = SiglipForImageClassification.from_pretrained("google/siglip-base-patch16-224")
    #     >>> outputs = model(**inputs)
    #     >>> logits = outputs.logits
    main_input_name = "pixel_values"

    def __init__(self, config: SiglipConfig) -> None:
        # 初始化 SiglipForImageClassification。
        #
        # 参数:
        #     config: SiglipConfig 配置对象
        super().__init__(config)

        self.num_labels = config.num_labels

        # 使用正确的注意力创建视觉模型
        # 并仅获取 vision_model 子模块（为了向后兼容）
        vision_model = SiglipVisionModel._from_config(config.vision_config)
        self.vision_model = vision_model.vision_model

        # 分类头
        self.classifier = (
            nn.Linear(config.vision_config.hidden_size, config.num_labels) if config.num_labels > 0 else nn.Identity()
        )

        # 初始化权重并应用最终处理
        self.post_init()

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        pixel_values: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        interpolate_pos_encoding: bool = False,
    ) -> ImageClassifierOutput:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size,)`, *optional*):
            用于计算图像分类/回归损失的标签。索引应在 `[0, ...,
            config.num_labels - 1]`。如果 `config.num_labels == 1`，
            计算回归损失（均方损失）；如果 `config.num_labels > 1`，
            计算分类损失（交叉熵）。

        示例:

        ```python
        >>> from transformers import AutoImageProcessor, SiglipForImageClassification
        >>> import torch
        >>> from PIL import Image
        >>> import requests

        >>> torch.manual_seed(3)  # doctest: +IGNORE_RESULT
        >>> url = "http://images.cocodataset.org/val2017/000000039769.jpg"
        >>> image = Image.open(requests.get(url, stream=True).raw)

        >>> # 注意：我们在这里从 hub 加载 `SiglipModel`，
        >>> # 因此头将随机初始化，如果上面没有设置种子，预测将是随机的。
        >>> image_processor = AutoImageProcessor.from_pretrained("google/siglip-base-patch16-224")
        >>> model = SiglipForImageClassification.from_pretrained("google/siglip-base-patch16-224")

        >>> inputs = image_processor(images=image, return_tensors="pt")
        >>> outputs = model(**inputs)
        >>> logits = outputs.logits
        >>> # 模型预测两个类别之一
        >>> predicted_class_idx = logits.argmax(-1).item()
        >>> print("Predicted class:", model.config.id2label[predicted_class_idx])
        Predicted class: LABEL_1
        ```
        """
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )

        outputs: BaseModelOutputWithPooling = self.vision_model(
            pixel_values,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            interpolate_pos_encoding=interpolate_pos_encoding,
        )

        sequence_output = outputs.last_hidden_state

        # 平均池化 patch token
        sequence_output = torch.mean(sequence_output, dim=1)
        # 应用分类器
        logits = self.classifier(sequence_output)

        loss = None
        if labels is not None:
            # 将标签移动到正确的设备以启用模型并行
            labels = labels.to(logits.device)
            if self.config.problem_type is None:
                if self.num_labels == 1:
                    self.config.problem_type = "regression"
                elif self.num_labels > 1 and (labels.dtype == torch.long or labels.dtype == torch.int):
                    self.config.problem_type = "single_label_classification"
                else:
                    self.config.problem_type = "multi_label_classification"

            if self.config.problem_type == "regression":
                loss_fct = MSELoss()
                if self.num_labels == 1:
                    loss = loss_fct(logits.squeeze(), labels.squeeze())
                else:
                    loss = loss_fct(logits, labels)
            elif self.config.problem_type == "single_label_classification":
                loss_fct = CrossEntropyLoss()
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            elif self.config.problem_type == "multi_label_classification":
                loss_fct = BCEWithLogitsLoss()
                loss = loss_fct(logits, labels)

        return ImageClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


__all__ = [
    "SiglipModel",
    "SiglipPreTrainedModel",
    "SiglipTextModel",
    "SiglipVisionModel",
    "SiglipForImageClassification",
]