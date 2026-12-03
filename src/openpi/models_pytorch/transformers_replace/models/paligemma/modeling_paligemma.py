# coding=utf-8
# Copyright 2024 the HuggingFace Inc. team. All rights reserved.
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
# PyTorch PaliGemma 模型模块
#
# 本模块实现了 PaliGemma 视觉-语言模型 (Vision-Language Model, VLM)。
# PaliGemma 是一个多模态模型，结合了 SigLIP 视觉编码器和 Gemma 语言模型，
# 用于处理图像和文本输入，生成文本输出。
#
# 模型架构：
# 1. Vision Tower (SigLIP): 将图像编码为视觉特征
# 2. Multi-Modal Projector: 将视觉特征投影到语言模型空间
# 3. Language Model (Gemma): 处理融合后的视觉-文本特征，生成输出
#
# 主要功能：
# - 图像特征提取和投影
# - 图像 token 与文本 token 的融合
# - 因果语言建模（用于生成）
# - 前缀 LM 注意力模式（用于训练）
#
# 特殊处理：
# - PaliGemma 使用 1-indexed 位置编码（而不是 0-indexed）
# - 支持缓存解码以加速自回归生成
# - 支持前缀-后缀注意力模式
#
# 示例用法：
#     >>> from transformers import PaliGemmaForConditionalGeneration, PaliGemmaConfig
#     >>> model = PaliGemmaForConditionalGeneration.from_pretrained("google/paligemma2-3b-mix-224")
#     >>>
#     >>> # 图像特征提取
#     >>> image_features = model.get_image_features(pixel_values)
#     >>>
#     >>> # 完整前向传播
#     >>> outputs = model(input_ids=input_ids, pixel_values=pixel_values)
#     >>> logits = outputs.logits
# coding=utf-8
# Copyright 2024 the HuggingFace Inc. team. All rights reserved.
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
"""PyTorch PaliGemmamodel."""

from dataclasses import dataclass
from typing import Optional, Union

import torch
import torch.utils.checkpoint
from torch import nn

from ...cache_utils import Cache, HybridCache, StaticCache
from ...generation import GenerationMixin
from ...modeling_flash_attention_utils import FlashAttentionKwargs
from ...modeling_outputs import BaseModelOutputWithPast
from ...modeling_utils import PreTrainedModel
from ...processing_utils import Unpack
from ...utils import LossKwargs, ModelOutput, auto_docstring, can_return_tuple, is_torchdynamo_compiling, logging
from ..auto import AutoModel
from .configuration_paligemma import PaliGemmaConfig


logger = logging.get_logger(__name__)


# PaliGemma 输出的基类，包含隐藏状态和注意力。
@dataclass
@auto_docstring(
    custom_intro="""
    Base class for Paligemma outputs, with hidden states and attentions.
    """
)
class PaligemmaModelOutputWithPast(BaseModelOutputWithPast):
    r"""
    past_key_values (`tuple(tuple(torch.FloatTensor))`, *optional*, returned when `use_cache=True` is passed or when `config.use_cache=True`):
        长度为 `config.n_layers` 的 `tuple(torch.FloatTensor)` 元组，每个元组包含 2 个形状为
        `(batch_size, num_heads, sequence_length, embed_size_per_head)` 的张量)

        包含预计算的隐藏状态（自注意力块中的键和值），可用于（参见
        `past_key_values` 输入）加速顺序解码。
    image_hidden_states (`torch.FloatTensor`, *optional*):
        形状为 `(batch_size, num_images, sequence_length, hidden_size)` 的 `torch.FloatTensor`。
        由视觉编码器产生的模型的 image_hidden_states，并在投影最后一层隐藏状态后。
    """

    image_hidden_states: Optional[torch.FloatTensor] = None


# PaliGemma 因果语言模型（或自回归）输出的基类。
@dataclass
@auto_docstring(
    custom_intro="""
    Base class for PaliGemma causal language model (or autoregressive) outputs.
    """
)
class PaliGemmaCausalLMOutputWithPast(ModelOutput):
    r"""
    loss (`torch.FloatTensor` of shape `(1,)`, *optional*, returned when `labels` is provided):
        语言建模损失（用于下一个 token 预测）。
    logits (`torch.FloatTensor` of shape `(batch_size, sequence_length, config.text_config.vocab_size)`):
        语言建模头的预测分数（SoftMax 之前每个词汇 token 的分数）。
    past_key_values (`tuple(tuple(torch.FloatTensor))`, *optional*, returned when `use_cache=True` is passed or when `config.use_cache=True`):
        长度为 `config.n_layers` 的 `tuple(torch.FloatTensor)` 元组，每个元组包含 2 个形状为
        `(batch_size, num_heads, sequence_length, embed_size_per_head)` 的张量)

        包含预计算的隐藏状态（自注意力块中的键和值），可用于（参见
        `past_key_values` 输入）加速顺序解码。
    image_hidden_states (`torch.FloatTensor`, *optional*):
        形状为 `(batch_size, num_images, sequence_length, hidden_size)` 的 `torch.FloatTensor`。
        由视觉编码器产生的模型的 image_hidden_states，在投影最后一层隐藏状态后。
    """

    loss: Optional[torch.FloatTensor] = None
    logits: Optional[torch.FloatTensor] = None
    past_key_values: Optional[Union[list[torch.FloatTensor], Cache]] = None
    hidden_states: Optional[tuple[torch.FloatTensor]] = None
    attentions: Optional[tuple[torch.FloatTensor]] = None
    image_hidden_states: Optional[torch.FloatTensor] = None


class PaliGemmaMultiModalProjector(nn.Module):
    # 多模态投影器，将视觉特征投影到语言模型空间。
    #
    # 这是一个简单的线性层，将 SigLIP 视觉编码器的输出维度
    # 投影到 Gemma 语言模型的输入维度。
    #
    # 属性:
    #     linear: 线性投影层
    #
    # 示例:
    #     >>> projector = PaliGemmaMultiModalProjector(config)
    #     >>> projected_features = projector(image_features)
    def __init__(self, config: PaliGemmaConfig):
        # 初始化 PaliGemmaMultiModalProjector。
        #
        # 参数:
        #     config: PaliGemmaConfig 配置对象
        super().__init__()
        self.linear = nn.Linear(config.vision_config.hidden_size, config.vision_config.projection_dim, bias=True)

    def forward(self, image_features):
        # 前向传播。
        #
        # 参数:
        #     image_features: 图像特征，形状为 (batch, num_patches, vision_hidden_size)
        #
        # 返回:
        #     投影后的特征，形状为 (batch, num_patches, projection_dim)
        hidden_states = self.linear(image_features)

        return hidden_states


@auto_docstring
class PaliGemmaPreTrainedModel(PreTrainedModel):
    # PaliGemma 预训练模型的抽象基类。
    #
    # 提供权重初始化和其他共享功能。
    #
    # 支持的功能：
    # - 梯度检查点
    # - 量化缓存
    # - 静态缓存
    config_class = PaliGemmaConfig
    base_model_prefix = ""
    supports_gradient_checkpointing = True
    _no_split_modules = ["PaliGemmaMultiModalProjector"]
    _skip_keys_device_placement = "past_key_values"
    _supports_cache_class = True
    _supports_quantized_cache = True
    _supports_static_cache = True
    _supports_flash_attn_2 = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _supports_attention_backend = True

    def _init_weights(self, module):
        # important:
        # 初始化模型权重。
        # 重要：此移植版本的 PaliGemma 不适用于从头开始训练 - 仅用于
        # 推理和微调
        std = getattr(self.config, "initializer_range", self.config.get_text_config().initializer_range)

        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()


# 基础 PaliGemma 模型，由视觉主干和没有语言建模头的语言模型组成。
@auto_docstring(
    custom_intro="""
    The Base Paligemma model which consists of a vision backbone and a language model withou language modeling head.,
    """
)
class PaliGemmaModel(PaliGemmaPreTrainedModel):
    # PaliGemma 基础模型（不含语言建模头）。
    #
    # 包含：
    # - Vision Tower (SigLIP): 视觉编码器
    # - Multi-Modal Projector: 视觉-语言投影器
    # - Language Model (Gemma): 语言模型
    #
    # 主要功能：
    # - 图像特征提取和投影
    # - 图像 token 与文本 token 的融合
    # - 因果掩码更新（支持前缀 LM 模式）
    #
    # 属性:
    #     vision_tower: SigLIP 视觉编码器
    #     multi_modal_projector: 多模态投影器
    #     language_model: Gemma 语言模型
    #
    # 示例:
    #     >>> model = PaliGemmaModel(config)
    #     >>> outputs = model(input_ids=input_ids, pixel_values=pixel_values)
    #     >>> last_hidden_state = outputs.last_hidden_state
    _checkpoint_conversion_mapping = {"language_model.model": "language_model"}
    # 我们过滤 logits/labels，因此不应基于 num_items_in_batch 划分损失
    accepts_loss_kwargs = False

    def __init__(self, config: PaliGemmaConfig):
        # 初始化 PaliGemmaModel。
        #
        # 参数:
        #     config: PaliGemmaConfig 配置对象
        super().__init__(config)
        self.vision_tower = AutoModel.from_config(config=config.vision_config)
        self.multi_modal_projector = PaliGemmaMultiModalProjector(config)
        self.vocab_size = config.text_config.vocab_size

        language_model = AutoModel.from_config(config=config.text_config)
        self.language_model = language_model

        self.pad_token_id = self.config.pad_token_id if self.config.pad_token_id is not None else -1
        self.post_init()

    # 从 transformers.models.llava.modeling_llava.LlavaModel.get_input_embeddings 复制，Llava->PaliGemma
    def get_input_embeddings(self):
        # 获取输入嵌入层。
        return self.language_model.get_input_embeddings()

    # 从 transformers.models.llava.modeling_llava.LlavaModel.set_input_embeddings 复制，Llava->PaliGemma
    def set_input_embeddings(self, value):
        # 设置输入嵌入层。
        self.language_model.set_input_embeddings(value)

    def set_decoder(self, decoder):
        # 设置解码器。
        self.language_model = decoder

    def get_decoder(self):
        # 获取解码器。
        return self.language_model

    def _update_causal_mask(
        self,
        attention_mask,
        token_type_ids=None,
        past_key_values=None,
        cache_position=None,
        input_tensor=None,
        is_training: Optional[bool] = None,
    ):
        # 更新因果掩码以支持前缀 LM 注意力模式。
        #
        # 在训练模式下：
        # - 前缀 token（图像 + 提示）使用全注意力
        # - 后缀 token（答案）使用因果注意力
        #
        # 在推理模式下：
        # - 所有 token 使用全注意力
        #
        # 参数:
        #     attention_mask: 注意力掩码
        #     token_type_ids: Token 类型 IDs（用于区分前缀和后缀）
        #     past_key_values: 缓存的键值对
        #     cache_position: 缓存位置
        #     input_tensor: 输入张量
        #     is_training: 是否为训练模式
        #
        # 返回:
        #     更新后的因果掩码
        if self.config.text_config._attn_implementation == "flash_attention_2":
            if attention_mask is not None and 0.0 in attention_mask:
                return attention_mask
            return None
        is_training = is_training if is_training is not None else self.training
        using_static_cache = isinstance(past_key_values, StaticCache)
        min_dtype = torch.finfo(self.dtype).min
        if input_tensor is None:
            input_tensor = attention_mask

        inputs_lead_dim, sequence_length = input_tensor.shape[:2]
        if using_static_cache:
            target_length = past_key_values.get_max_cache_shape()
        elif isinstance(past_key_values, HybridCache):
            target_length = past_key_values.get_max_cache_shape()
        else:
            target_length = (
                attention_mask.shape[-1]
                if isinstance(attention_mask, torch.Tensor)
                else cache_position[0] + sequence_length + 1
            )

        if attention_mask is not None and attention_mask.dim() == 4:
            # 在这种情况下，我们假设掩码已经是反转形式，不需要反转或切片。
            return attention_mask

        causal_mask = torch.full(
            (sequence_length, target_length), fill_value=min_dtype, dtype=self.dtype, device=cache_position.device
        )
        # 仅在训练时使用因果对角线掩码，否则关注整个前缀。下面处理前缀的特定于训练的注意力
        if sequence_length != 1:
            if is_training:
                causal_mask = torch.triu(causal_mask, diagonal=1)
            else:
                causal_mask[:, :sequence_length] = 0.0

        causal_mask *= torch.arange(target_length, device=cache_position.device) > cache_position.reshape(-1, 1)
        causal_mask = causal_mask[None, None, :, :].expand(inputs_lead_dim, 1, -1, -1)
        if attention_mask is not None:
            # 复制到连续内存以进行原地编辑
            causal_mask = causal_mask.clone()
            mask_length = attention_mask.shape[-1]

            # 首先在训练期间取消掩码前缀 token
            if is_training:
                if token_type_ids is None:
                    raise ValueError("Token type ids must be provided during training")
                causal_mask[:, :, :, :mask_length] = causal_mask[:, :, :, :mask_length].masked_fill(
                    token_type_ids[:, None, None, :].to(causal_mask.device) == 0, 0
                )

            # 然后应用填充掩码（将掩码填充 token）
            padding_mask = causal_mask[:, :, :, :mask_length] + attention_mask[:, None, None, :].to(causal_mask.device)
            padding_mask = padding_mask == 0
            causal_mask[:, :, :, :mask_length] = causal_mask[:, :, :, :mask_length].masked_fill(
                padding_mask, min_dtype
            )

        return causal_mask

    def get_image_features(self, pixel_values: torch.FloatTensor):
        r"""
        从视觉塔获取图像最后一层隐藏状态并应用多模态投影。

        参数:
            pixel_values (`torch.FloatTensor]` of shape `(batch_size, channels, height, width)`)
               对应于输入图像的张量。

        返回:
            image_features (`torch.Tensor`): 图像特征张量，形状为 `(num_images, image_length, embed_dim)`)。
        """
        image_outputs = self.vision_tower(pixel_values)
        selected_image_feature = image_outputs.last_hidden_state
        image_features = self.multi_modal_projector(selected_image_feature)
        return image_features

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        pixel_values: torch.FloatTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[list[torch.FloatTensor], Cache]] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> Union[tuple, PaligemmaModelOutputWithPast]:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            用于计算掩码语言建模损失的标签。索引应在 `[0, ...,
            config.text_config.vocab_size]` 或 -100（参见 `input_ids` 文档字符串）。
            索引设置为 `-100` 的 token 被忽略（掩码），
            仅计算标签在 `[0, ..., config.text_config.vocab_size]` 中的 token 的损失。

        示例:

        ```python
        >>> from PIL import Image
        >>> import requests
        >>> from transformers import AutoProcessor, PaliGemmaForConditionalGeneration

        >>> model = PaliGemmaForConditionalGeneration.from_pretrained("google/paligemma2-3b-mix-224")
        >>> processor = AutoProcessor.from_pretrained("google/paligemma2-3b-mix-224")

        >>> prompt = "Where is the cat standing?"
        >>> url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/pipeline-cat-chonk.jpeg"
        >>> image = Image.open(requests.get(url, stream=True).raw)

        >>> inputs = processor(images=image, text=prompt,  return_tensors="pt")

        >>> # 生成
        >>> generate_ids = model.generate(**inputs,)
        >>> processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "Where is the cat standing?\\nsnow"
        ```
        """

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        is_training = token_type_ids is not None and labels is not None

        # 如果图像 token ID 超出词汇表，则用 PAD 替换，以避免索引错误
        if input_ids is not None and self.config.image_token_id >= self.vocab_size:
            special_image_mask = input_ids == self.config.image_token_id
            llm_input_ids = input_ids.clone()
            llm_input_ids[special_image_mask] = 0
        else:
            llm_input_ids = input_ids

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(llm_input_ids)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        if position_ids is None:
            # PaliGemma 位置是 1-indexed 的
            position_ids = cache_position.unsqueeze(0) + 1

        # 合并文本和图像
        if pixel_values is not None:
            image_features = self.get_image_features(pixel_values)

            if input_ids is None:
                special_image_mask = inputs_embeds == self.get_input_embeddings()(
                    torch.tensor(self.config.image_token_id, dtype=torch.long, device=inputs_embeds.device)
                )
            else:
                special_image_mask = (input_ids == self.config.image_token_id).unsqueeze(-1)
                special_image_mask = special_image_mask.expand_as(inputs_embeds).to(inputs_embeds.device)

            if not is_torchdynamo_compiling() and inputs_embeds[special_image_mask].numel() != image_features.numel():
                image_tokens_in_text = (special_image_mask).sum(dim=1).sum(dim=0)[0]
                raise ValueError(
                    f"Number of images does not match number of special image tokens in the input text. "
                    f"Got {image_tokens_in_text} image tokens in the text but {image_features.shape[0] * image_features.shape[1]} "
                    "tokens from image embeddings."
                )
            image_features = image_features.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features)

        causal_mask = self._update_causal_mask(
            attention_mask, token_type_ids, past_key_values, cache_position, inputs_embeds, is_training
        )
        outputs = self.language_model(
            attention_mask=causal_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            cache_position=cache_position,
            **kwargs,
        )

        return PaligemmaModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_hidden_states=image_features if pixel_values is not None else None,
        )


# 合并 FlashAttention 和损失函数的可选关键字参数类型，供 forward 的 **kwargs 类型标注使用。
class KwargsForCausalLM(FlashAttentionKwargs, LossKwargs): ...


# 基础 PaliGemma 模型，由视觉主干和没有语言建模头的语言模型组成。
@auto_docstring(
    custom_intro="""
    The Base Paligemma model which consists of a vision backbone and a language model without language modeling head.,
    """
)
class PaliGemmaForConditionalGeneration(PaliGemmaPreTrainedModel, GenerationMixin):
    # 用于条件生成的 PaliGemma 模型。
    #
    # 在 PaliGemmaModel 的基础上添加了语言建模头 (lm_head)，
    # 用于生成文本输出。
    #
    # 主要功能：
    # - 图像理解（通过 Vision Tower）
    # - 视觉问答
    # - 图像描述
    #
    # 属性:
    #     model: PaliGemma 基础模型
    #     lm_head: 语言建模头
    #
    # 示例:
    #     >>> model = PaliGemmaForConditionalGeneration.from_pretrained("google/paligemma2-3b-mix-224")
    #     >>> outputs = model.generate(**inputs, max_new_tokens=100)
    _checkpoint_conversion_mapping = {
        "^language_model.model": "model.language_model",
        "^vision_tower": "model.vision_tower",
        "^multi_modal_projector": "model.multi_modal_projector",
        "^language_model.lm_head": "lm_head",
    }
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: PaliGemmaConfig):
        # 初始化 PaliGemmaForConditionalGeneration。
        #
        # 参数:
        #     config: PaliGemmaConfig 配置对象
        super().__init__(config)
        self.model = PaliGemmaModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        # 获取输入嵌入层。
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        # 设置输入嵌入层。
        self.model.set_input_embeddings(value)

    def get_output_embeddings(self):
        # 获取输出嵌入层（语言建模头）。
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        # 设置输出嵌入层。
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        # 设置解码器。
        self.model.set_decoder(decoder)

    def get_decoder(self):
        # 获取解码器。
        return self.model.get_decoder()

    def get_image_features(self, pixel_values):
        # 获取图像特征。
        return self.model.get_image_features(pixel_values)

    # 通过条件类属性使模块可用于 BC
    @property
    def language_model(self):
        # 获取语言模型。
        return self.model.language_model

    @property
    def vision_tower(self):
        # 获取视觉塔（视觉编码器）。
        return self.model.vision_tower

    @property
    def multi_modal_projector(self):
        # 获取多模态投影器。
        return self.model.multi_modal_projector

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        pixel_values: torch.FloatTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[list[torch.FloatTensor], Cache]] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs: Unpack[KwargsForCausalLM],
    ) -> Union[tuple, PaliGemmaCausalLMOutputWithPast]:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            用于计算掩码语言建模损失的标签。索引应在 `[0, ...,
            config.text_config.vocab_size]` 或 -100（参见 `input_ids` 文档字符串）。
            索引设置为 `-100` 的 token 被忽略（掩码），
            仅计算标签在 `[0, ..., config.text_config.vocab_size]` 中的 token 的损失。

        示例:

        ```python
        >>> from PIL import Image
        >>> import requests
        >>> from transformers import AutoProcessor, PaliGemmaForConditionalGeneration

        >>> model = PaliGemmaForConditionalGeneration.from_pretrained("google/paligemma2-3b-mix-224")
        >>> processor = AutoProcessor.from_pretrained("google/paligemma2-3b-mix-224")

        >>> prompt = "Where is the cat standing?"
        >>> url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/pipeline-cat-chonk.jpeg"
        >>> image = Image.open(requests.get(url, stream=True).raw)

        >>> inputs = processor(images=image, text=prompt,  return_tensors="pt")

        >>> # 生成
        >>> generate_ids = model.generate(**inputs,)
        >>> processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "Where is the cat standing?\\nsnow"
        ```
        """
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            token_type_ids=token_type_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            labels=labels,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs[0]
        # 仅计算必要的 logits，如果我们不计算损失，则不要将它们向上转换为 float
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size, **kwargs
            )

        return PaliGemmaCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_hidden_states=outputs.image_hidden_states,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        inputs_embeds=None,
        cache_position=None,
        position_ids=None,
        pixel_values=None,
        attention_mask=None,
        token_type_ids=None,
        use_cache=True,
        logits_to_keep=None,
        labels=None,
        **kwargs,
    ):
        # 为生成准备输入。
        #
        # 覆盖以自定义处理 position_ids 和 pixel_values。
        #
        # PaliGemma 的特殊处理：
        # - 位置 IDs 是 1-indexed 的
        # - 在缓存解码阶段，pixel_values 应为 None
        # 覆盖 -- 自定义 `position_ids` 和 `pixel_values` 处理
        model_inputs = super().prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache_position=cache_position,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            token_type_ids=token_type_ids,
            **kwargs,
        )

        # PaliGemma 中的 position_ids 是 1-indexed 的
        if model_inputs.get("position_ids") is not None:
            model_inputs["position_ids"] += 1
        # 如果我们在缓存解码阶段，pixel_values 应该为 None，因为 input ids 不再包含特殊图像 token
        # 否则我们需要将 pixel_values 传递给模型。注意：use_cache=False 始终需要 pixel_values
        if cache_position[0] == 0:
            model_inputs["pixel_values"] = pixel_values
        is_training = token_type_ids is not None and labels is not None
        if cache_position[0] == 0 and isinstance(past_key_values, HybridCache):
            input_tensor = inputs_embeds if inputs_embeds is not None else input_ids
            causal_mask = self.model._update_causal_mask(
                attention_mask, token_type_ids, past_key_values, cache_position, input_tensor, is_training
            )
            model_inputs["attention_mask"] = causal_mask

        return model_inputs

    @staticmethod
    # 从 transformers.models.gptj.modeling_gptj.GPTJModel._prepare_4d_causal_attention_mask_with_cache_position 复制
    def _prepare_4d_causal_attention_mask_with_cache_position(
        attention_mask: torch.Tensor,
        sequence_length: int,
        target_length: int,
        dtype: torch.dtype,
        cache_position: torch.Tensor,
        batch_size: int,
        **kwargs,
    ):
        r"""
        从形状为 `(batch_size, key_value_length)` 的 2D 掩码创建形状为
        `(batch_size, 1, query_length, key_value_length)` 的因果 4D 掩码，
        或者如果输入 `attention_mask` 已经是 4D，则不做任何操作。

        参数:
            attention_mask (`torch.Tensor`):
                形状为 `(batch_size, key_value_length)` 的 2D 注意力掩码或形状为
                `(batch_size, 1, query_length, key_value_length)` 的 4D 注意力掩码。
            sequence_length (`int`):
                正在处理的序列长度。
            target_length (`int`):
                目标长度：使用静态缓存生成时，掩码应与静态缓存一样长，
                以考虑 0 填充，缓存中尚未填充的部分。
            dtype (`torch.dtype`):
                用于 4D 注意力掩码的数据类型。
            cache_position (`torch.Tensor`):
                描述输入序列 token 在序列中的位置的索引。
            batch_size (`torch.Tensor`):
                批量大小。
        """
        if attention_mask is not None and attention_mask.dim() == 4:
            # 在这种情况下，我们假设掩码已经是反转形式，不需要反转或切片。
            causal_mask = attention_mask
        else:
            min_dtype = torch.finfo(dtype).min
            causal_mask = torch.full(
                (sequence_length, target_length), fill_value=min_dtype, dtype=dtype, device=cache_position.device
            )
            if sequence_length != 1:
                causal_mask = torch.triu(causal_mask, diagonal=1)
            causal_mask *= torch.arange(target_length, device=cache_position.device) > cache_position.reshape(-1, 1)
            causal_mask = causal_mask[None, None, :, :].expand(batch_size, 1, -1, -1)
            if attention_mask is not None:
                # 复制到连续内存以进行原地编辑
                causal_mask = causal_mask.clone()
                mask_length = attention_mask.shape[-1]
                padding_mask = causal_mask[:, :, :, :mask_length] + attention_mask[:, None, None, :].to(
                    causal_mask.device
                )
                padding_mask = padding_mask == 0
                causal_mask[:, :, :, :mask_length] = causal_mask[:, :, :, :mask_length].masked_fill(
                    padding_mask, min_dtype
                )

        return causal_mask


__all__ = ["PaliGemmaForConditionalGeneration", "PaliGemmaPreTrainedModel", "PaliGemmaModel"]
