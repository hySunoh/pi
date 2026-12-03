# Gemma PyTorch 实现模块
#
# 本模块实现了基于 PaliGemma 的视觉-语言模型与专家模型的组合架构 (PaliGemmaWithExpertModel)。
# 该架构包含两个主要部分：
# 1. PaliGemma 视觉-语言模型 (VLM): 处理图像和语言输入，使用 SigLIP 作为视觉编码器
# 2. Gemma 专家模型: 专门处理动作相关的后缀输入
#
# 主要特点：
# - 支持混合精度训练 (bfloat16/float32)
# - 支持梯度检查点 (gradient checkpointing) 以节省显存
# - 支持自适应 RMS 归一化 (AdaRMS)
# - 实现并行注意力计算机制
#
# 示例用法：
#     >>> config_vlm = ...  # PaliGemma 配置
#     >>> config_expert = ...  # Gemma 专家配置
#     >>> model = PaliGemmaWithExpertModel(config_vlm, config_expert)
#     >>> image_features = model.embed_image(images)
#     >>> outputs = model.forward(inputs_embeds=[prefix_embs, suffix_embs], ...)
from typing import Literal

import torch
from torch import nn
from transformers import GemmaForCausalLM
from transformers import PaliGemmaForConditionalGeneration
from transformers.models.auto import CONFIG_MAPPING
from transformers.models.gemma import modeling_gemma


class PaliGemmaWithExpertModel(nn.Module):
    # PaliGemma 与专家模型组合的 PyTorch 实现。
    #
    # 该类将 PaliGemma 视觉-语言模型 (用于处理前缀：图像+语言) 与
    # Gemma 因果语言模型 (用于处理后缀：动作专家) 组合在一起，
    # 实现统一的多模态 Transformer 架构。
    #
    # 属性:
    #     paligemma (PaliGemmaForConditionalGeneration):
    #         视觉-语言模型，处理图像和语言输入
    #     gemma_expert (GemmaForCausalLM):
    #         动作专家模型，处理动作相关的后缀输入
    #
    # 示例:
    #     >>> model = PaliGemmaWithExpertModel(vlm_config, action_expert_config)
    #     >>> image_emb = model.embed_image(pixel_values)
    #     >>> lang_emb = model.embed_language_tokens(tokens)
    #     >>> outputs, past_kv = model.forward(
    #     ...     inputs_embeds=[prefix_embs, suffix_embs],
    #     ...     attention_mask=attn_mask,
    #     ...     position_ids=pos_ids
    #     ... )
    def __init__(
        self,
        # vlm（PaliGemma） 分支
        vlm_config,
        # 动作专家分支
        action_expert_config,
        use_adarms=None,
        precision: Literal["bfloat16", "float32"] = "bfloat16",
    ):
        # 初始化 PaliGemmaWithExpertModel。
        #
        # 参数:
        #     vlm_config: 视觉-语言模型的配置对象，包含宽度、深度、注意力头数等参数
        #     action_expert_config: 动作专家模型的配置对象
        #     use_adarms: 是否使用自适应 RMS 归一化，格式为 [vlm_use_adarms, expert_use_adarms]
        #     precision: 模型精度，"bfloat16" 或 "float32"
        if use_adarms is None:
            use_adarms = [False, False]
        super().__init__()

        # 构建 PaliGemma 的 HuggingFace 配置
        vlm_config_hf = CONFIG_MAPPING["paligemma"]()
        vlm_config_hf._vocab_size = 257152  # noqa: SLF001
        vlm_config_hf.image_token_index = 257152
        vlm_config_hf.text_config.hidden_size = vlm_config.width
        vlm_config_hf.text_config.intermediate_size = vlm_config.mlp_dim
        vlm_config_hf.text_config.num_attention_heads = vlm_config.num_heads
        vlm_config_hf.text_config.head_dim = vlm_config.head_dim
        vlm_config_hf.text_config.num_hidden_layers = vlm_config.depth
        vlm_config_hf.text_config.num_key_value_heads = vlm_config.num_kv_heads
        vlm_config_hf.text_config.hidden_activation = "gelu_pytorch_tanh"
        vlm_config_hf.text_config.torch_dtype = "float32"
        vlm_config_hf.text_config.vocab_size = 257152
        vlm_config_hf.text_config.use_adarms = use_adarms[0]
        vlm_config_hf.text_config.adarms_cond_dim = vlm_config.width if use_adarms[0] else None
        vlm_config_hf.vision_config.intermediate_size = 4304
        vlm_config_hf.vision_config.projection_dim = 2048
        vlm_config_hf.vision_config.projector_hidden_act = "gelu_fast"
        vlm_config_hf.vision_config.torch_dtype = "float32"

        # 构建 Gemma 专家模型的 HuggingFace 配置
        action_expert_config_hf = CONFIG_MAPPING["gemma"](
            head_dim=action_expert_config.head_dim,
            hidden_size=action_expert_config.width,
            intermediate_size=action_expert_config.mlp_dim,
            num_attention_heads=action_expert_config.num_heads,
            num_hidden_layers=action_expert_config.depth,
            num_key_value_heads=action_expert_config.num_kv_heads,
            vocab_size=257152,
            hidden_activation="gelu_pytorch_tanh",
            torch_dtype="float32",
            use_adarms=use_adarms[1],
            adarms_cond_dim=action_expert_config.width if use_adarms[1] else None,
        )

        # 初始化 PaliGemma 和 Gemma 专家模型
        self.paligemma = PaliGemmaForConditionalGeneration(config=vlm_config_hf)
        self.gemma_expert = GemmaForCausalLM(config=action_expert_config_hf)
        # 禁用专家模型的嵌入层，因为我们直接传入 embeddings
        self.gemma_expert.model.embed_tokens = None

        # 应用混合精度设置
        self.to_bfloat16_for_selected_params(precision)

    def to_bfloat16_for_selected_params(self, precision: Literal["bfloat16", "float32"] = "bfloat16"):
        # 将模型参数转换为指定的精度格式。
        #
        # 某些参数（如 LayerNorm 相关的参数）保持在 float32 以获得数值稳定性。
        #
        # 参数:
        #     precision: 目标精度，"bfloat16" 或 "float32"
        if precision == "bfloat16":
            self.to(dtype=torch.bfloat16)
        elif precision == "float32":
            self.to(dtype=torch.float32)
            return
        else:
            raise ValueError(f"Invalid precision: {precision}")

        # 保持在 float32 的参数列表（数值稳定性考虑）
        params_to_keep_float32 = [
            "vision_tower.vision_model.embeddings.patch_embedding.weight",
            "vision_tower.vision_model.embeddings.patch_embedding.bias",
            "vision_tower.vision_model.embeddings.position_embedding.weight",
            "input_layernorm",
            "post_attention_layernorm",
            "model.norm",
        ]

        # 将指定参数保留为 float32
        for name, param in self.named_parameters():
            if any(selector in name for selector in params_to_keep_float32):
                param.data = param.data.to(dtype=torch.float32)

    def embed_image(self, image: torch.Tensor):
        # 使用 SigLIP 编码器将图像嵌入到特征空间。
        #
        # 参数:
        #     image: 输入图像张量，形状为 (batch_size, channels, height, width)
        #
        # 返回:
        #     图像特征嵌入，形状为 (batch_size, num_patches, hidden_size)
        return self.paligemma.model.get_image_features(image)

    def embed_language_tokens(self, tokens: torch.Tensor):
        # 将语言 token 嵌入到特征空间。
        #
        # 参数:
        #     tokens: 输入 token IDs，形状为 (batch_size, seq_len)
        #
        # 返回:
        #     语言嵌入，形状为 (batch_size, seq_len, hidden_size)
        return self.paligemma.language_model.embed_tokens(tokens)

    def forward(
        self,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: list[torch.FloatTensor] | None = None,
        inputs_embeds: list[torch.FloatTensor] | None = None,
        use_cache: bool | None = None,
        adarms_cond: list[torch.Tensor] | None = None,
    ):
        # 前向传播函数，支持三种模式：
        # 1. 仅前缀模式 (inputs_embeds[1] is None): 只处理图像+语言前缀
        # 2. 仅后缀模式 (inputs_embeds[0] is None): 只处理动作后缀
        # 3. 并行模式 (两者都提供): 同时处理前缀和后缀，使用共享注意力
        #
        # 参数:
        #     attention_mask: 注意力掩码，用于控制哪些位置可以互相注意
        #     position_ids: 位置编码 IDs
        #     past_key_values: 缓存的键值对，用于加速自回归生成
        #     inputs_embeds: 输入嵌入列表 [prefix_embeds, suffix_embeds]
        #     use_cache: 是否使用键值缓存
        #     adarms_cond: AdaRMS 归一化的条件输入 [vlm_cond, expert_cond]
        #
        # 返回:
        #     tuple:
        #     - prefix_past_key_values: 前缀的缓存键值（仅在仅后缀模式时为 None）
        if adarms_cond is None:
            adarms_cond = [None, None]
        if inputs_embeds[1] is None:
            # 模式 1: 仅处理前缀（图像+语言）
            prefix_output = self.paligemma.language_model.forward(
                inputs_embeds=inputs_embeds[0],
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                adarms_cond=adarms_cond[0] if adarms_cond is not None else None,
            )
            prefix_past_key_values = prefix_output.past_key_values
            prefix_output = prefix_output.last_hidden_state
            suffix_output = None
        elif inputs_embeds[0] is None:
            # 模式 2: 仅处理后缀（动作）
            suffix_output = self.gemma_expert.model.forward(
                inputs_embeds=inputs_embeds[1],
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                adarms_cond=adarms_cond[1] if adarms_cond is not None else None,
            )
            suffix_output = suffix_output.last_hidden_state
            prefix_output = None
            prefix_past_key_values = None
        else:
            # 模式 3: 并行处理前缀和后缀（共享注意力机制）
            models = [self.paligemma.language_model, self.gemma_expert.model]
            num_layers = self.paligemma.config.text_config.num_hidden_layers

            # 检查是否启用了梯度检查点
            use_gradient_checkpointing = (
                hasattr(self.gemma_expert.model, "gradient_checkpointing")
                and self.gemma_expert.model.gradient_checkpointing
                and self.training
            ) or (hasattr(self, "gradient_checkpointing") and self.gradient_checkpointing and self.training)

            # 如果在训练模式下，强制启用梯度检查点
            if self.training and hasattr(self.gemma_expert.model, "gradient_checkpointing"):
                if not self.gemma_expert.model.gradient_checkpointing:
                    print("Forcing gradient checkpointing to be enabled for Gemma expert model")
                    self.gemma_expert.model.gradient_checkpointing = True
                use_gradient_checkpointing = True

            # 调试信息（仅打印一次）
            if hasattr(self, "_debug_gc_printed") and not self._debug_gc_printed:
                print(f"Gemma expert model gradient checkpointing: {use_gradient_checkpointing}")
                print(f"Model training mode: {self.training}")
                print(
                    f"Gemma expert model has gradient_checkpointing attr: {hasattr(self.gemma_expert.model, 'gradient_checkpointing')}"
                )
                if hasattr(self.gemma_expert.model, "gradient_checkpointing"):
                    print(
                        f"Gemma expert model gradient_checkpointing value: {self.gemma_expert.model.gradient_checkpointing}"
                    )
                self._debug_gc_printed = True

            # 定义完整的层计算函数（用于梯度检查点）
            def compute_layer_complete(layer_idx, inputs_embeds, attention_mask, position_ids, adarms_cond):
                models = [self.paligemma.language_model, self.gemma_expert.model]

                # 收集两个模型的查询、键、值状态
                query_states = []
                key_states = []
                value_states = []
                gates = []
                for i, hidden_states in enumerate(inputs_embeds):
                    layer = models[i].layers[layer_idx]
                    # 应用输入层归一化（可能使用 AdaRMS）
                    hidden_states, gate = layer.input_layernorm(hidden_states, cond=adarms_cond[i])  # noqa: PLW2901
                    gates.append(gate)

                    # 计算 Q, K, V 投影
                    input_shape = hidden_states.shape[:-1]
                    hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)
                    query_state = layer.self_attn.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                    key_state = layer.self_attn.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                    value_state = layer.self_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

                    query_states.append(query_state)
                    key_states.append(key_state)
                    value_states.append(value_state)

                # 拼接前缀和后缀的注意力状态
                query_states = torch.cat(query_states, dim=2)
                key_states = torch.cat(key_states, dim=2)
                value_states = torch.cat(value_states, dim=2)

                # 生成 RoPE 位置编码
                dummy_tensor = torch.zeros(
                    query_states.shape[0],
                    query_states.shape[2],
                    query_states.shape[-1],
                    device=query_states.device,
                    dtype=query_states.dtype,
                )
                cos, sin = self.paligemma.model.language_model.rotary_emb(dummy_tensor, position_ids)
                query_states, key_states = modeling_gemma.apply_rotary_pos_emb(
                    query_states, key_states, cos, sin, unsqueeze_dim=1
                )

                batch_size = query_states.shape[0]
                scaling = self.paligemma.language_model.layers[layer_idx].self_attn.scaling

                # 计算注意力输出
                att_output, _ = modeling_gemma.eager_attention_forward(
                    self.paligemma.language_model.layers[layer_idx].self_attn,
                    query_states,
                    key_states,
                    value_states,
                    attention_mask,
                    scaling,
                )
                # 获取当前层的 head_dim
                head_dim = self.paligemma.language_model.layers[layer_idx].self_attn.head_dim
                att_output = att_output.reshape(batch_size, -1, 1 * 8 * head_dim)

                # 处理层输出（分离前缀和后缀）
                outputs_embeds = []
                start_pos = 0
                for i, hidden_states in enumerate(inputs_embeds):
                    layer = models[i].layers[layer_idx]
                    end_pos = start_pos + hidden_states.shape[1]

                    # 确保数据类型匹配
                    if att_output.dtype != layer.self_attn.o_proj.weight.dtype:
                        att_output = att_output.to(layer.self_attn.o_proj.weight.dtype)
                    out_emb = layer.self_attn.o_proj(att_output[:, start_pos:end_pos])

                    # 第一个残差连接
                    out_emb = modeling_gemma._gated_residual(hidden_states, out_emb, gates[i])  # noqa: SLF001
                    after_first_residual = out_emb.clone()
                    out_emb, gate = layer.post_attention_layernorm(out_emb, cond=adarms_cond[i])
                    # 如果 MLP 使用 bfloat16，则转换数据类型
                    if layer.mlp.up_proj.weight.dtype == torch.bfloat16:
                        out_emb = out_emb.to(dtype=torch.bfloat16)

                    out_emb = layer.mlp(out_emb)
                    # 第二个残差连接
                    out_emb = modeling_gemma._gated_residual(after_first_residual, out_emb, gate)  # noqa: SLF001
                    outputs_embeds.append(out_emb)
                    start_pos = end_pos

                return outputs_embeds

            # 逐层处理（使用梯度检查点以节省显存）
            for layer_idx in range(num_layers):
                if use_gradient_checkpointing:
                    inputs_embeds = torch.utils.checkpoint.checkpoint(
                        compute_layer_complete,
                        layer_idx,
                        inputs_embeds,
                        attention_mask,
                        position_ids,
                        adarms_cond,
                        use_reentrant=False,
                        preserve_rng_state=False,
                    )
                else:
                    inputs_embeds = compute_layer_complete(
                        layer_idx, inputs_embeds, attention_mask, position_ids, adarms_cond
                    )

                # Old code removed - now using compute_layer_complete function above

            # 最终层归一化
            def compute_final_norms(inputs_embeds, adarms_cond):
                # 分别归一化语言主干和动作专家的输出；各自使用对应的条件，保持两个输出分支的顺序。
                outputs_embeds = []
                for i, hidden_states in enumerate(inputs_embeds):
                    out_emb, _ = models[i].norm(hidden_states, cond=adarms_cond[i])
                    outputs_embeds.append(out_emb)
                return outputs_embeds

            # 对最终归一化应用梯度检查点（如果启用）
            if use_gradient_checkpointing:
                outputs_embeds = torch.utils.checkpoint.checkpoint(
                    compute_final_norms, inputs_embeds, adarms_cond, use_reentrant=False, preserve_rng_state=False
                )
            else:
                outputs_embeds = compute_final_norms(inputs_embeds, adarms_cond)

            prefix_output = outputs_embeds[0]
            suffix_output = outputs_embeds[1]
            prefix_past_key_values = None

        return [prefix_output, suffix_output], prefix_past_key_values
