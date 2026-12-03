# Pi0 PyTorch 实现模块
#
# 本模块实现了 Pi0 (Physical Intelligence Zero) 模型的 PyTorch 版本。
# Pi0 是一个基于流的扩散策略模型，用于机器人控制任务。
#
# 主要组件：
# 1. PI0Pytorch 类: 主模型类，实现基于流的动作生成
# 2. 辅助函数: 位置编码、Beta 分布采样、注意力掩码构建等
#
# 技术细节：
# - 使用流匹配 (Flow Matching) 进行动作生成
# - 基于 PaliGemma+Expert 架构处理多模态输入
# - 支持 pi05 变体（使用 AdaRMS）和标准 pi0
# - 使用欧拉方法进行 ODE 采样
# - 支持梯度检查点以节省显存
#
# 示例用法：
#     >>> config = PI0Config(paligemma_variant="gemma_2b", action_expert_variant="gemma_2b")
#     >>> model = PI0Pytorch(config)
#     >>>
#     >>> # 训练前向传播
#     >>> loss = model.forward(observation, actions)
#     >>>
#     >>> # 推理采样
#     >>> actions = model.sample_actions(device, observation, num_steps=10)
import logging
import math

import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F  # noqa: N812

import openpi.models.gemma as _gemma
from openpi.models_pytorch.gemma_pytorch import PaliGemmaWithExpertModel
import openpi.models_pytorch.preprocessing_pytorch as _preprocessing


def get_safe_dtype(target_dtype, device_type):
    r"""获取给定设备类型的安全数据类型。

    CPU 不支持 bfloat16，在这种情况下使用 float32 替代。

    参数:
        target_dtype: 目标数据类型
        device_type: 设备类型 ("cpu" 或 "cuda")

    返回:
        安全的数据类型
    """
    if device_type == "cpu":
        # CPU 不支持 bfloat16，使用 float32 替代
        if target_dtype == torch.bfloat16:
            return torch.float32
        if target_dtype == torch.float64:
            return torch.float64
    return target_dtype


def create_sinusoidal_pos_embedding(
    time: torch.tensor, dimension: int, min_period: float, max_period: float, device="cpu"
) -> Tensor:
    r"""计算用于标量位置的正弦-余弦位置编码向量。

    这种编码方式常用于扩散模型中的时间步编码。

    参数:
        time: 时间步张量，形状为 (batch_size,)
        dimension: 编码维度（必须是偶数）
        min_period: 最小周期
        max_period: 最大周期
        device: 计算设备

    返回:
        位置编码张量，形状为 (batch_size, dimension)
    """
    if dimension % 2 != 0:
        raise ValueError(f"dimension ({dimension}) must be divisible by 2")

    if time.ndim != 1:
        raise ValueError("The time tensor is expected to be of shape `(batch_size, )`.")

    dtype = get_safe_dtype(torch.float64, device.type)
    # 在对数空间中均匀分布的频率
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=device)
    period = min_period * (max_period / min_period) ** fraction

    # 计算外积
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = scaling_factor[None, :] * time[:, None]
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)


def sample_beta(alpha, beta, bsize, device):
    # 从 Beta 分布中采样时间步。
    #
    # Beta 分布用于生成偏向某些值的时间步，有助于训练稳定性。
    #
    # 参数:
    #     alpha: Beta 分布的 alpha 参数
    #     beta: Beta 分布的 beta 参数
    #     bsize: 批量大小
    #     device: 计算设备
    #
    # 返回:
    #     采样的时间步张量，形状为 (bsize,)
    alpha_t = torch.as_tensor(alpha, dtype=torch.float32, device=device)
    beta_t = torch.as_tensor(beta, dtype=torch.float32, device=device)
    dist = torch.distributions.Beta(alpha_t, beta_t)
    return dist.sample((bsize,))


def make_att_2d_masks(pad_masks, att_masks):
    r"""从 big_vision 复制。

    Token 可以关注到具有累积 mask_ar 小于或等于它们自己的有效输入 token。
    这样 `mask_ar` int[B, N] 可用于设置几种类型的注意力，例如：

      [[1 1 1 1 1 1]]: 纯因果注意力。

      [[0 0 0 1 1 1]]: prefix-lm 注意力。前 3 个 token 可以互相关注，
          后 3 个 token 具有因果注意力。第一个条目也可以是 1 而不改变行为。

      [[1 0 1 0 1 0 0 1 0 0]]: 4 个块之间的因果注意力。一个块的 token
          可以关注所有之前的块和同一块中的所有 token。

    参数:
      pad_masks: bool[B, N] 如果是输入部分则为 true，如果是填充则为 false。
      att_masks: int32[B, N] mask 在不应该依赖的先前 token 位置为 1，
        在与前一个 token 共享相同注意力掩码的位置为 0。
    """
    if att_masks.ndim != 2:
        raise ValueError(att_masks.ndim)
    if pad_masks.ndim != 2:
        raise ValueError(pad_masks.ndim)

    # 累积和用于确定每个位置的注意力范围
    cumsum = torch.cumsum(att_masks, dim=1)
    # 构建 2D 注意力掩码：cumsum[i] <= cumsum[j] 表示位置 j 可以关注位置 i
    att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
    # 填充掩码：有效位置之间的注意力
    pad_2d_masks = pad_masks[:, None, :] * pad_masks[:, :, None]
    return att_2d_masks & pad_2d_masks


class PI0Pytorch(nn.Module):
    # Pi0 模型的 PyTorch 实现。
    #
    # Pi0 是一个基于流的扩散策略模型，使用 PaliGemma+Expert 架构
    # 处理视觉-语言输入并生成机器人动作。
    #
    # 主要特点：
    # - 使用流匹配 (Flow Matching) 学习目标
    # - 支持 pi05 变体（AdaRMS 条件归一化）
    # - 使用欧拉方法进行动作采样（ODE 求解）
    # - 支持梯度检查点以节省显存
    # - 编译优化 (torch.compile) 以提高推理速度
    #
    # 属性:
    #     config: 模型配置
    #     paligemma_with_expert: PaliGemma+Expert 组合模型
    #     action_in_proj: 动作输入投影层
    #     action_out_proj: 动作输出投影层
    #
    # 示例:
    #     >>> config = PI0Config(pi05=False, action_horizon=50, action_dim=32)
    #     >>> model = PI0Pytorch(config)
    #     >>>
    #     >>> # 训练
    #     >>> loss = model(observation, actions)
    #     >>>
    #     >>> # 推理
    #     >>> actions = model.sample_actions(device, observation, num_steps=10)
    def __init__(self, config):
        # 初始化 PI0Pytorch 模型。
        #
        # 参数:
        #     config: PI0Config 配置对象，包含模型架构参数
        super().__init__()
        self.config = config
        self.pi05 = config.pi05

        # 获取 PaliGemma 和动作专家配置
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)

        # 初始化 PaliGemma+Expert 组合模型
        self.paligemma_with_expert = PaliGemmaWithExpertModel(
            paligemma_config,
            action_expert_config,
            use_adarms=[False, True] if self.pi05 else [False, False],
            precision=config.dtype,
        )

        # 动作投影使用 config.action_dim，保留当前配置的动作维度。
        # 动作投影层：将动作空间映射到模型隐藏维度
        self.action_in_proj = nn.Linear(config.action_dim, action_expert_config.width)
        self.action_out_proj = nn.Linear(action_expert_config.width, config.action_dim)

        # 根据变体初始化时间/状态处理层
        if self.pi05:
            # pi05 变体：使用时间 MLP 生成 AdaRMS 条件
            self.time_mlp_in = nn.Linear(action_expert_config.width, action_expert_config.width)
            self.time_mlp_out = nn.Linear(action_expert_config.width, action_expert_config.width)
        else:
            # 标准 pi0：处理状态和动作时间信息
            self.state_proj = nn.Linear(config.action_dim, action_expert_config.width)
            self.action_time_mlp_in = nn.Linear(2 * action_expert_config.width, action_expert_config.width)
            self.action_time_mlp_out = nn.Linear(action_expert_config.width, action_expert_config.width)

        # 设置矩阵乘法精度并编译采样函数以提高性能
        torch.set_float32_matmul_precision("high")
        # 仅在配置启用时编译采样函数，并使用配置指定的编译模式。
        if config.pytorch_compile_mode is not None:
            self.sample_actions = torch.compile(self.sample_actions, mode=config.pytorch_compile_mode)

        # 初始化梯度检查点标志
        self.gradient_checkpointing_enabled = False

        # 检查 transformers_replace 是否正确安装
        msg = "transformers_replace is not installed correctly. Please install it with `uv pip install transformers==4.53.2` and `cp -r ./src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/`."
        try:
            from transformers.models.siglip import check

            if not check.check_whether_transformers_replace_is_installed_correctly():
                raise ValueError(msg)
        except ImportError:
            raise ValueError(msg) from None

    def gradient_checkpointing_enable(self):
        r"""启用梯度检查点以优化内存使用。

        梯度检查点通过在前向传播时重新计算激活值而不是存储它们来节省显存。
        """
        self.gradient_checkpointing_enabled = True
        self.paligemma_with_expert.paligemma.language_model.gradient_checkpointing = True
        self.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing = True
        self.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = True

        logging.info("Enabled gradient checkpointing for PI0Pytorch model")

    def gradient_checkpointing_disable(self):
        r"""禁用梯度检查点。
        """
        self.gradient_checkpointing_enabled = False
        self.paligemma_with_expert.paligemma.language_model.gradient_checkpointing = False
        self.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing = False
        self.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = False

        logging.info("Disabled gradient checkpointing for PI0Pytorch model")

    def is_gradient_checkpointing_enabled(self):
        r"""检查是否启用了梯度检查点。
        """
        return self.gradient_checkpointing_enabled

    def _apply_checkpoint(self, func, *args, **kwargs):
        r"""辅助方法：如果启用了梯度检查点，则应用它。

        参数:
            func: 要执行的函数
            *args, **kwargs: 函数参数

        返回:
            函数执行结果（可能经过梯度检查点包装）
        """
        if self.gradient_checkpointing_enabled and self.training:
            return torch.utils.checkpoint.checkpoint(
                func, *args, use_reentrant=False, preserve_rng_state=False, **kwargs
            )
        return func(*args, **kwargs)

    def _prepare_attention_masks_4d(self, att_2d_masks):
        r"""辅助方法：为 transformer 准备 4D 注意力掩码。

        将 2D 注意力掩码扩展为 4D 格式，并转换为负无穷掩码值。

        参数:
            att_2d_masks: 2D 注意力掩码，形状为 (batch, seq_len, seq_len)

        返回:
            4D 注意力掩码，形状为 (batch, 1, seq_len, seq_len)
        """
        att_2d_masks_4d = att_2d_masks[:, None, :, :]
        return torch.where(att_2d_masks_4d, 0.0, -2.3819763e38)

    def _preprocess_observation(self, observation, *, train=True):
        r"""辅助方法：预处理观察数据。

        参数:
            observation: 观察对象，包含图像、状态等信息
            train: 是否为训练模式（影响数据增强）

        返回:
            元组：(images, image_masks, tokenized_prompt, tokenized_prompt_mask, state)
        """
        observation = _preprocessing.preprocess_observation_pytorch(observation, train=train)
        return (
            list(observation.images.values()),
            list(observation.image_masks.values()),
            observation.tokenized_prompt,
            observation.tokenized_prompt_mask,
            observation.state,
        )

    def sample_noise(self, shape, device):
        # 采样高斯噪声。
        #
        # 参数:
        #     shape: 噪声张量的形状
        #     device: 计算设备
        #
        # 返回:
        #     标准正态分布的噪声张量
        return torch.normal(
            mean=0.0,
            std=1.0,
            size=shape,
            dtype=torch.float32,
            device=device,
        )

    def sample_time(self, bsize, device):
        # 采样扩散时间步。
        #
        # 使用 Beta 分布采样，偏向较小的时间值，有助于训练稳定性。
        #
        # 参数:
        #     bsize: 批量大小
        #     device: 计算设备
        #
        # 返回:
        #     时间步张量，值在 [0.001, 1.0] 范围内
        time_beta = sample_beta(1.5, 1.0, bsize, device)
        time = time_beta * 0.999 + 0.001
        return time.to(dtype=torch.float32, device=device)

    def embed_prefix(
        self, images, img_masks, lang_tokens, lang_masks
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""使用 SigLIP 和嵌入层将图像和语言 token 嵌入，为 PaliGemma transformer 处理做准备。

        参数:
            images: 图像张量列表，每个形状为 (batch, channels, height, width)
            img_masks: 图像掩码列表
            lang_tokens: 语言 token IDs，形状为 (batch, seq_len)
            lang_masks: 语言掩码

        返回:
            元组：(embs, pad_masks, att_masks)
            - embs: 拼接的嵌入，形状为 (batch, total_seq_len, hidden_dim)
            - pad_masks: 填充掩码
            - att_masks: 注意力掩码
        """
        embs = []
        pad_masks = []
        att_masks = []

        # 处理图像
        for img, img_mask in zip(images, img_masks, strict=True):

            def image_embed_func(img):
                # 单路图像 [B, 3, H, W] 编成 patch token [B, N_patch, H_vlm]，供前缀注意力使用。
                return self.paligemma_with_expert.embed_image(img)

            # 使用梯度检查点嵌入图像（如果启用）
            img_emb = self._apply_checkpoint(image_embed_func, img)

            bsize, num_img_embs = img_emb.shape[:2]

            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))

            # 图像 token 之间使用全注意力
            att_masks += [0] * num_img_embs

        # 处理语言 token
        def lang_embed_func(lang_tokens):
            lang_emb = self.paligemma_with_expert.embed_language_tokens(lang_tokens)
            lang_emb_dim = lang_emb.shape[-1]
            # 缩放嵌入
            return lang_emb * math.sqrt(lang_emb_dim)

        lang_emb = self._apply_checkpoint(lang_embed_func, lang_tokens)

        embs.append(lang_emb)
        pad_masks.append(lang_masks)

        # 图像和语言之间使用全注意力
        num_lang_embs = lang_emb.shape[1]
        att_masks += [0] * num_lang_embs

        # 拼接所有嵌入和掩码
        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)

        # 扩展注意力掩码到批次维度
        bsize = pad_masks.shape[0]
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return embs, pad_masks, att_masks

    def embed_suffix(self, state, noisy_actions, timestep):
        r"""将状态、噪声动作、时间步嵌入，为 Expert Gemma 处理做准备。

        参数:
            state: 机器人状态，形状为 (batch, state_dim)
            noisy_actions: 噪声动作，形状为 (batch, action_horizon, action_dim)
            timestep: 扩散时间步，形状为 (batch,)

        返回:
            元组：(embs, pad_masks, att_masks, adarms_cond)
        """
        embs = []
        pad_masks = []
        att_masks = []

        if not self.pi05:
            # 标准 pi0：嵌入状态
            if self.state_proj.weight.dtype == torch.float32:
                state = state.to(torch.float32)

            # Embed state
            def state_proj_func(state):
                # 状态 [B, D] 投影成专家隐藏向量 [B, H_expert]，调用处再增加一个 token 维。
                return self.state_proj(state)

            state_emb = self._apply_checkpoint(state_proj_func, state)

            embs.append(state_emb[:, None, :])
            bsize = state_emb.shape[0]
            device = state_emb.device

            state_mask = torch.ones(bsize, 1, dtype=torch.bool, device=device)
            pad_masks.append(state_mask)

            # 图像和语言输入不关注状态或动作
            att_masks += [1]

        # 使用正弦-余弦位置编码嵌入时间步
        time_emb = create_sinusoidal_pos_embedding(
            timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0, device=timestep.device
        )
        time_emb = time_emb.type(dtype=timestep.dtype)

        # 使用 MLP 融合时间步和动作信息
        def action_proj_func(noisy_actions):
            # 把每个动作向量从 D 维映射到专家隐藏维；[B, T, D] -> [B, T, H_expert]。
            return self.action_in_proj(noisy_actions)

        action_emb = self._apply_checkpoint(action_proj_func, noisy_actions)

        if not self.pi05:
            # 标准 pi0：拼接动作和时间嵌入
            time_emb = time_emb[:, None, :].expand_as(action_emb)
            action_time_emb = torch.cat([action_emb, time_emb], dim=2)

            # 应用 MLP 层
            def mlp_func(action_time_emb):
                # π0 将时间向量复制到各动作位置，再把拼接后的 2×隐藏维压回专家隐藏维。
                x = self.action_time_mlp_in(action_time_emb)
                x = F.silu(x)  # swish == silu
                return self.action_time_mlp_out(x)

            action_time_emb = self._apply_checkpoint(mlp_func, action_time_emb)
            adarms_cond = None
        else:
            # pi05：时间 MLP 用于 AdaRMS
            def time_mlp_func(time_emb):
                # π0.5 的时间条件保持 [B, H_expert]，通过 AdaRMS 调节专家层，不增加动作 token 数。
                x = self.time_mlp_in(time_emb)
                x = F.silu(x)  # swish == silu
                x = self.time_mlp_out(x)
                return F.silu(x)

            time_emb = self._apply_checkpoint(time_mlp_func, time_emb)
            action_time_emb = action_emb
            adarms_cond = time_emb

        # 添加到输入 token
        embs.append(action_time_emb)

        bsize, action_time_dim = action_time_emb.shape[:2]
        action_time_mask = torch.ones(bsize, action_time_dim, dtype=torch.bool, device=timestep.device)
        pad_masks.append(action_time_mask)

        # 图像、语言和状态输入不关注动作 token
        att_masks += [1] + ([0] * (self.config.action_horizon - 1))

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return embs, pad_masks, att_masks, adarms_cond

    def forward(self, observation, actions, noise=None, time=None) -> Tensor:
        r"""执行完整的训练前向传播并计算损失。

        使用流匹配 (Flow Matching) 目标函数：
        - 在时间 t，状态为 x_t = t * noise + (1-t) * actions
        - 目标速度为 u_t = noise - actions
        - 模型预测速度 v_t
        - 损失为 MSE(u_t, v_t)

        参数:
            observation: 观察对象，包含图像、状态、语言提示等
            actions: 真实动作，形状为 (batch, action_horizon, action_dim)
            noise: 可选的噪声张量（如果为 None 则采样）
            time: 可选的时间步张量（如果为 None 则采样）

        返回:
            损失张量，形状为 (batch_size, num_steps, num_motors)
        """
        # 这里 T=action_horizon，D=config.action_dim；动作维度由配置/数据变换确定，模型不会自行选择机器人。
        # 输出损失覆盖 [B, T, D]；最终送控制器前的维度截取、反归一化和动作语义由对应策略负责。
        images, img_masks, lang_tokens, lang_masks, state = self._preprocess_observation(observation, train=True)

        # 采样噪声（如果未提供）
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)

        # 采样时间步（如果未提供）
        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        # 计算流匹配状态：x_t = t * noise + (1-t) * actions
        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        # 目标速度
        u_t = noise - actions

        # 嵌入前缀（图像+语言）和后缀（状态+动作）
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(state, x_t, time)
        # 转换为 bfloat16（如果模型使用）
        if (
            self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
            == torch.bfloat16
        ):
            suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
            prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

        # 拼接前缀和后缀的填充掩码和注意力掩码
        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)

        # 构建 2D 注意力掩码
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1

        # 准备 4D 注意力掩码
        att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

        # 前向传播函数（用于梯度检查点）
        def forward_func(prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond):
            # 前缀是图像/语言，后缀是状态/动作；联合注意力后只保留后缀输出用于预测动作速度。
            (_, suffix_out), _ = self.paligemma_with_expert.forward(
                attention_mask=att_2d_masks_4d,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, suffix_embs],
                use_cache=False,
                adarms_cond=[None, adarms_cond],
            )
            return suffix_out

        suffix_out = self._apply_checkpoint(
            forward_func, prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond
        )

        # 提取动作相关的输出
        # 按 token 轴取最后 T 个动作位置，排除前面的状态 token；不是在这里裁剪机器人动作维度。
        suffix_out = suffix_out[:, -self.config.action_horizon :]
        suffix_out = suffix_out.to(dtype=torch.float32)

        # 输出投影（预测速度）
        def action_out_proj_func(suffix_out):
            # 从专家隐藏维回到 D 维，预测流匹配速度 v_t；单次前向的 v_t 还不是最终动作。
            return self.action_out_proj(suffix_out)

        v_t = self._apply_checkpoint(action_out_proj_func, suffix_out)

        # 计算流匹配损失
        return F.mse_loss(u_t, v_t, reduction="none")

    @torch.no_grad()
    def sample_actions(self, device, observation, noise=None, num_steps=10) -> Tensor:
        r"""执行完整的推理前向传播并计算动作。

        使用欧拉方法求解 ODE：
        从 t=1（纯噪声）积分到 t=0（动作）

        参数:
            device: 计算设备
            observation: 观察对象
            noise: 可选的初始噪声（如果为 None 则采样）
            num_steps: ODE 求解步数

        返回:
            生成的动作，形状为 (batch_size, action_horizon, action_dim)
        """
        # action_horizon（例如 50）表示一次生成多少个动作；num_steps（例如 10）表示求解 ODE 迭代多少次。
        # 每次 ODE 迭代同时更新整个 [B, T, D] 动作块；本方法只返回动作，实际执行多少步由控制端决定。
        bsize = observation.state.shape[0]
        if noise is None:
            actions_shape = (bsize, self.config.action_horizon, self.config.action_dim)
            noise = self.sample_noise(actions_shape, device)

        images, img_masks, lang_tokens, lang_masks, state = self._preprocess_observation(observation, train=False)

        # 嵌入前缀并计算图像和语言的 KV 缓存
        # 这里的prefix指的是图像和语言组成的前缀序列
        # pad_mask:标记这个位置的token是否有效
        # att_mask:标记注意力分组边界, 再通过累加生成组号，同组之间可以互相关注，后面的组可以关注前面的组
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        # 给每个样本生成2d的掩码
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

        # 将掩码扩充一个维度 注意力头的维度
        prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks)
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001

        # 计算前缀的 KV 缓存
        _, past_key_values = self.paligemma_with_expert.forward(
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )

        # 欧拉积分参数
        # 训练插值 t=1 对应噪声、t=0 对应动作，因此推理用负步长，从噪声向动作方向积分。
        dt = -1.0 / num_steps
        dt = torch.tensor(dt, dtype=torch.float32, device=device)

        # 从纯噪声开始
        x_t = noise
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        # 欧拉积分循环
        while time >= -dt / 2:
            expanded_time = time.expand(bsize)
            v_t = self.denoise_step(
                state,
                prefix_pad_masks,
                past_key_values,
                x_t,
                expanded_time,
            )

            # 欧拉步进：使用新张量赋值代替原地操作
            x_t = x_t + dt * v_t
            time += dt
        return x_t

    def denoise_step(
        self,
        state,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
    ):
        r"""在给定时间步应用一步去噪。

        参数:
            state: 机器人状态
            prefix_pad_masks: 前缀的填充掩码
            past_key_values: 前缀的 KV 缓存
            x_t: 当前噪声状态
            timestep: 当前时间步

        返回:
            预测的速度 v_t
        """
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(state, x_t, timestep)

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]

        # 前缀填充掩码扩展
        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)

        # 后缀注意力掩码
        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)

        # 组合前缀和后缀的注意力掩码
        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        # 计算位置 IDs
        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        # 准备注意力掩码
        full_att_2d_masks_4d = self._prepare_attention_masks_4d(full_att_2d_masks)
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"  # noqa: SLF001

        # 执行专家模型前向传播
        outputs_embeds, _ = self.paligemma_with_expert.forward(
            attention_mask=full_att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=False,
            adarms_cond=[None, adarms_cond],
        )

        # 提取并投影输出
        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self.config.action_horizon :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        return self.action_out_proj(suffix_out)
