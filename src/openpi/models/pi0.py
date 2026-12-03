# Pi0 模型实现。
#
# 本模块实现了 Pi0 模型，这是一个基于流匹配的扩散模型，用于机器人动作生成。
# 模型架构包括：
# - PaliGemma 视觉-语言主干（Gemma + SigLIP）
# - 动作专家（独立的 Gemma 配置）
# - 流匹配扩散过程
#
# 主要特点：
# - 支持 Pi0 和 Pi05 两种变体
# - 使用流匹配进行动作生成
# - 支持 KV 缓存加速推理
# - 使用 adaRMSNorm（Pi05）或标准 MLP 注入时间步信息
import logging

import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
from openpi.models import pi0_config
import openpi.models.gemma as _gemma
import openpi.models.siglip as _siglip
from openpi.shared import array_typing as at

logger = logging.getLogger("openpi")


def make_attn_mask(input_mask, mask_ar):
    r"""创建注意力掩码（改编自 big_vision）。

    Token 可以 attend 到有效的输入 token，这些 token 的累积 mask_ar
    小于或等于它们自己的。这样 `mask_ar` bool[?B, N] 可以用于设置多种
    注意力类型：

    [[1 1 1 1 1 1]]: 纯因果注意力
    [[0 0 0 1 1 1]]: prefix-lm 注意力。前 3 个 token 可以互相 attend，
        后 3 个 token 有因果注意力。
    [[1 0 1 0 1 0 0 1 0 0]]: 4 个块之间的因果注意力。块内的 token 可以
        attend 到所有之前的块和同一块内的所有 token。

    参数:
        input_mask: bool[B, N]，True 表示是输入的一部分，False 表示填充
        mask_ar: bool[B, N]，True 表示前面的 token 不能依赖它，
            False 表示与前一个 token 共享相同的注意力掩码

    返回:
        注意力掩码张量
    """
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)
    cumsum = jnp.cumsum(mask_ar, axis=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    return jnp.logical_and(attn_mask, valid_mask)


@at.typecheck
def posemb_sincos(
    pos: at.Real[at.Array, " b"], embedding_dim: int, min_period: float, max_period: float
) -> at.Float[at.Array, "b {embedding_dim}"]:
    r"""计算正弦-余弦位置编码向量。

    用于标量位置（如流匹配时间步）的位置编码。

    参数:
        pos: 位置张量，形状为 [B]
        embedding_dim: 嵌入维度
        min_period: 最小周期
        max_period: 最大周期

    返回:
        位置编码向量，形状为 [B, embedding_dim]
    """
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")

    # 计算频率
    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = jnp.einsum(
        "i,j->ij",
        pos,
        1.0 / period * 2 * jnp.pi,
        precision=jax.lax.Precision.HIGHEST,
    )
    # 连接正弦和余弦分量
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)


class Pi0(_model.BaseModel):
    # Pi0 模型类。
    #
    # 基于流匹配的扩散模型，用于机器人动作生成。
    #
    # 架构：
    # - PaliGemma: 视觉-语言主干（包含 Gemma LLM 和 SigLIP 图像编码器）
    # - 动作投影层: 将动作映射到专家空间
    # - 时间步 MLP: 注入流匹配时间步信息
    # - 动作输出投影: 将专家输出映射回动作空间
    #
    # 属性:
    #     pi05: 是否为 Pi05 模式
    #     PaliGemma: 视觉-语言模型
    #     action_in_proj: 动作输入投影
    #     time_mlp_in/time_mlp_out: Pi05 的时间步 MLP
    #     state_proj: Pi0 的状态投影
    #     action_time_mlp_in/action_time_mlp_out: Pi0 的时间步+动作 MLP
    #     action_out_proj: 动作输出投影
    #     deterministic: 是否确定性模式
    def __init__(self, config: pi0_config.Pi0Config, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        self.pi05 = config.pi05
        # 获取 Gemma 配置
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)
        # TODO: rewrite gemma in NNX. For now, use bridge.
        # TODO: 将 Gemma 重写为 NNX。目前使用 bridge。
        # 创建 Gemma LLM（支持多专家）
        # 创建出的llm同时管理两套权重，gemma-2b，gemma-300m 
        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                configs=[paligemma_config, action_expert_config],
                embed_dtype=config.dtype,
                adarms=config.pi05,
            )
        )
        # 延迟初始化 LLM
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False, True] if config.pi05 else [False, False])
        # 创建 SigLIP 图像编码器
        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant="So400m/14",
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        # 存储 PaliGemma 组件
        self.PaliGemma = nnx.Dict(llm=llm, img=img)
        # 动作投影层
        self.action_in_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
        if config.pi05:
            # Pi05: 使用 adaRMSNorm 注入时间步
            self.time_mlp_in = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        else:
            # Pi0: 使用 MLP 混合时间步和动作信息
            #状态投影层
            self.state_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
            # 动作和时间融合的mlp
            self.action_time_mlp_in = nnx.Linear(2 * action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        # 专家输出中的 50 个动作位置，分别做 1024 → D
        self.action_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)

        # 此属性由 model.train() 和 model.eval() 自动设置
        self.deterministic = True

    @at.typecheck
    def embed_prefix(
        self, obs: _model.Observation
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        # 嵌入前缀（图像和语言输入）。
        #
        # 将图像和语言提示嵌入为 token 序列，用于模型的前缀部分。
        #
        # 参数:
        #     obs: 观察数据
        #
        # 返回:
        #     (tokens, input_mask, ar_mask) 元组
        #     - tokens: 嵌入后的 token，形状 [B, S, emb]
        #     - input_mask: 输入掩码，形状 [B, S]
        #     - ar_mask: 自回归掩码，形状 [S]，图像和语言使用双向注意力
        # 初始化三个空列表
        input_mask = []
        ar_mask = []
        tokens = []
        # 嵌入图像
        for name in obs.images:
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)

            tokens.append(image_tokens)
            input_mask.append(
                einops.repeat(
                    obs.image_masks[name],
                    "b -> b s",
                    s=image_tokens.shape[1],
                )
            )
            # 图像 tokens 使用双向注意力（互相 attend）
            ar_mask += [False] * image_tokens.shape[1]

        # 添加语言输入（分词后的提示）
        if obs.tokenized_prompt is not None:
            tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            # 图像和语言输入之间使用双向注意力
            ar_mask += [False] * tokenized_inputs.shape[1]
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask

    @at.typecheck
    def embed_suffix(
        self, obs: _model.Observation, noisy_actions: _model.Actions, timestep: at.Float[at.Array, " b"]
    ) -> tuple[
        at.Float[at.Array, "b s emb"],
        at.Bool[at.Array, "b s"],
        at.Bool[at.Array, " s"],
        at.Float[at.Array, "b emb"] | None,
    ]:
        # 嵌入后缀（状态和动作输入）。
        #
        # 将状态和带噪声的动作嵌入为 token 序列，用于模型的后缀部分。
        # 同时注入流匹配时间步信息。
        #
        # 参数:
        #     obs: 观察数据
        #     noisy_actions: 带噪声的动作，形状 [B, action_horizon, action_dim]
        #     timestep: 流匹配时间步，形状 [B]
        #
        # 返回:
        #     (tokens, input_mask, ar_mask, adarms_cond) 元组
        #     - tokens: 嵌入后的 token
        #     - input_mask: 输入掩码
        #     - ar_mask: 自回归掩码
        #     - adarms_cond: Pi05 的 adaRMS 条件输入（Pi0 为 None）
        input_mask = []
        ar_mask = []
        tokens = []
        if not self.pi05:
            # Pi0: 添加单个状态 token
            state_token = self.state_proj(obs.state)[:, None, :]
            tokens.append(state_token)
            input_mask.append(jnp.ones((obs.state.shape[0], 1), dtype=jnp.bool_))
            # 图像/语言输入不 attend 到状态或动作
            ar_mask += [True]

        # 嵌入动作
        action_tokens = self.action_in_proj(noisy_actions)
        # 使用正弦-余弦位置编码嵌入时间步
        time_emb = posemb_sincos(timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
        if self.pi05:
            # Pi05: 时间步 MLP（用于 adaRMS）
            time_emb = self.time_mlp_in(time_emb)
            time_emb = nnx.swish(time_emb)
            time_emb = self.time_mlp_out(time_emb)
            time_emb = nnx.swish(time_emb)
            action_expert_tokens = action_tokens
            adarms_cond = time_emb
        else:
            # Pi0: 使用 MLP 混合时间步和动作信息（无 adaRMS）
            time_tokens = einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
            # 将动作token和生成进度特征（time） 在特征维度拼接
            action_time_tokens = jnp.concatenate([action_tokens, time_tokens], axis=-1)
            # 将action_time_tokens送入mlp进行融合
            action_time_tokens = self.action_time_mlp_in(action_time_tokens)
            action_time_tokens = nnx.swish(action_time_tokens)
            action_time_tokens = self.action_time_mlp_out(action_time_tokens)
            action_expert_tokens = action_time_tokens
            adarms_cond = None
        tokens.append(action_expert_tokens)
        input_mask.append(jnp.ones(action_expert_tokens.shape[:2], dtype=jnp.bool_))
        # 图像/语言/状态输入不 attend 到动作 tokens
        ar_mask += [True] + ([False] * (self.action_horizon - 1))
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask, adarms_cond

    @override
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> at.Float[at.Array, "*b ah"]:
        # 计算流匹配损失。
        #
        # 使用流匹配目标训练模型预测速度场 v_t。
        #
        # 参数:
        #     rng: 随机数生成器密钥
        #     observation: 观察数据
        #     actions:  目标 动作
        #     train: 是否为训练模式
        #
        # 返回:
        #     每个动作 token 的损失，形状 [..., action_horizon]
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)

        batch_shape = actions.shape[:-2]
        # 采样纯噪声的动作
        noise = jax.random.normal(noise_rng, actions.shape)
        # 采样时间步（Beta 分布）
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        time_expanded = time[..., None, None]
        # 计算插值
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        # 计算目标速度
        u_t = noise - actions

        # 一次完整的前向传播（前缀 + 后缀）
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, time)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
      
        (prefix_out, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond]
        )
        # 预测速度场
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

        # 返回均方误差
        return jnp.mean(jnp.square(v_t - u_t), axis=-1)

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
    ) -> _model.Actions:
        # 使用流匹配采样动作。
        #
        # 使用欧拉方法从噪声分布采样到目标分布。
        #
        # 注意：使用与扩散文献中更常见的约定，其中 t=1 是噪声，t=0 是目标分布。
        # 这与 pi0 论文相反，抱歉。
        #
        # 参数:
        #     rng: 随机数生成器密钥
        #     observation: 观察数据
        #     num_steps: 采样步数
        #     noise: 初始噪声（如果为 None 则随机采样）
        #
        # 返回:
        #     采样的动作，形状 [B, action_horizon, action_dim]
        observation = _model.preprocess_observation(None, observation, train=False)
        # note that we use the convention more common in diffusion literature, where t=1 is noise and t=0 is the target
        # distribution. yes, this is the opposite of the pi0 paper, and I'm sorry.
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

        # 前缀的前向传播
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        # 保存前缀前向传播的kv_cache
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

        def step(carry):
            # 单步欧拉积分。
            x_t, time = carry
            # 后缀嵌入
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
                observation, x_t, jnp.broadcast_to(time, batch_size)
            )
            # 后缀注意力掩码（后缀 token 如何互相 attend）
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            # 前缀注意力掩码（后缀 token 如何 attend 到前缀 token）
            prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            # 合并掩码（后缀 token 如何 attend 到完整的前缀 + 后缀序列）
            full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
            assert full_attn_mask.shape == (
                batch_size,
                suffix_tokens.shape[1],
                prefix_tokens.shape[1] + suffix_tokens.shape[1],
            )
            # 位置编码
            positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1

            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=positions,
                kv_cache=kv_cache, # 传入的是前缀算好的kv cache
                adarms_cond=[None, adarms_cond],
            )
            assert prefix_out is None
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

            return x_t + dt * v_t, time + dt

        def cond(carry):
            # 循环条件。
            x_t, time = carry
            # 对浮点误差鲁棒
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return x_0
