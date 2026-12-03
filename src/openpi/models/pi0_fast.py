# Pi0-FAST 模型实现。
#
# 本模块实现了 Pi0-FAST（Flow-based Action Sequence Transformer）模型，
# 这是一个自回归模型，用于机器人动作生成。
#
# 与 Pi0（流匹配扩散模型）不同，FAST 使用离散 token 自回归地生成动作序列。
#
# 主要特点：
# - 使用 FAST 分词器将动作离散化
# - 自回归生成动作 token
# - 支持 KV 缓存加速推理
# - 前缀使用双向注意力，后缀使用因果注意力
import dataclasses
import logging
from typing import Any

import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
import openpi.models.gemma_fast as _gemma
import openpi.models.siglip as _siglip
from openpi.shared import array_typing as at
import openpi.shared.nnx_utils as nnx_utils

logger = logging.getLogger("openpi")

# PaliGemma 的 EOS token
PALIGEMMA_EOS_TOKEN = 1


def make_attn_mask(input_mask, mask_ar):
    r"""创建注意力掩码（改编自 big_vision）。

    Token 可以 attend 到有效的输入 token，这些 token 的累积 mask_ar
    小于或等于它们自己的。

    参数:
        input_mask: bool[B, N]，True 表示是输入的一部分，False 表示填充
        mask_ar: bool[?B, N]，True 表示前面的 token 不能依赖它

    返回:
        注意力掩码张量
    """
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)
    cumsum = jnp.cumsum(mask_ar, axis=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    return jnp.logical_and(attn_mask, valid_mask)


@jax.vmap
def left_to_right_align(x, input_mask, attn_mask):
    r"""将输入从左对齐转换为右对齐。

    由于使用了 vmap，这作用于单个样本（而非批次级别）。

    参数:
        x: 输入张量，形状 [L, D]
        input_mask: 输入掩码，形状 [L]
        attn_mask: 注意力掩码，形状 [L, L]

    返回:
        右对齐后的 (x, input_mask, attn_mask)
    """
    # Due to vmap, this is operating in a single example (not batch level).
    assert x.ndim == 2
    assert input_mask.ndim == 1
    assert attn_mask.ndim == 2
    assert x.shape[0] == input_mask.shape[0]
    assert attn_mask.shape[0] == attn_mask.shape[1], attn_mask.shape
    # 计算有效序列长度
    seqlen = jnp.max(input_mask * jnp.arange(input_mask.shape[0])) + 1
    # 向右滚动
    x = jnp.roll(x, -seqlen, axis=0)
    input_mask = jnp.roll(input_mask, -seqlen, axis=0)
    attn_mask = jnp.roll(attn_mask, -seqlen, axis=(0, 1))
    return x, input_mask, attn_mask


def put_along_last_axis(arr, indices, values):
    r"""类似于 np.put_along_axis(..., axis=-1)，因为 JAX 缺少这个函数。

    参数:
        arr: 目标数组
        indices: 索引
        values: 要放置的值

    返回:
        更新后的数组
    """
    assert arr.ndim == indices.ndim == values.ndim, (arr.ndim, indices.ndim, values.ndim)
    onehot = jax.nn.one_hot(indices, arr.shape[-1], dtype=values.dtype)
    put_mask = jnp.einsum("...i,...in->...n", jnp.ones(values.shape, jnp.int32), onehot)
    put_values = jnp.einsum("...i,...in->...n", values, onehot)
    return jnp.where(put_mask, put_values, arr)


@dataclasses.dataclass(frozen=True)
class Pi0FASTConfig(_model.BaseModelConfig):
    # Pi0-FAST 模型配置。
    #
    # 属性:
    #     dtype: 模型数据类型
    #     paligemma_variant: PaliGemma 模型变体
    #     action_dim: 动作空间维度
    #     action_horizon: 动作序列长度
    #     max_token_len: 分词后提示的最大长度
    #     fast_model_tokenizer: FAST 分词器
    #     fast_model_tokenizer_kwargs: FAST 分词器的关键字参数
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"

    # Set the model specific defaults.
    action_dim: int = 32
    action_horizon: int = 32
    max_token_len: int = 250

    # Tokenizer for the fast model.
    fast_model_tokenizer: Any | None = None
    # Keyword arguments for the fast model tokenizer.
    fast_model_tokenizer_kwargs: dict[str, Any] | None = None

    @property
    @override
    def model_type(self) -> _model.ModelType:
        # 返回模型类型。
        return _model.ModelType.PI0_FAST

    @override
    def create(self, rng: at.KeyArrayLike) -> "Pi0FAST":
        # 创建 Pi0FAST 模型实例。
        return Pi0FAST(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        # 返回模型的输入规格。
        #
        # 参数:
        #     batch_size: 批次大小
        #
        # 返回:
        #     (observation_spec, action_spec) 元组
        image_spec = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)

        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images={
                    "base_0_rgb": image_spec,
                    "base_1_rgb": image_spec,
                    "wrist_0_rgb": image_spec,
                },
                image_masks={
                    "base_0_rgb": image_mask_spec,
                    "base_1_rgb": image_mask_spec,
                    "wrist_0_rgb": image_mask_spec,
                },
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
                token_ar_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                token_loss_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.bool_),
            )
        action_spec = jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)

        return observation_spec, action_spec

    def get_freeze_filter(self) -> nnx.filterlib.Filter:
        r"""返回基于模型配置的冻结过滤器。

        用于 LoRA 训练时确定哪些参数需要冻结。

        返回:
            NNX 过滤器
        """
        if "lora" in self.paligemma_variant:
            return nnx.All(nnx_utils.PathRegex(".*llm.*"), nnx.Not(nnx_utils.PathRegex(".*lora.*")))
        return nnx.Nothing


class Pi0FAST(_model.BaseModel):
    # Pi0-FAST 模型类。
    #
    # 自回归模型，用于机器人动作生成。
    #
    # 架构：
    # - PaliGemma: 视觉-语言主干（包含 Gemma LLM 和 SigLIP 图像编码器）
    # - 自回归生成动作 token
    #
    # 属性:
    #     PaliGemma: 视觉-语言模型
    def __init__(self, config: Pi0FASTConfig, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        # TODO: rewrite gemma in NNX. For now, use bridge.
        # TODO: 将 Gemma 重写为 NNX。目前使用 bridge。
        # 创建 Gemma LLM
        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                **paligemma_config,
                embed_dtype=config.dtype,
                cache_dtype=config.dtype,
            )
        )
        llm.lazy_init(rngs=rngs, method="init")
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
        self.PaliGemma = nnx.Dict(llm=llm, img=img)

    @at.typecheck
    def embed_inputs(
        self, obs: _model.Observation
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Int[at.Array, "b s"]]:
        # 嵌入输入（图像和语言）。
        #
        # 将图像和语言提示嵌入为 token 序列。
        #
        # 参数:
        #     obs: 观察数据
        #
        # 返回:
        #     (token_embeddings, input_mask, ar_mask) 元组
        input_mask = []
        ar_mask = []
        token_embeddings = []
        # 嵌入图像
        for name in obs.images:
            image_token_embeddings, _ = self.PaliGemma.img(obs.images[name], train=False)

            token_embeddings.append(image_token_embeddings)
            input_mask.append(
                einops.repeat(
                    obs.image_masks[name],
                    "b -> b s",
                    s=image_token_embeddings.shape[1],
                )
            )
            # 图像 tokens 互相 attend（双向注意力）
            ar_mask.append(0 * input_mask[-1])

        # 添加分词后的输入
        assert obs.tokenized_prompt is not None, "Tokenized prompt is required"
        assert obs.tokenized_prompt_mask is not None, "Tokenized prompt mask is required"
        assert obs.token_ar_mask is not None, "Token auto-regressive mask is required"
        tokenized_inputs_embeddings = self.PaliGemma.llm(obs.tokenized_prompt, embed_only=True)
        token_embeddings.append(tokenized_inputs_embeddings)
        input_mask.append(obs.tokenized_prompt_mask)
        ar_mask.append(obs.token_ar_mask)

        # return embeddings, input mask, and ar mask
        return (
            jnp.concatenate(token_embeddings, axis=1),
            jnp.concatenate(input_mask, axis=1),
            jnp.concatenate(ar_mask, axis=1),
        )

    @override
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> at.Float[at.Array, "*b ah"]:
        # 计算交叉熵损失。
        #
        # 预测下一个 token，使用交叉熵损失。
        #
        # 参数:
        #     rng: 随机数生成器密钥
        #     observation: 观察数据
        #     actions: 动作（用于生成目标 token）
        #     train: 是否为训练模式
        #
        # 返回:
        #     每个样本的损失
        observation = _model.preprocess_observation(
            rng, observation, train=train, image_keys=list(observation.images.keys())
        )

        # 计算输入：一次完整的前向传播
        input_token_embeddings, input_mask, ar_mask = self.embed_inputs(observation)
        attn_mask = make_attn_mask(input_mask, ar_mask)

        # 计算 one-hot 目标：预测下一个 token，因此将输入 tokens 移动一位
        targets = jax.nn.one_hot(
            observation.tokenized_prompt[:, 1:],
            self.PaliGemma.llm.module.vocab_size,
        )

        # 每个输入预测下一个 token，因此不输入最后一个 token
        pre_logits, _, _ = self.PaliGemma.llm(
            embedded_prefix=input_token_embeddings[:, :-1],
            mask=attn_mask[:, :-1, :-1],
            return_prelogits=True,
        )

        # 仅解码目标 token 的 logits 以节省内存
        # （解码矩阵很大，因为它是 seq_len x vocab_size 的稠密层）
        logits, _ = self.PaliGemma.llm(
            pre_logits=pre_logits[:, -targets.shape[1] :],
        )
        logp = jax.nn.log_softmax(logits, axis=-1)

        # 在 token 目标上计算 CE 损失
        assert observation.token_loss_mask is not None, "Token loss mask is required"
        loss_mask = observation.token_loss_mask[:, 1:]
        token_pplx = jnp.sum(targets * logp, axis=-1)
        return -jnp.sum(token_pplx * loss_mask, axis=-1) / jnp.clip(jnp.sum(loss_mask, -1), 1)

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        max_decoding_steps: int | at.Int[at.Array, ""] = 256,
        temperature: float = 0.0,
    ) -> _model.Actions:
        # TODO: this is a hack to get the image keys.
        # 自回归采样动作。
        #
        # 使用 KV 缓存高效地自回归生成动作 token。
        #
        # 参数:
        #     rng: 随机数生成器密钥
        #     observation: 观察数据
        #     max_decoding_steps: 最大解码步数
        #     temperature: 采样温度（0.0 表示贪婪采样）
        #
        # 返回:
        #     采样的动作 tokens，形状 [B, max_decoding_steps]
        #
        # TODO: 这是获取图像键的 hack
        observation = _model.preprocess_observation(
            None, observation, train=False, image_keys=list(observation.images.keys())
        )

        # 嵌入输入
        prefix_token_embeddings, prefix_mask, prefix_ar_mask = self.embed_inputs(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)

        # 将所有输入 token 序列右对齐
        prefix_token_embeddings, prefix_mask, prefix_attn_mask = left_to_right_align(
            prefix_token_embeddings, prefix_mask, prefix_attn_mask
        )
        prefill_size = prefix_token_embeddings.shape[1]
        prefill_len = jnp.sum(prefix_mask, axis=-1)
        prefix_start = prefill_size - prefill_len

        # 首先用前缀的前向传播填充 KV 缓存
        # 将注意力掩码填充到 KV 缓存的大小（prefill_size + max_decoding_steps）
        prefix_attn_mask = jnp.pad(prefix_attn_mask, ((0, 0), (0, 0), (0, max_decoding_steps)))
        prefix_positions = jnp.cumsum(prefix_mask, axis=-1) - 1
        prefix_logits, kv_cache, _ = self.PaliGemma.llm(
            embedded_prefix=prefix_token_embeddings, mask=prefix_attn_mask, positions=prefix_positions, decode=True
        )

        # 准备解码——最后一个 logit 解码第一个 token
        last_logit = prefix_logits[:, -1:]
        output_tokens = jnp.zeros((last_logit.shape[0], max_decoding_steps))

        def step(carry):
            # 单步解码。
            rng, last_logit, output_tokens, cache, _, step = carry

            # 从最后一个 logit 采样 token
            # 为此步骤分割 RNG
            rng, rng_step = jax.random.split(rng)
            token = jax.lax.cond(
                temperature > 0.0,
                lambda _: jax.random.categorical(rng_step, last_logit / temperature, axis=-1),
                lambda _: jnp.argmax(last_logit, axis=-1),
                operand=None,
            )
            output_tokens = put_along_last_axis(output_tokens, jnp.broadcast_to(step, (token.shape[0], 1)), token)

            # 检查早期停止——如果所有批次元素都有 EOS token 则停止
            has_eos = jnp.any(token == PALIGEMMA_EOS_TOKEN, axis=-1)
            all_eos = jnp.all(has_eos)

            # 解码一步
            token_embedding = self.PaliGemma.llm(token, embed_only=True)
            positions = prefill_len[:, None] + step + 1
            mask = jnp.logical_and(
                jnp.arange(prefill_size + max_decoding_steps)[None, None, :] >= prefix_start[:, None, None],
                jnp.arange(prefill_size + max_decoding_steps)[None, None, :]
                < (jnp.broadcast_to(prefill_size + step + 1, (prefix_start.shape[0], 1, 1))),
            )
            last_logit, kv_cache, _ = self.PaliGemma.llm(
                embedded_prefix=token_embedding, mask=mask, positions=positions, decode=True, kv_cache=cache
            )

            return rng, last_logit, output_tokens, kv_cache, all_eos, step + 1

        def cond(carry):
            # 循环条件。
            _, _, _, _, all_eos, step = carry
            return (~all_eos) & (step < max_decoding_steps)

        # 使用 lax.while_loop 以便可以 jit 整个解码循环
        _, _, output_tokens, _, _, _ = jax.lax.while_loop(
            cond, step, (rng, last_logit, output_tokens, kv_cache, False, 0)
        )
        return output_tokens
