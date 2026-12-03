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

r"""Gemma 语言模型适配（基于 big_vision 的 Pi 版本）。

本模块实现了 Gemma 语言模型，用于 OpenPI 项目中的语言理解和生成任务。
支持多专家混合架构，允许 PaliGemma 主干和动作专家使用不同的配置。

主要组件：
- Config: Gemma 模型配置
- RMSNorm: RMS 归一化层
- Embedder: 词嵌入层
- Attention: 多头自注意力机制
- FeedForward: 前馈网络
- Block: Transformer 块
- Module: 完整的 Transformer 模型

Einsum 轴命名约定：
  B: batch（批次大小）
  T: query length（查询长度）
  S: k/v length（键/值长度）
  N: num query heads（查询头数）
  K: num k/v heads（键/值头数）
  G: num query heads per k/v head（每个键/值头的查询头数）
  H: head dim（头维度）
  D: d_model（模型维度/特征数）
"""

from collections.abc import Sequence
import dataclasses
from typing import Literal, TypeAlias

import einops
import flax.linen as nn
import jax
import jax.numpy as jnp

import openpi.models.lora as lora
import openpi.shared.array_typing as at
import openpi.training.sharding as sharding

# PaliGemma 词表大小
PALIGEMMA_VOCAB_SIZE = 257_152


@dataclasses.dataclass
class Config:
    # Gemma 模型配置。
    #
    # 属性:
    #     width: 模型维度（d_model）
    #     depth: Transformer 层数
    #     mlp_dim: MLP 隐藏层维度
    #     num_heads: 查询头数
    #     num_kv_heads: 键/值头数（用于 GQA）
    #     head_dim: 每个头的维度
    #     lora_configs: LoRA 配置字典，键为模块名称
    width: int
    depth: int
    mlp_dim: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    lora_configs: dict[str, lora.LoRAConfig] = dataclasses.field(default_factory=dict)


# Gemma 模型变体类型
Variant = Literal["dummy", "gemma_300m", "gemma_300m_lora", "gemma_2b", "gemma_2b_lora"]


def get_config(variant: Variant) -> Config:
    r"""获取指定 Gemma 变体的配置。

    参数:
        variant: 模型变体名称

    返回:
        对应的模型配置
    """
    if variant == "dummy":
        # 小型测试配置
        return Config(
            width=64,
            depth=4,
            mlp_dim=128,
            num_heads=8,
            num_kv_heads=1,
            head_dim=16,
        )
    if variant == "gemma_300m":
        # 311M 参数
        return Config(
            width=1024,
            depth=18,
            mlp_dim=4096,
            num_heads=8,
            num_kv_heads=1,
            head_dim=256,
        )
    if variant == "gemma_2b":
        # 2B 参数
        return Config(
            width=2048,
            depth=18,
            mlp_dim=16_384,
            num_heads=8,
            num_kv_heads=1,
            head_dim=256,
        )
    if variant == "gemma_2b_lora":
        # 2B 参数 + LoRA
        return Config(
            width=2048,
            depth=18,
            mlp_dim=16_384,
            num_heads=8,
            num_kv_heads=1,
            head_dim=256,
            lora_configs={"attn": lora.LoRAConfig(rank=16, alpha=16.0), "ffn": lora.LoRAConfig(rank=16, alpha=16.0)},
        )
    if variant == "gemma_300m_lora":
        # 311M 参数 + LoRA
        return Config(
            width=1024,
            depth=18,
            mlp_dim=4096,
            num_heads=8,
            num_kv_heads=1,
            head_dim=256,
            lora_configs={"attn": lora.LoRAConfig(rank=32, alpha=32.0), "ffn": lora.LoRAConfig(rank=32, alpha=32.0)},
        )
    raise ValueError(f"Unknown variant: {variant}")


@at.typecheck
class RMSNorm(nn.Module):
    @nn.compact
    # RMS 归一化层。
    #
    # 支持标准 RMSNorm 和自适应 RMSNorm（adaRMS），
    # 后者接受条件输入来动态调整缩放、偏移和门控。
    def __call__(self, x, cond):
        # 应用 RMS 归一化。
        #
        # 参数:
        #     x: 输入张量
        #     cond: 条件输入（用于 adaRMS），如果为 None 则使用标准 RMSNorm
        #
        # 返回:
        #     (归一化后的张量, 门控值) 元组
        dtype = x.dtype  # original dtype, could be half-precision
        # 在 float32 中计算方差以提高数值稳定性
        var = jnp.mean(jnp.square(x.astype(jnp.float32)), axis=-1, keepdims=True)
        normed_inputs = jnp.asarray(x * jnp.reciprocal(jnp.sqrt(var + 1e-06)))  # compute normalization in float32
        if cond is None:
            # 标准 RMSNorm
            scale = self.param("scale", nn.initializers.zeros_init(), (x.shape[-1]))
            normed_inputs = normed_inputs * (
                1 + scale
            )  # scale by learned parameter in float32 (matches Flax implementation)
            # 返回原始数据类型
            return normed_inputs.astype(dtype), None

        # 自适应 RMSNorm (adaRMS)
        # 从条件输入生成调制参数
        modulation = nn.Dense(x.shape[-1] * 3, kernel_init=nn.initializers.zeros, dtype=dtype)(cond)
        scale, shift, gate = jnp.split(modulation[:, None, :], 3, axis=-1)
        normed_inputs = normed_inputs * (1 + scale) + shift  # scale and shift in float32
        return normed_inputs.astype(dtype), gate


@at.typecheck
class Embedder(nn.Module):
    r"""词嵌入层。

    负责将词索引转换为嵌入向量，以及将嵌入向量解码为 logits。

    Attributes:
        vocab_size: 词表大小
        embed_dim: 嵌入维度
    """

    vocab_size: int
    embed_dim: int

    def setup(self):
        # 初始化嵌入表。
        self.input_embedding_table = self.param(
            "input_embedding",
            nn.initializers.normal(),
            (self.vocab_size, self.embed_dim),
        )

    def encode(self, x):
        # 将词索引编码为嵌入向量。
        #
        # 参数:
        #     x: 词索引张量
        #
        # 返回:
        #     嵌入向量，已乘以 sqrt(embed_dim) 进行缩放
        x = self.input_embedding_table[(x,)]
        x *= jnp.sqrt(self.embed_dim).astype(x.dtype)
        return x

    def decode(self, x):
        # 将嵌入向量解码为 logits。
        #
        # 参数:
        #     x: 嵌入向量
        #
        # 返回:
        #     logits 张量
        return jnp.dot(x, self.input_embedding_table.T)


@at.typecheck
class Attention(nn.Module):
    r"""多头自注意力层。

    支持多专家混合（MoE）配置，不同专家可以使用不同的配置。
    使用 RoPE（旋转位置编码）进行位置编码。

    Attributes:
        configs: 专家配置列表
    """

    configs: Sequence[Config]

    @nn.compact
    def __call__(self, xs, positions, attn_mask, kv_cache):
        # 执行注意力计算。
        #
        # 参数:
        #     xs: 输入张量列表，每个专家一个
        #     positions: 位置编码
        #     attn_mask: 注意力掩码
        #     kv_cache: KV 缓存（用于推理）
        #
        # 返回:
        #     (输出张量列表, 更新的 KV 缓存) 元组
        #
        # 所有专家必须共享相同的头维度、头数和键/值头数
        assert all(config.head_dim == self.configs[0].head_dim for config in self.configs)
        assert all(config.num_heads == self.configs[0].num_heads for config in self.configs)
        assert all(config.num_kv_heads == self.configs[0].num_kv_heads for config in self.configs)

        # 获取原始数据类型
        dtype = next(x.dtype for x in xs if x is not None)

        # 为每个专家计算 Q、K、V
        qkvs = []
        for i, (x, config) in enumerate(zip(xs, self.configs, strict=True)):
            if x is None:
                continue
            if config.num_kv_heads == config.num_heads:
                # 标准多头注意力（MHA）
                qkv_einsum = lora.Einsum(
                    shape=(3, config.num_heads, config.width, config.head_dim),
                    name=_name("qkv_einsum", i),
                    init_fn=nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0, 1)),
                    lora_config=config.lora_configs.get("attn"),
                )
                qkvs.append(qkv_einsum("BSD,3KDH->3BSKH", x))
            else:
                q_einsum = lora.Einsum(
                    shape=(config.num_heads, config.width, config.head_dim),
                    name=_name("q_einsum", i),
                    init_fn=nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0,)),
                    lora_config=config.lora_configs.get("attn"),
                )
                q = q_einsum("BTD,NDH->BTNH", x)
                kv_einsum = lora.Einsum(
                    shape=(2, config.num_kv_heads, config.width, config.head_dim),
                    name=_name("kv_einsum", i),
                    init_fn=nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0, 1)),
                    lora_config=config.lora_configs.get("attn"),
                )
                k, v = kv_einsum("BSD,2KDH->2BSKH", x)
                qkvs.append((q, k, v))

        # 合并所有专家的 Q、K、V
        q, k, v = (jnp.concatenate(y, axis=1) for y in zip(*qkvs, strict=True))

        # 应用 RoPE 位置编码
        q = _apply_rope(q, positions=positions)
        # 缩放因子
        q *= self.configs[0].head_dim ** -0.5

        k = _apply_rope(k, positions=positions)

        # 确保数据类型一致
        assert q.dtype == k.dtype == v.dtype == dtype

        # 更新 KV 缓存
        if kv_cache is not None:
            cache_k, cache_v = kv_cache
            k = jnp.concatenate([cache_k, k], axis=1)
            v = jnp.concatenate([cache_v, v], axis=1)

        # 重排 Q 以支持 GQA
        q = einops.rearrange(q, "B T (K G) H -> B T K G H", K=self.configs[0].num_kv_heads)
        # 计算注意力 logits
        logits = jnp.einsum("BTKGH,BSKH->BKGTS", q, k, preferred_element_type=jnp.float32)

        if attn_mask.shape != (q.shape[0], 1, q.shape[1], k.shape[1]):
            raise ValueError(
                f"Attention mask with shape {attn_mask.shape} but shapes for q and k are: {q.shape} and {k.shape}"
            )

        # big_neg = jnp.finfo(logits.dtype).min
        # 应用注意力掩码
        # 参考 gemma/modules.py
        big_neg = -2.3819763e38
        masked_logits = jnp.where(attn_mask[:, :, None, :, :], logits, big_neg)

        # Softmax 并转换回原始数据类型
        probs = jax.nn.softmax(masked_logits, axis=-1).astype(dtype)

        # 计算注意力输出
        encoded = jnp.einsum("BKGTS,BSKH->BTKGH", probs, v)
        encoded = einops.rearrange(encoded, "B T K G H -> B T (K G) H")

        # 为每个专家计算输出
        out = []
        start = 0
        for i, (x, config) in enumerate(zip(xs, self.configs, strict=True)):
            if x is not None:
                end = start + x.shape[1]
                out_einsum = lora.Einsum(
                    shape=(config.num_heads, config.head_dim, config.width),
                    name=_name("attn_vec_einsum", i),
                    init_fn=nn.initializers.lecun_normal(in_axis=(-3, -2), out_axis=-1),
                    lora_config=config.lora_configs.get("attn"),
                )
                out.append(out_einsum("BTNH,NHD->BTD", encoded[:, start:end]))
                start = end
            else:
                out.append(None)

        return out, (k, v)


@at.typecheck
class FeedForward(nn.Module):
    r"""前馈网络层。

    使用门控机制（GLU 变体）的前馈网络。

    Attributes:
        features: 输入/输出特征维度
        hidden_dim: 隐藏层维度
    """

    features: int
    hidden_dim: int

    @nn.compact
    def __call__(self, x):
        # 执行前馈网络计算。
        #
        # 参数:
        #     x: 输入张量
        #
        # 返回:
        #     输出张量
        dtype = x.dtype  # original dtype, could be half-precision
        # 门控权重，形状为 (2, features, hidden_dim)
        w_gating = self.param(
            "gating_einsum",
            nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0,)),
            (2, self.features, self.hidden_dim),
        ).astype(dtype)
        # 门控分支
        ff_gate = jnp.dot(x, w_gating[0])
        gate_value = nn.gelu(ff_gate)

        # 值分支
        ff1 = jnp.dot(x, w_gating[1])
        activations = gate_value * ff1

        # 输出投影
        w_linear = self.param(
            "linear",
            nn.initializers.lecun_normal(in_axis=-2, out_axis=-1),
            (self.hidden_dim, self.features),
        ).astype(dtype)
        outputs = jnp.dot(activations, w_linear)
        assert outputs.dtype == dtype
        return outputs


@at.typecheck
class Block(nn.Module):
    r"""Transformer 块。

    包含注意力层和前馈网络层，支持残差连接和自适应 RMSNorm。

    Attributes:
        configs: 专家配置元组
        dropout: Dropout 率
        dropout_bdims: Dropout 广播维度
    """

    configs: tuple[Config, ...]

    dropout: float = 0.0
    dropout_bdims: tuple[int, ...] = ()

    @nn.compact
    def __call__(self, xs, kv_cache, positions, attn_mask, adarms_cond, deterministic=True):  # noqa: FBT002
        # 执行 Transformer 块计算。
        #
        # 参数:
        #     xs: 输入张量列表
        #     kv_cache: KV 缓存
        #     positions: 位置编码
        #     attn_mask: 注意力掩码
        #     adarms_cond: adaRMS 条件输入
        #     deterministic: 是否确定性模式（禁用 dropout）
        #
        # 返回:
        #     (输出张量列表, 更新的 KV 缓存) 元组
        xs = sharding.activation_sharding_constraint(xs)
        drop = nn.Dropout(self.dropout, self.dropout_bdims) if self.dropout else lambda x, _: x

        attn = Attention(configs=self.configs, name="attn")

        # 注意力前的归一化
        pre_attn = []
        gates = []
        for i, x in enumerate(xs):
            if x is not None:
                x, gate = RMSNorm(name=_name("pre_attention_norm", i))(x, adarms_cond[i])  # noqa: PLW2901
            pre_attn.append(x)
            gates.append(gate if x is not None else None)

        pre_attn = sharding.activation_sharding_constraint(pre_attn)
        post_attn, kv_cache = attn(pre_attn, positions, attn_mask, kv_cache)
        post_attn = jax.tree.map(lambda x: drop(x, deterministic), post_attn)
        post_attn = sharding.activation_sharding_constraint(post_attn)
        xs = [_gated_residual(x, y, gate) for x, y, gate in zip(xs, post_attn, gates, strict=True)]
        xs = sharding.activation_sharding_constraint(xs)

        # 前馈网络
        out = []
        gates = []
        for i, (x, config) in enumerate(zip(xs, self.configs, strict=True)):
            if x is not None:
                x, gate = RMSNorm(name=_name("pre_ffw_norm", i))(x, adarms_cond[i])  # noqa: PLW2901
                x = lora.FeedForward(  # noqa: PLW2901
                    features=config.width,
                    hidden_dim=config.mlp_dim,
                    name=_name("mlp", i),
                    lora_config=config.lora_configs.get("ffn"),
                )(x)
            out.append(x)
            gates.append(gate if x is not None else None)

        out = sharding.activation_sharding_constraint(out)
        out = jax.tree.map(lambda x: drop(x, deterministic), out)
        xs = [_gated_residual(x, y, gate) for x, y, gate in zip(xs, out, gates, strict=True)]
        xs = sharding.activation_sharding_constraint(xs)

        return xs, kv_cache


# KV 缓存类型别名
KVCache: TypeAlias = tuple[at.Float[at.Array, "l b _t _k _h"], at.Float[at.Array, "l b _t _v _h"]]


@at.typecheck
class Module(nn.Module):
    r"""Transformer 模型。

    支持不同专家使用不同权重的混合架构，例如 PaliGemma 主干和动作专家。

    Attributes:
        configs: 专家配置列表
        embed_dtype: 嵌入数据类型
        dropout: Dropout 率
        dropout_bdims: Dropout 广播维度
        adarms: 是否使用 adaRMS
    """

    configs: Sequence[Config]  # list of configs, one for each expert
    embed_dtype: str

    dropout: float = 0.0
    dropout_bdims: tuple[int, ...] = ()  # Every float is dropped independently.
    adarms: bool = False

    def setup(self):
        # 初始化模型组件。
        # 所有专家必须具有相同的层数
        assert all(config.depth == self.configs[0].depth for config in self.configs)

        # 词嵌入层（仅第一个专家）
        self.embedder = Embedder(
            vocab_size=PALIGEMMA_VOCAB_SIZE,
            embed_dim=self.configs[0].width,  # embedder for first expert only
            name="embedder",
        )
        # 使用 remat 减少内存占用
        block_cls = nn.remat(
            Block,
            prevent_cse=False,
            static_argnums=(5,),  # 0=self, 6=deterministic
            policy=jax.checkpoint_policies.nothing_saveable,
        )
        # 使用 scan 实现层循环
        self.layers = nn.scan(
            block_cls,
            variable_axes={"params": 0},
            split_rngs={"params": True, "dropout": True},
            in_axes=(
                0,
                nn.broadcast,
                nn.broadcast,
                nn.broadcast,
                nn.broadcast,
            ),  # 0=kv_cache, 1=positions, 2=mask, 3=adarms_cond, 4=deterministic
            length=self.configs[0].depth,
        )(
            configs=self.configs,
            dropout=self.dropout,
            dropout_bdims=self.dropout_bdims,
        )
        # 最终的归一化层
        self.final_norms = [RMSNorm(name=_name("final_norm", i)) for i in range(len(self.configs))]

    @at.typecheck
    def embed(self, tokens: at.Int[at.Array, "b t"]) -> at.Float[at.Array, "b t d"]:
        # 将词索引嵌入为向量。
        #
        # 参数:
        #     tokens: 词索引张量
        #
        # 返回:
        #     嵌入向量
        return self.embedder.encode(tokens).astype(self.embed_dtype)

    @at.typecheck
    def __call__(
        self,
        # list of token arrays, one for each expert, or None if that expert should not be run
        embedded: Sequence[at.Float[at.Array, "b _t _d"] | None],
        positions: at.Int[at.Array, "b t"],
        mask: at.Bool[at.Array, "b t s"],
        adarms_cond: Sequence[at.Float[at.Array, "b _d"] | None] | None = None,
        *,
        kv_cache: KVCache | None = None,
        deterministic: bool = True,
    ) -> tuple[Sequence[at.Float[at.Array, "b _t _d"] | None], KVCache]:
        # 执行前向传播。
        #
        # 参数:
        #     embedded: 嵌入向量列表，每个专家一个，None 表示不运行该专家
        #     positions: 位置编码
        #     mask: 注意力掩码
        #     adarms_cond: adaRMS 条件输入
        #     kv_cache: KV 缓存
        #     deterministic: 是否确定性模式
        #
        # 返回:
        #     (输出嵌入列表, 更新的 KV 缓存) 元组
        embedded = jax.tree.map(lambda e: e.astype(self.embed_dtype), embedded)
        mask = jnp.asarray(mask)[:, None, :, :]
        if adarms_cond is None:
            adarms_cond = [None] * len(self.configs)

        embedded, kv_cache = self.layers(embedded, kv_cache, positions, mask, adarms_cond, deterministic)

        assert all(e.dtype == jnp.dtype(self.embed_dtype) for e in embedded if e is not None)

        return [
            f(e, a)[0] if e is not None else e for f, e, a in zip(self.final_norms, embedded, adarms_cond, strict=True)
        ], kv_cache

    def init(self, use_adarms: Sequence[bool]):
        r"""初始化所有参数的便捷方法。

        由于 linen 的特性，需要使用此方法来初始化所有参数。
        """
        self.embed(jnp.zeros((1, 1), dtype=jnp.int32))
        self(
            [jnp.zeros((1, 1, c.width)) for c in self.configs],
            jnp.zeros((1, len(self.configs)), dtype=jnp.int32),
            jnp.zeros((1, len(self.configs), len(self.configs)), dtype=bool),
            adarms_cond=[jnp.zeros((1, c.width)) if u else None for u, c in zip(use_adarms, self.configs, strict=True)],
        )


def _apply_rope(x, *, positions, max_wavelength=10_000):
    r"""应用 RoPE（旋转位置编码）。

    将位置编码应用于输入张量 x。

    参数:
        x: 输入张量，形状为 [B, L, H, D]
        positions: 位置索引，形状为 [B, L]
        max_wavelength: 最大波长，用于计算频率

    返回:
        应用位置编码后的张量
    """
    freq_exponents = (2.0 / x.shape[-1]) * jnp.arange(x.shape[-1] // 2, dtype=jnp.float32)
    timescale = max_wavelength**freq_exponents
    radians = positions[..., None] / timescale[None, None, :]
    radians = radians[..., None, :]
    assert radians.dtype == jnp.float32
    # radians.shape = [...,L,1,d=D/2]
    sin, cos = jnp.sin(radians), jnp.cos(radians)
    x1, x2 = jnp.split(x, 2, axis=-1)
    # 旋转矩阵乘法
    res = jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
    assert res.dtype == jnp.float32
    # 原始的 bigvision 实现允许 RoPE 提升到 float32。在推理模式下它会立即
    # 被转换回缓存数据类型（但训练模式下不会）。我认为这些都不是故意的。
    # 根据原始 DeepMind 实现以及广泛使用的 transformers 实现，这里始终转回 bfloat16 是可以的。
    return res.astype(x.dtype)


def _name(name, i):
    # 生成带后缀的参数名称。
    #
    # 第一个专家的权重不加后缀（例如 "attn"），以便无缝加载 PaliGemma 检查点。
    # 后续专家的权重加后缀（例如 "attn_1"）。
    #
    # 参数:
    #     name: 基础名称
    #     i: 专家索引
    #
    # 返回:
    #     带后缀的参数名称
    if i == 0:
        return name
    return f"{name}_{i}"


def _gated_residual(x, y, gate):
    # 应用门控残差连接。
    #
    # 如果 gate 为 None，使用标准残差连接 x + y。
    # 否则使用门控残差 x + y * gate。
    #
    # 参数:
    #     x: 输入张量
    #     y: 残差张量
    #     gate: 门控值
    #
    # 返回:
    #     残差连接结果
    assert (x is None) == (y is None)
    if x is None:
        return None
    if gate is None:
        return x + y
    return x + y * gate
