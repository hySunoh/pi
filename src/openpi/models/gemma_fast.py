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

r"""
Gemma FAST 模型实现（基于 big_vision）。

本模块实现了适用于 FAST（Flow-based Action Sequence Transformer）
自回归策略的 Gemma 模型。与标准 Gemma 相比，FAST 版本进行了修改以支持 NNX 兼容性。

主要组件：
- get_config: 获取模型配置
- Einsum: Einsum 操作模块
- RMSNorm: RMS 归一化
- Embedder: 词嵌入层
- Attention: 多头自注意力（支持 KV 缓存）
- Block: Transformer 块
- Module: 完整的 Gemma 模型
"""

import dataclasses
from typing import Literal, TypeAlias

import einops
import flax.linen as nn
import jax
import jax.numpy as jnp
import ml_collections

import openpi.models.lora as lora
import openpi.shared.array_typing as at

# Gemma FAST 模型变体
Variant = Literal["gemma_2b", "gemma_2b_lora"]


def get_config(variant):
    r"""获取指定 Gemma 变体的配置。

    参数:
        variant: 模型变体名称

    返回:
        ml_collections.ConfigDict 配置对象
    """
    if variant == "gemma_2b":
        return ml_collections.ConfigDict(
            {
                "variant": variant,
                "width": 2048,
                "depth": 18,
                "mlp_dim": 16_384,
                "num_heads": 8,
                "num_kv_heads": 1,
                "head_dim": 256,
                "norm_eps": 1e-6,
                "vocab_size": 257_152,
                "scan": True,
                "remat_policy": "nothing_saveable",
            }
        )
    if variant == "gemma_2b_lora":
        # 2B 参数 + LoRA
        return ml_collections.ConfigDict(
            {
                "variant": variant,
                "width": 2048,
                "depth": 18,
                "mlp_dim": 16_384,
                "num_heads": 8,
                "num_kv_heads": 1,
                "head_dim": 256,
                "norm_eps": 1e-6,
                "vocab_size": 257_152,
                "scan": True,
                "remat_policy": "nothing_saveable",
                "lora_configs": {
                    "attn": lora.LoRAConfig(rank=16, alpha=16.0),
                    "ffn": lora.LoRAConfig(rank=16, alpha=16.0),
                },
            }
        )
    raise ValueError(f"Unknown variant: {variant}")


@at.typecheck
class Einsum(nn.Module):
    # Einsum 操作模块。
    #
    # 属性:
    #     shape: 权重形状
    shape: tuple[int, ...]

    @nn.compact
    def __call__(self, eqn, x):
        # 执行 Einsum 操作。
        #
        # 参数:
        #     eqn: Einsum 方程
        #     x: 输入张量
        #
        # 返回:
        #     Einsum 结果
        dtype = x.dtype  # original dtype, could be half-precision
        w = self.param("w", nn.initializers.zeros_init(), self.shape).astype(dtype)
        return jnp.einsum(eqn, x, w)


@at.typecheck
class RMSNorm(nn.Module):
    @nn.compact
    # RMS 归一化层。
    def __call__(self, x):
        # 应用 RMS 归一化。
        #
        # 参数:
        #     x: 输入张量
        #
        # 返回:
        #     归一化后的张量
        dtype = x.dtype  # original dtype, could be half-precision
        scale = self.param("scale", nn.initializers.zeros_init(), (x.shape[-1]))
        # 在 float32 中计算方差以提高数值稳定性
        var = jnp.mean(jnp.square(x.astype(jnp.float32)), axis=-1, keepdims=True)
        normed_inputs = jnp.asarray(x * jnp.reciprocal(jnp.sqrt(var + 1e-06)))  # compute normalization in float32
        normed_inputs = normed_inputs * (
            1 + scale
        )  # scale by learned parameter in float32 (matches Flax implementation)
        # 返回原始数据类型
        return normed_inputs.astype(dtype)


@at.typecheck
class Embedder(nn.Module):
    r"""词嵌入层。

    属性:
        vocab_size: 词表大小
        embed_dim: 嵌入维度
    """

    vocab_size: int
    embed_dim: int

    def setup(self):
        # 初始化嵌入表。
        self.input_embedding_table = self.param(
            "input_embedding",
            nn.initializers.zeros_init(),
            (self.vocab_size, self.embed_dim),
        )

    def encode(self, x):
        # 将词索引编码为嵌入向量。
        #
        # 参数:
        #     x: 词索引张量
        #
        # 返回:
        #     嵌入向量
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
    r"""多头自注意力层（支持 KV 缓存）。

    属性:
        num_heads: 查询头数
        num_kv_heads: 键/值头数
        features: 特征维度
        head_dim: 头维度
        cache_dtype: 缓存数据类型
        lora_config: LoRA 配置
    """

    num_heads: int
    num_kv_heads: int
    features: int
    head_dim: int

    cache_dtype: str | None = None

    lora_config: lora.LoRAConfig | None = None

    def setup(self):
        # 初始化注意力参数。
        if self.num_kv_heads == self.num_heads:
            # 标准多头注意力
            self.qkv_einsum = lora.Einsum(
                shape=(3, self.num_heads, self.features, self.head_dim),
                name="qkv_einsum",
                init_fn=nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0, 1)),
                lora_config=self.lora_config,
            )
        else:
            self.q_einsum = lora.Einsum(
                shape=(self.num_heads, self.features, self.head_dim),
                name="q_einsum",
                init_fn=nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0,)),
                lora_config=self.lora_config,
            )
            self.kv_einsum = lora.Einsum(
                shape=(2, self.num_kv_heads, self.features, self.head_dim),
                name="kv_einsum",
                init_fn=nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0, 1)),
                lora_config=self.lora_config,
            )
        self.attn_vec_einsum = lora.Einsum(
            shape=(self.num_heads, self.head_dim, self.features),
            name="attn_vec_einsum",
            init_fn=nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0,)),
            lora_config=self.lora_config,
        )

    def _init_cache(self, k, v, cache_size):
        r"""初始化 KV 缓存。

        参数:
            k: 初始键张量
            v: 初始值张量
            cache_size: 缓存大小

        返回:
            (索引, 键缓存, 值缓存) 元组
        """
        prefill_len = k.shape[1]
        pad_width = ((0, 0), (0, cache_size - prefill_len), (0, 0), (0, 0))
        cache_dtype = self.cache_dtype or k.dtype
        # 填充缓存
        k_cache = jnp.pad(k.astype(cache_dtype), pad_width)
        v_cache = jnp.pad(v.astype(cache_dtype), pad_width)
        idx = jnp.zeros((k.shape[0],), dtype=jnp.int32) + prefill_len
        return idx, k_cache, v_cache

    def _update_cache(self, k, v, idx, k_cache, v_cache):
        r"""更新 KV 缓存。

        参数:
            k: 新的键张量
            v: 新的值张量
            idx: 当前索引
            k_cache: 键缓存
            v_cache: 值缓存

        返回:
            (更新后的索引, 更新后的键缓存, 更新后的值缓存) 元组
        """
        assert k.shape[1] == 1, "Only support kv-cache updates of length 1"
        indices = (0, idx[0], 0, 0)
        cache_dtype = self.cache_dtype or k.dtype
        # 动态更新缓存切片
        k_new = jax.lax.dynamic_update_slice(k_cache, k.astype(cache_dtype), indices)
        v_new = jax.lax.dynamic_update_slice(v_cache, v.astype(cache_dtype), indices)
        idx_new = idx + 1
        return idx_new, k_new, v_new

    @nn.compact
    def __call__(self, x, positions, attn_mask, kv_cache, decode, deterministic=True):  # noqa: FBT002
        # 执行注意力计算。
        #
        # 参数:
        #     x: 输入张量
        #     positions: 位置编码
        #     attn_mask: 注意力掩码
        #     kv_cache: KV 缓存
        #     decode: 是否使用解码模式（KV 缓存）
        #     deterministic: 是否确定性模式
        #
        # 返回:
        #     (注意力输出, 更新的 KV 缓存) 元组
        dtype = x.dtype  # original dtype, could be half-precision
        if self.num_kv_heads == self.num_heads:
            q, k, v = self.qkv_einsum("BSD,3KDH->3BSKH", x)
        else:
            q = self.q_einsum("BTD,NDH->BTNH", x)
            k, v = self.kv_einsum("BSD,2KDH->2BSKH", x)

        # 应用 RoPE 位置编码
        q = _apply_rope(q, positions=positions)
        # 缩放因子
        q *= self.head_dim**-0.5

        # 应用 RoPE 位置编码
        k = _apply_rope(k, positions=positions)

        # 初始化或更新 KV 缓存
        if kv_cache is None:
            idx, k_cache, v_cache = self._init_cache(k, v, attn_mask.shape[-1])
        else:
            idx, k_cache, v_cache = kv_cache
            idx, k_cache, v_cache = self._update_cache(k, v, idx, k_cache, v_cache)

        k, v = k_cache, v_cache
        kv_cache = (idx, k_cache, v_cache)

        # 重排 Q 以支持 GQA
        q = einops.rearrange(q, "B T (K G) H -> B T K G H", K=self.num_kv_heads)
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

        probs = jax.nn.softmax(masked_logits, axis=-1).astype(dtype)

        # 计算注意力输出
        encoded = jnp.einsum("BKGTS,BSKH->BTKGH", probs, v)
        encoded = einops.rearrange(encoded, "B T K G H -> B T (K G) H")
        return self.attn_vec_einsum("BTNH,NHD->BTD", encoded), kv_cache


@at.typecheck
class Block(nn.Module):
    r"""Transformer 块。

    属性:
        num_heads: 头数
        num_kv_heads: 键/值头数
        embed_dim: 嵌入维度
        head_dim: 头维度
        hidden_dim: 隐藏层维度
        dropout: Dropout 率
        dropout_bdims: Dropout 广播维度
        cache_dtype: 缓存数据类型
        lora_configs: LoRA 配置
    """

    num_heads: int
    num_kv_heads: int
    embed_dim: int
    head_dim: int
    hidden_dim: int

    dropout: float = 0.0
    dropout_bdims: tuple[int, ...] = ()
    cache_dtype: str | None = None
    lora_configs: ml_collections.ConfigDict = dataclasses.field(default_factory=ml_collections.ConfigDict)

    def setup(self):
        # 初始化块组件。
        self.pre_attention_norm = RMSNorm()
        self.attn = Attention(
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            features=self.embed_dim,
            head_dim=self.head_dim,
            cache_dtype=self.cache_dtype,
            lora_config=self.lora_configs.get("attn"),
        )
        self.pre_ffw_norm = RMSNorm()
        self.mlp = lora.FeedForward(
            features=self.embed_dim, hidden_dim=self.hidden_dim, name="mlp", lora_config=self.lora_configs.get("ffn")
        )
        if self.dropout:
            self.drop = nn.Dropout(self.dropout, self.dropout_bdims)
        else:
            self.drop = lambda x, _: x

    def __call__(self, x, kv_cache, positions, attn_mask, decode, deterministic=True):  # noqa: FBT002
        # 执行 Transformer 块计算。
        #
        # 参数:
        #     x: 输入张量
        #     kv_cache: KV 缓存
        #     positions: 位置编码
        #     attn_mask: 注意力掩码
        #     decode: 是否解码模式
        #     deterministic: 是否确定性模式
        #
        # 返回:
        #     (输出张量, 更新的 KV 缓存) 元组
        x = nn.with_logical_constraint(x, ("act_batch", "act_len", "act_emb"))
        # 注意力子层
        inputs_normalized = self.pre_attention_norm(x)
        attn_output, kv_cache = self.attn(inputs_normalized, positions, attn_mask, kv_cache, decode, deterministic)
        attn_output = self.drop(attn_output, deterministic)
        attn_output += x
        # 前馈子层
        residual = attn_output
        attn_output = self.pre_ffw_norm(attn_output)
        outputs = self.mlp(attn_output)
        outputs = self.drop(outputs, deterministic)
        outputs = residual + outputs
        return outputs, kv_cache


# KV 缓存类型别名
KVCache: TypeAlias = tuple[at.Int[at.Array, " b"], at.Float[at.Array, "b _t _k _h"], at.Float[at.Array, "b _t _v _h"]]


@at.typecheck
class Module(nn.Module):
    r"""Gemma 模型。

    支持多种配置选项，包括扫描、重计算、LoRA 等。

    Attributes:
        variant: 模型变体
        width: 模型维度
        depth: 层数
        mlp_dim: MLP 维度
        num_heads: 头数
        num_kv_heads: 键/值头数
        head_dim: 头维度
        norm_eps: 归一化 epsilon
        vocab_size: 词表大小
        embed_dtype: 嵌入数据类型
        dropout: Dropout 率
        dropout_bdims: Dropout 广播维度
        cache_dtype: 缓存数据类型
        scan: 是否使用扫描
        remat_policy: 重计算策略
        lora_configs: LoRA 配置
    """

    variant: str

    width: int
    depth: int
    mlp_dim: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    norm_eps: float
    vocab_size: int
    embed_dtype: str

    dropout: float = 0.0
    dropout_bdims: tuple[int, ...] = ()  # Every float is dropped independently.
    cache_dtype: str | None = None

    scan: bool = False
    remat_policy: str = "none"
    lora_configs: ml_collections.ConfigDict = dataclasses.field(default_factory=ml_collections.ConfigDict)

    @nn.compact
    def __call__(
        self,
        tokens=None,
        embedded_prefix=None,
        embed_only=False,  # noqa: FBT002
        pre_logits=None,
        positions=None,
        mask=None,
        decode=False,  # noqa: FBT002
        kv_cache=None,
        deterministic=True,  # noqa: FBT002
        return_prelogits=False,  # noqa: FBT002
    ):
        r"""仅嵌入，或完整前向传播。

        参数:
            tokens: 词索引，嵌入后附加到 embedded_prefix
            embedded_prefix: 已嵌入的前缀
            embed_only: 是否仅计算嵌入
            pre_logits: 如果提供，从 pre_logits 计算 logits
            positions: 位置编码
            mask: 注意力掩码
            decode: 是否使用 KV 缓存
            kv_cache: KV 缓存
            deterministic: 是否确定性模式
            return_prelogits: 是否返回 pre_logits

        返回:
            根据参数返回 logits、嵌入或 pre_logits
        """
        out = {}

        embedder = Embedder(vocab_size=self.vocab_size, embed_dim=self.width, name="embedder")

        if pre_logits is not None:
            x = out["pre_logits"] = pre_logits
            logits = out["logits"] = embedder.decode(x)
            return logits, out

        x = []
        if embedded_prefix is not None:
            x.append(embedded_prefix)
        if tokens is not None:
            x.append(embedder.encode(tokens))

        x = jnp.concatenate(x, axis=-2)
        x = x.astype(self.embed_dtype)
        batch_size, seq_len, width = x.shape

        if embed_only:
            return x

        if decode:
            # 解码模式需要显式提供位置和掩码
            assert positions is not None and mask is not None, (  # noqa: PT018
                "Must explicitly pass positions and mask for decoding."
            )

        if positions is None:
            # 默认位置编码
            positions = jnp.arange(seq_len).astype(jnp.int32)[None, :]
        assert positions.shape[1] == x.shape[1], (positions.shape, x.shape)

        if mask is None:
            # 默认因果掩码
            mask = nn.attention.make_causal_mask(jnp.ones([batch_size, seq_len]))
        if mask.ndim == 3:
            mask = mask[:, None, :, :]
        cache_size = max(seq_len, mask.shape[-1])
        assert mask.shape == (batch_size, 1, seq_len, cache_size), mask.shape

        # 根据重计算策略选择块类
        if self.remat_policy == "none":
            block_cls = Block
        else:
            block_cls = nn.remat(
                Block,
                prevent_cse=not self.scan,
                static_argnums=(5, 6),  # 0=self, 5=decode, 6=deterministic
                policy=getattr(jax.checkpoint_policies, self.remat_policy),
            )

        block_kw = {
            "num_heads": self.num_heads,
            "head_dim": self.head_dim,
            "num_kv_heads": self.num_kv_heads,
            "embed_dim": width,
            "hidden_dim": self.mlp_dim,
            "dropout": self.dropout,
            "dropout_bdims": self.dropout_bdims,
            "cache_dtype": self.cache_dtype,
            "lora_configs": self.lora_configs,
        }
        layers = self.scope.push("layers")
        blocks = [
            nn.scan(
                block_cls,
                variable_axes={"params": 0},
                split_rngs={"params": True, "dropout": True},
                in_axes=(0, nn.broadcast, nn.broadcast, nn.broadcast, nn.broadcast),  # 0=kv_cache, 1=positions, 2=mask
                length=self.depth,
            )(parent=layers, **block_kw)
        ]
        for block in blocks:
            x, kv_cache = block(x, kv_cache, positions, mask, decode, deterministic)

        assert x.dtype == jnp.dtype(self.embed_dtype)  # Sanity check.
        out["encoded"] = x

        x = RMSNorm(name="final_norm")(x)
        out["pre_logits"] = x
        if return_prelogits:
            return x, kv_cache, out

        x = embedder.decode(x)
        out["logits"] = x

        return x, kv_cache, out

    def init(self):
        r"""初始化所有参数的便捷方法。
        """
        self(jnp.zeros((1, 1), dtype=jnp.int32))


def _apply_rope(x, *, positions, max_wavelength=10_000):
    r"""应用 RoPE（旋转位置编码）。

    参数:
        x: 输入张量，形状为 [B, L, H, D]
        positions: 位置索引，形状为 [B, L]
        max_wavelength: 最大波长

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
    return res
