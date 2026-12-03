# LoRA (Low-Rank Adaptation) 低秩适配模块。
#
# 本模块实现了 LoRA 技术，用于高效微调大型预训练模型。
# LoRA 通过在原始权重矩阵旁路添加低秩矩阵来实现参数高效的微调。
#
# 主要组件：
# - LoRAConfig: LoRA 配置类
# - Einsum: 支持 LoRA 的 Einsum 操作
# - FeedForward: 支持 LoRA 的前馈网络
import math
import re

import flax.linen as nn
import flax.struct as struct
import jax.numpy as jnp

import openpi.shared.array_typing as at


@struct.dataclass
class LoRAConfig:
    r"""LoRA 配置类。

    属性:
        rank: LoRA 的秩，控制低秩矩阵的维度。
        alpha: LoRA 的缩放因子，用于调节 LoRA 输出的幅度。
        init_fn: LoRA 参数的初始化函数。
        rslora: 是否启用秩稳定化 LoRA (rank-stabilized LoRA)。
        axes: 应用 LoRA 的权重轴，通常是最后两个轴。
        label: LoRA 在 Einsum 方程中使用的轴标签。
    """

    # LoRA rank.
    rank: int
    # LoRA scaling factor.
    alpha: float = 1.0
    # Initialization function for LoRA parameters.
    init_fn: nn.initializers.Initializer = nn.initializers.normal(stddev=0.01)
    # Enable rank-stabilized LoRA: https://arxiv.org/pdf/2312.03732
    rslora: bool = False
    # Axes in the weight to apply LoRA to. Should typically be the last two axes.
    axes: tuple[int, int] = (-2, -1)
    # Axis label which is used by LoRA in einsum equations. Must not be present in the original equation.
    label: str = "L"

    @property
    def scaling_value(self) -> float:
        # 计算 LoRA 的缩放值。
        #
        # Returns:
        #     LoRA 缩放值，根据是否启用 RSLoRA 使用不同公式。
        return self.alpha / math.sqrt(self.rank) if self.rslora else self.alpha / self.rank


class Einsum(nn.Module):
    r"""支持 LoRA 的 Einsum 模块。

    可作为 Gemma Einsum 的直接替代品，支持通过 LoRA 进行参数高效微调。

    属性:
        shape: 权重的形状。
        init_fn: 权重的初始化函数。
        lora_config: LoRA 配置，如果为 None 则不使用 LoRA。
    """

    # Shape of the weight.
    shape: tuple[int, ...]
    # Initialization function for the weight.
    init_fn: nn.initializers.Initializer = nn.initializers.zeros
    # If not None, apply LoRA to the weight.
    lora_config: LoRAConfig | None = None

    def setup(self):
        # 初始化模块参数。
        #
        # 设置基础权重 w，如果启用 LoRA，还初始化 LoRA 参数 w_a 和 w_b。
        self.w = self.param("w", self.init_fn, self.shape)

        if config := self.lora_config:
            # 设置 LoRA 参数
            # shape_a 和 shape_b 是低秩矩阵的形状
            shape_a, shape_b = list(self.shape), list(self.shape)
            # 在指定轴上设置秩
            shape_a[config.axes[1]] = config.rank
            shape_b[config.axes[0]] = config.rank
            self.w_a = self.param("lora_a", config.init_fn, shape_a)
            self.w_b = self.param("lora_b", config.init_fn, shape_b)

    @nn.compact
    def __call__(self, eqn: str, x):
        # 执行支持 LoRA 的 Einsum 操作。
        #
        # 参数:
        #     eqn: Einsum 方程字符串。
        #     x: 输入张量。
        #
        # 返回:
        #     Einsum 计算结果，如果启用 LoRA 则加上 LoRA 分支的输出。
        dtype = x.dtype  # original dtype, could be half-precision
        # 基础 Einsum 计算
        result = jnp.einsum(eqn, x, self.w.astype(dtype))

        if config := self.lora_config:
            # 构建 LoRA 的 Einsum 方程
            eqn_a, eqn_b = self._make_lora_eqns(eqn)
            # LoRA 分支计算: x @ w_a @ w_b
            lora = jnp.einsum(eqn_a, x, self.w_a.astype(dtype))
            lora = jnp.einsum(eqn_b, lora, self.w_b.astype(dtype))
            # 合并基础结果和 LoRA 输出
            result = result + lora * config.scaling_value

        return result

    def _make_lora_eqns(self, eqn: str) -> tuple[str, str]:
        # 构建 LoRA 的 Einsum 方程。
        #
        # 将原始 Einsum 方程转换为两个低秩矩阵乘法的方程。
        #
        # 参数:
        #     eqn: 原始 Einsum 方程，格式为 "lhs,rhs->out"。
        #
        # 返回:
        #     元组 (eqn_a, eqn_b)，分别是两个低秩矩阵的 Einsum 方程。
        if "L" in eqn:
            raise ValueError(f"L already in eqn: {eqn}")
        if not (m := re.match("(.*),(.*)->(.*)", eqn)):
            raise ValueError(f"Unsupported einsum eqn: {eqn}")
        lhs, rhs, out = m.groups()

        assert self.lora_config is not None
        # 获取 LoRA 作用的两个轴的标签
        a_label, b_label = (rhs[x] for x in self.lora_config.axes)
        label = self.lora_config.label

        # 构建第一个 Einsum 方程: 输入与 w_a 相乘
        a_rhs = rhs.replace(b_label, label)
        a_out = out.replace(b_label, label)
        eqn_a = f"{lhs},{a_rhs}->{a_out}"

        # 构建第二个 Einsum 方程: 中间结果与 w_b 相乘
        b_rhs = rhs.replace(a_label, label)
        eqn_b = f"{a_out},{b_rhs}->{out}"

        return eqn_a, eqn_b


class FeedForward(nn.Module):
    r"""支持 LoRA 的前馈网络模块。

    实现了带门控机制的前馈网络，支持通过 LoRA 微调门控和线性投影参数。

    属性:
        features: 输入/输出特征维度。
        hidden_dim: 隐藏层维度。
        lora_config: LoRA 配置，如果为 None 则不使用 LoRA。
    """

    features: int
    hidden_dim: int
    # If not None, apply LoRA to the weight.
    lora_config: LoRAConfig | None = None

    def setup(self):
        # 初始化前馈网络参数。
        #
        # 设置门控权重和线性投影权重，如果启用 LoRA 还初始化 LoRA 参数。
        # 门控权重: 形状为 (2, features, hidden_dim)
        # 两个投影分别用于门控和值
        self.w_gating = self.param(
            "gating_einsum",
            nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0,)),
            (2, self.features, self.hidden_dim),
        )
        # 输出线性投影权重
        self.w_linear = self.param(
            "linear",
            nn.initializers.lecun_normal(in_axis=-2, out_axis=-1),
            (self.hidden_dim, self.features),
        )
        self.w_gating_lora = None
        self.w_linear_lora = None
        if self.lora_config:
            # TODO: follow up with a simplified init_fn api.
            # 设置 LoRA 参数
            # TODO: 后续简化 init_fn API
            # 门控权重的 LoRA 参数
            self.w_gating_lora = (
                self.param("gating_einsum_lora_a", self.lora_config.init_fn, (2, self.features, self.lora_config.rank)),
                self.param(
                    "gating_einsum_lora_b", self.lora_config.init_fn, (2, self.lora_config.rank, self.hidden_dim)
                ),
            )
            # 线性投影权重的 LoRA 参数
            self.w_linear_lora = (
                self.param("linear_lora_a", self.lora_config.init_fn, (self.hidden_dim, self.lora_config.rank)),
                self.param("linear_lora_b", self.lora_config.init_fn, (self.lora_config.rank, self.features)),
            )

    @nn.compact
    def __call__(self, x):
        # 执行前馈网络计算。
        #
        # 参数:
        #     x: 输入张量，形状为 (..., features)。
        #
        # 返回:
        #     输出张量，形状为 (..., features)。
        dtype = x.dtype  # original dtype, could be half-precision
        # 门控分支计算
        ff_gate = self._dot(
            x,
            self.w_gating[0],
            None if self.w_gating_lora is None else (self.w_gating_lora[0][0], self.w_gating_lora[1][0]),
        )
        gate_value = nn.gelu(ff_gate)

        # 值分支计算
        ff1 = self._dot(
            x,
            self.w_gating[1],
            None if self.w_gating_lora is None else (self.w_gating_lora[0][1], self.w_gating_lora[1][1]),
        )
        activations = gate_value * ff1

        # 输出投影
        outputs = self._dot(activations, self.w_linear, self.w_linear_lora)
        assert outputs.dtype == dtype
        return outputs

    def _dot(self, x: at.Array, w: at.Array, lora_weights: tuple[at.Array, at.Array] | None) -> at.Array:
        # 执行带可选 LoRA 的矩阵乘法。
        #
        # 参数:
        #     x: 输入张量。
        #     w: 基础权重矩阵。
        #     lora_weights: LoRA 权重元组 (w_a, w_b)，如果为 None 则不使用 LoRA。
        #
        # 返回:
        #     矩阵乘法结果。
        base = jnp.dot(x, w.astype(x.dtype))
        if lora_weights is None:
            return base
        # 添加 LoRA 输出: x @ w_a @ w_b
        return base + jnp.dot(jnp.dot(x, lora_weights[0].astype(x.dtype)), lora_weights[1].astype(x.dtype))
