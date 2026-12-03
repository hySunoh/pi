# 优化器模块。
#
# 本模块提供了学习率调度和优化器配置的实现，包括:
# - 余弦衰减学习率调度（带预热）
# - 逆平方根衰减学习率调度
# - AdamW 优化器
# - SGD 优化器
#
# 所有配置类都遵循协议模式，便于扩展和替换。
#
# This module provides implementations of learning rate schedules and optimizer configurations, including:
import dataclasses
from typing import Protocol, runtime_checkable

import jax.numpy as jnp
import optax

import openpi.shared.array_typing as at


@runtime_checkable
class LRScheduleConfig(Protocol):
    # 学习率调度配置协议。
    #
    # 所有学习率调度配置都必须实现此协议。
    def create(self) -> optax.Schedule: ...


@dataclasses.dataclass(frozen=True)
class CosineDecaySchedule(LRScheduleConfig):
    r"""带预热的余弦衰减学习率调度。

    学习率从预热阶段的初始值逐渐上升到峰值，然后按照余弦函数衰减到最终值。

    Args:
        warmup_steps: 预热步数
        peak_lr: 峰值学习率
        decay_steps: 衰减步数
        decay_lr: 最终学习率
    """

    warmup_steps: int = 1_000
    peak_lr: float = 2.5e-5
    decay_steps: int = 30_000
    decay_lr: float = 2.5e-6

    def create(self) -> optax.Schedule:
        # 创建余弦衰减学习率调度。
        #
        # Returns:
        #     optax.Schedule 学习率调度对象
        return optax.warmup_cosine_decay_schedule(
            # 预热阶段初始值
            init_value=self.peak_lr / (self.warmup_steps + 1),
            # 峰值学习率
            peak_value=self.peak_lr,
            # 预热步数
            warmup_steps=self.warmup_steps,
            # 衰减步数
            decay_steps=self.decay_steps,
            # 最终学习率
            end_value=self.decay_lr,
        )


@dataclasses.dataclass(frozen=True)
class RsqrtDecaySchedule(LRScheduleConfig):
    r"""带预热的逆平方根衰减学习率调度。

    学习率从预热阶段的初始值逐渐上升到峰值，然后按照逆平方根函数衰减。

    Args:
        warmup_steps: 预热步数
        peak_lr: 峰值学习率
        timescale: 时间尺度，控制衰减速度
    """

    warmup_steps: int = 1_000
    peak_lr: float = 5e-5
    timescale: float = 10_000

    def create(self) -> optax.Schedule:
        # 创建逆平方根衰减学习率调度。
        #
        # Returns:
        #     optax.Schedule 学习率调度对象
        return optax.join_schedules(
            [
                # 预热阶段：线性增长
                optax.linear_schedule(
                    init_value=self.peak_lr / (self.warmup_steps + 1),
                    end_value=self.peak_lr,
                    transition_steps=self.warmup_steps,
                ),
                # 衰减阶段：逆平方根衰减
                lambda step: self.peak_lr / jnp.sqrt((self.timescale + step) / self.timescale),
            ],
            # 在预热步数处切换调度
            [self.warmup_steps],
        )


@runtime_checkable
class OptimizerConfig(Protocol):
    # 优化器配置协议。
    #
    # 所有优化器配置都必须实现此协议。
    def create(
        self,
        lr: optax.ScalarOrSchedule,
        weight_decay_mask: at.PyTree | None = None,
    ) -> optax.GradientTransformation: ...


@dataclasses.dataclass(frozen=True)
class AdamW(OptimizerConfig):
    r"""AdamW 优化器配置。

    AdamW 是 Adam 优化器的变体，将权重衰减与梯度更新分离。

    Args:
        b1: 一阶矩估计的指数衰减率
        b2: 二阶矩估计的指数衰减率
        eps: 数值稳定性的小常数
        weight_decay: 权重衰减系数
        clip_gradient_norm: 梯度裁剪的最大范数
    """

    b1: float = 0.9
    b2: float = 0.95
    eps: float = 1e-8
    # 改为 0 可能会导致某些原因内存不足，所以我们设置为一个可忽略的值
    weight_decay: float = 1e-10
    clip_gradient_norm: float = 1.0

    def create(
        self,
        lr: optax.ScalarOrSchedule,
        weight_decay_mask: at.PyTree | None = None,
    ) -> optax.GradientTransformation:
        # 创建 AdamW 优化器。
        #
        # Args:
        #     lr: 学习率或学习率调度
        #     weight_decay_mask: 权重衰减掩码，用于选择应用权重衰减的参数
        #
        # Returns:
        #     optax.GradientTransformation 优化器转换对象
        tx = optax.adamw(
            lr, b1=self.b1, b2=self.b2, eps=self.eps, weight_decay=self.weight_decay, mask=weight_decay_mask
        )

        # 应用梯度裁剪
        return optax.chain(optax.clip_by_global_norm(self.clip_gradient_norm), tx)


@dataclasses.dataclass(frozen=True)
class SGD(OptimizerConfig):
    r"""SGD 优化器配置。

    随机梯度下降优化器，可选带动量。

    Args:
        lr: 学习率
        momentum: 动量系数
        nesterov: 是否使用 Nesterov 动量
    """

    lr: float = 5e-5
    momentum: float = 0.9
    nesterov: bool = False

    def create(
        self,
        lr: optax.ScalarOrSchedule,
        weight_decay_mask: at.PyTree | None = None,
    ) -> optax.GradientTransformation:
        # 创建 SGD 优化器。
        #
        # Args:
        #     lr: 学习率或学习率调度
        #     weight_decay_mask: 权重衰减掩码（SGD 不支持权重衰减）
        #
        # Returns:
        #     optax.GradientTransformation 优化器转换对象
        #
        # Raises:
        #     AssertionError: 如果提供了权重衰减掩码
        assert weight_decay_mask is None, "Weight decay is not supported for SGD"
        return optax.sgd(lr, momentum=self.momentum, nesterov=self.nesterov)


def create_optimizer(
    optimizer: OptimizerConfig, lr_schedule: LRScheduleConfig, weight_decay_mask: at.PyTree | None = None
) -> optax.GradientTransformation:
    # 创建优化器。
    #
    # 根据优化器配置和学习率调度创建完整的优化器。
    #
    # Args:
    #     optimizer: 优化器配置
    #     lr_schedule: 学习率调度配置
    #     weight_decay_mask: 权重衰减掩码
    #
    # Returns:
    #     optax.GradientTransformation 优化器转换对象
    lr = lr_schedule.create()
    return optimizer.create(lr, weight_decay_mask=weight_decay_mask)
