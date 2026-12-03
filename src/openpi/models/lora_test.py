# LoRA 模块测试。
#
# 本模块包含对 LoRA (Low-Rank Adaptation) 实现的单元测试，
# 验证 Einsum 和 FeedForward 模块的 LoRA 功能是否正确工作。
#
# 测试内容：
# - LoRA Einsum 参数形状验证
# - LoRA Einsum 输出一致性验证
# - LoRA FeedForward 参数形状验证
# - LoRA FeedForward 输出一致性验证
import flax.linen as nn
import jax
import jax.numpy as jnp

import openpi.models.lora as lora


def test_lora_einsum_params_shape():
    # 测试 LoRA Einsum 模块的参数形状。
    #
    # 验证：
    # 1. 不使用 LoRA 时，参数中不包含 lora_a 和 lora_b
    # 2. 使用默认轴时，LoRA 参数形状正确
    # 3. 使用自定义轴时，LoRA 参数形状正确
    shape = (3, 8, 32, 4)  # (3KDH)
    einsum = lora.Einsum(shape)
    lora0 = lora.Einsum(shape, lora_config=lora.LoRAConfig(rank=2))
    lora1 = lora.Einsum(shape, lora_config=lora.LoRAConfig(rank=2, axes=(1, 2)))

    key = jax.random.key(0)
    x = jax.random.normal(key, (8, 64, 32))  # (BSD)
    eqn = "BSD,3KDH->3BSKH"

    # 确保不使用 LoRA 时不会初始化 LoRA 参数
    params = einsum.init(key, eqn, x)
    assert "lora_a" not in params["params"]
    assert "lora_b" not in params["params"]

    # 检查默认轴是否工作正常
    # axes=(-2, -1) 表示在倒数第二和倒数第一轴上应用 LoRA
    params_lora0 = lora0.init(key, eqn, x)
    # 倒数第二轴保持，倒数第一轴变为 rank
    assert params_lora0["params"]["lora_a"].shape == (3, 8, 32, 2)
    # 倒数第二轴变为 rank，倒数第一轴保持
    assert params_lora0["params"]["lora_b"].shape == (3, 8, 2, 4)

    # 检查自定义轴是否工作正常
    # axes=(1, 2) 表示在第 1 和第 2 轴上应用 LoRA
    params_lora1 = lora1.init(key, eqn, x)
    # 第 2 轴变为 rank
    assert params_lora1["params"]["lora_a"].shape == (3, 8, 2, 4)
    # 第 1 轴变为 rank
    assert params_lora1["params"]["lora_b"].shape == (3, 2, 32, 4)


def test_lora_einsum_same_output():
    # 测试 LoRA Einsum 在零初始化时的输出一致性。
    #
    # 验证：当 LoRA 参数初始化为零时，输出应与不使用 LoRA 时相同。
    # 这是因为 LoRA 分支的输出为零，只有基础权重起作用。
    shape = (3, 8, 32, 4)  # (3KDH)
    einsum = lora.Einsum(shape)
    # 使用零初始化，此时 LoRA 分支输出应为零
    einsum_lora = lora.Einsum(shape, lora_config=lora.LoRAConfig(rank=2, init_fn=nn.initializers.zeros))

    key = jax.random.key(0)
    x = jax.random.normal(key, (8, 64, 32))  # (BSD)
    eqn = "BSD,3KDH->3BSKH"

    params = einsum.init(key, eqn, x)
    output = einsum.apply(params, eqn, x)

    params_lora = einsum_lora.init(key, eqn, x)
    output_lora = einsum_lora.apply(params_lora, eqn, x)

    # 结果应该相同，因为 LoRA 参数初始化为零
    assert jnp.allclose(output, output_lora)


def test_lora_ffn_params_shape():
    # 测试 LoRA FeedForward 模块的参数形状。
    #
    # 验证：
    # 1. 基础参数形状正确
    # 2. 使用 LoRA 时，LoRA 参数形状正确
    ffn = lora.FeedForward(features=8, hidden_dim=32)
    ffn_lora = lora.FeedForward(
        features=8,
        hidden_dim=32,
        lora_config=lora.LoRAConfig(rank=2),
    )

    key = jax.random.key(0)
    x = jax.random.normal(key, (2, 8))

    # 基础参数
    params = ffn.init(key, x)
    # 门控权重
    assert params["params"]["gating_einsum"].shape == (2, 8, 32)
    # 线性投影权重
    assert params["params"]["linear"].shape == (32, 8)

    # LoRA 参数
    params_lora = ffn_lora.init(key, x)
    # 基础门控权重
    assert params_lora["params"]["gating_einsum"].shape == (2, 8, 32)
    # 基础线性权重
    assert params_lora["params"]["linear"].shape == (32, 8)
    # LoRA 门控参数 (两个投影，每个都有 A 和 B 矩阵)
    assert params_lora["params"]["gating_einsum_lora_a"].shape == (2, 8, 2)
    assert params_lora["params"]["gating_einsum_lora_b"].shape == (2, 2, 32)
    # LoRA 线性参数
    assert params_lora["params"]["linear_lora_a"].shape == (32, 2)
    assert params_lora["params"]["linear_lora_b"].shape == (2, 8)


def test_lora_ffn_same_output():
    # 测试 LoRA FeedForward 在零初始化时的输出一致性。
    #
    # 验证：当 LoRA 参数初始化为零时，输出应与不使用 LoRA 时相同。
    ffn = lora.FeedForward(features=8, hidden_dim=32)
    ffn_lora = lora.FeedForward(
        features=8,
        hidden_dim=32,
        lora_config=lora.LoRAConfig(rank=2, init_fn=nn.initializers.zeros),
    )

    key = jax.random.key(0)
    x = jax.random.normal(key, (2, 8))

    params = ffn.init(key, x)
    output = ffn.apply(params, x)

    params_lora = ffn_lora.init(key, x)
    output_lora = ffn_lora.apply(params_lora, x)

    assert jnp.allclose(output, output_lora)
