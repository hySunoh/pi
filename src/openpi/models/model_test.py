# 模型测试模块。
#
# 本模块包含对 Pi0、Pi0-FAST 及其 LoRA 变体的单元测试，
# 验证模型的基本功能：
# - 模型创建
# - 损失计算
# - 动作采样
# - 参数恢复
from flax import nnx
import jax
import pytest

from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.models import pi0_fast
from openpi.shared import download
from openpi.shared import nnx_utils


def test_pi0_model():
    # 测试标准 Pi0 模型。
    #
    # 验证：
    # 1. 模型可以正常创建
    # 2. 损失计算输出形状正确
    # 3. 动作采样输出形状正确
    key = jax.random.key(0)
    config = pi0_config.Pi0Config()
    model = config.create(key)

    batch_size = 2
    obs, act = config.fake_obs(batch_size), config.fake_act(batch_size)

    # 测试损失计算
    loss = nnx_utils.module_jit(model.compute_loss)(key, obs, act)
    assert loss.shape == (batch_size, config.action_horizon)

    # 测试动作采样
    actions = nnx_utils.module_jit(model.sample_actions)(key, obs, num_steps=10)
    assert actions.shape == (batch_size, model.action_horizon, model.action_dim)


def test_pi0_lora_model():
    # 测试 Pi0 LoRA 模型。
    #
    # 验证：
    # 1. 使用 LoRA 变体的模型可以正常创建
    # 2. 损失计算输出形状正确
    # 3. 动作采样输出形状正确
    key = jax.random.key(0)
    config = pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora")
    model = config.create(key)

    batch_size = 2
    obs, act = config.fake_obs(batch_size), config.fake_act(batch_size)

    # 测试损失计算
    loss = nnx_utils.module_jit(model.compute_loss)(key, obs, act)
    assert loss.shape == (batch_size, config.action_horizon)

    # 测试动作采样
    actions = nnx_utils.module_jit(model.sample_actions)(key, obs, num_steps=10)
    assert actions.shape == (batch_size, model.action_horizon, model.action_dim)


def test_pi0_fast_model():
    # 测试 Pi0-FAST 模型。
    #
    # 验证：
    # 1. FAST 模型可以正常创建
    # 2. 损失计算输出形状正确（FAST 返回每个样本一个损失值）
    # 3. 动作采样输出形状正确
    key = jax.random.key(0)
    config = pi0_fast.Pi0FASTConfig()
    model = config.create(key)

    batch_size = 2
    obs, act = config.fake_obs(batch_size), config.fake_act(batch_size)

    # 测试损失计算
    loss = nnx_utils.module_jit(model.compute_loss)(key, obs, act)
    assert loss.shape == (batch_size,)

    # 测试动作采样
    actions = nnx_utils.module_jit(model.sample_actions)(key, obs)
    assert actions.shape == (batch_size, 256)


def test_pi0_fast_lora_model():
    # 测试 Pi0-FAST LoRA 模型。
    #
    # 验证：
    # 1. 使用 LoRA 变体的 FAST 模型可以正常创建
    # 2. 损失计算输出形状正确
    # 3. 动作采样输出形状正确
    # 4. LoRA 参数存在
    key = jax.random.key(0)
    config = pi0_fast.Pi0FASTConfig(paligemma_variant="gemma_2b_lora")
    model = config.create(key)

    batch_size = 2
    obs, act = config.fake_obs(batch_size), config.fake_act(batch_size)

    # 测试损失计算
    loss = nnx_utils.module_jit(model.compute_loss)(key, obs, act)
    assert loss.shape == (batch_size,)

    # 测试动作采样
    actions = nnx_utils.module_jit(model.sample_actions)(key, obs)
    assert actions.shape == (batch_size, 256)

    # 验证 LoRA 参数存在
    lora_filter = nnx_utils.PathRegex(".*lora.*")
    model_state = nnx.state(model)

    lora_state_elems = list(model_state.filter(lora_filter))
    assert len(lora_state_elems) > 0


@pytest.mark.manual
# 手动测试：需要从 Google Cloud Storage 下载预训练权重
def test_model_restore():
    # 测试模型参数恢复（手动测试）。
    #
    # 此测试需要从 GCS 下载预训练权重，因此标记为手动测试。
    # 验证：
    # 1. 可以从检查点恢复参数
    # 2. 恢复后的模型可以正常计算损失
    # 3. 恢复后的模型可以正常采样动作
    key = jax.random.key(0)
    config = pi0_config.Pi0Config()

    batch_size = 2
    obs, act = config.fake_obs(batch_size), config.fake_act(batch_size)

    # 从 GCS 恢复参数
    model = config.load(
        _model.restore_params(download.maybe_download("gs://openpi-assets/checkpoints/pi0_base/params"))
    )

    # 测试损失计算
    loss = model.compute_loss(key, obs, act)
    assert loss.shape == (batch_size, config.action_horizon)

    # 测试动作采样
    actions = model.sample_actions(key, obs, num_steps=10)
    assert actions.shape == (batch_size, model.action_horizon, model.action_dim)
