# Pi0 模型配置测试。
#
# 本模块包含对 Pi0Config 冻结过滤器功能的单元测试，
# 验证在不同 LoRA 配置下哪些参数应该被冻结。
#
# 测试场景：
# 1. 完整微调：无参数被冻结
# 2. PaliGemma LoRA：冻结 Gemma 参数，不包括动作专家
# 3. 动作专家 LoRA：仅冻结动作专家参数
# 4. 全部 LoRA：冻结 Gemma 和动作专家参数
import flax.nnx as nnx
import jax

import openpi.models.pi0_config as _pi0_config


def _get_frozen_state(config: _pi0_config.Pi0Config) -> nnx.State:
    # 获取给定配置下应该被冻结的参数状态。
    #
    # 参数:
    #     config: Pi0 模型配置
    #
    # 返回:
    #     应该被冻结的扁平化状态字典
    abstract_model = nnx.eval_shape(config.create, jax.random.key(0))

    freeze_filter = config.get_freeze_filter()
    # 选择 Param 类型的、符合 freeze_filter 的参数
    return nnx.state(abstract_model, nnx.All(nnx.Param, freeze_filter)).flat_state()


def test_pi0_full_finetune():
    # 测试完整微调模式。
    #
    # 验证：在无 LoRA 配置下，没有参数应该被冻结。
    config = _pi0_config.Pi0Config()
    state = _get_frozen_state(config)
    assert len(state) == 0


def test_pi0_gemma_lora():
    # 测试 PaliGemma LoRA 模式。
    #
    # 验证：
    # 1. 冻结 9 个参数（Gemma 的关键层）
    # 2. 冻结的参数不包含 "lora"
    # 3. 冻结的参数都包含 "llm"
    # 4. 冻结的参数不包含 "_1"（动作专家）
    config = _pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora")
    state = _get_frozen_state(config)
    assert len(state) == 9
    assert all("lora" not in p for p in state)
    assert all("llm" in p for p in state)
    assert all("_1" not in p for p in state)


def test_pi0_action_expert_lora():
    # 测试动作专家 LoRA 模式。
    #
    # 验证：
    # 1. 冻结 8 个参数（动作专家的关键层，不包括 embedder）
    # 2. 冻结的参数不包含 "lora"
    # 3. 冻结的参数都包含 "llm"
    # 4. 所有冻结的参数路径都包含 "_1"（动作专家）
    config = _pi0_config.Pi0Config(action_expert_variant="gemma_300m_lora")
    state = _get_frozen_state(config)
    # 不包括 embedder，其余参数应与 gemma_lora 相同
    assert len(state) == 8
    assert all("lora" not in p for p in state)
    assert all("llm" in p for p in state)
    # 所有冻结的参数都应该是动作专家的（有 _1 后缀）
    assert all(any("_1" in p for p in path) for path in state)


def test_pi0_all_lora():
    # 测试全部 LoRA 模式。
    #
    # 验证：
    # 1. 冻结 17 个参数（Gemma 9 个 + 动作专家 8 个）
    # 2. 冻结的参数不包含 "lora"
    # 3. 冻结的参数都包含 "llm"
    config = _pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora")
    state = _get_frozen_state(config)
    # gemma_lora 和 action_expert_lora 冻结参数的总和
    assert len(state) == 17
    assert all("lora" not in p for p in state)
    assert all("llm" in p for p in state)
