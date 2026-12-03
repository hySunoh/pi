# 策略测试模块 (Policy Test Module)
#
# 本模块包含对策略功能的测试用例，包括：
#     - test_infer: 测试策略推理功能
#     - test_broker: 测试动作块代理(Action Chunk Broker)功能
#
# 注意: 这些测试需要手动运行，需要访问 Google Cloud Storage 上的预训练检查点。
from openpi_client import action_chunk_broker
import pytest

from openpi.policies import aloha_policy
from openpi.policies import policy_config as _policy_config
from openpi.training import config as _config


@pytest.mark.manual
def test_infer():
    # 测试策略推理功能 (Test Policy Inference)
    #
    # 测试从预训练检查点加载策略并执行推理。
    # 使用 pi0_aloha_sim 配置和对应的检查点。
    #
    # 测试步骤:
    #     1. 加载训练配置
    #     2. 从检查点创建策略
    #     3. 生成示例输入数据
    #     4. 执行推理
    #     5. 验证输出动作形状
    # 加载 pi0_aloha_sim 配置
    config = _config.get_config("pi0_aloha_sim")
    # 从 Google Cloud Storage 加载预训练策略
    policy = _policy_config.create_trained_policy(config, "gs://openpi-assets/checkpoints/pi0_aloha_sim")

    # 生成 Aloha 策略的示例输入数据
    example = aloha_policy.make_aloha_example()
    # 执行策略推理
    result = policy.infer(example)

    # 验证输出动作的形状: (action_horizon, 14)
    # 14 是 Aloha 机器人的动作维度(双臂各7个关节)
    assert result["actions"].shape == (config.model.action_horizon, 14)


@pytest.mark.manual
def test_broker():
    # 测试动作块代理功能 (Test Action Chunk Broker)
    #
    # 测试 ActionChunkBroker 类，该类用于管理动作块的执行。
    # 动作块代理可以控制每步实际执行的动作数量，实现动作的平滑过渡。
    #
    # 测试步骤:
    #     1. 加载训练配置并创建策略
    #     2. 创建 ActionChunkBroker，设置执行的动作块长度
    #     3. 生成示例输入数据
    #     4. 多次调用推理，模拟实际部署中的连续执行
    #     5. 验证每次输出的动作形状
    # 加载配置并创建策略
    config = _config.get_config("pi0_aloha_sim")
    policy = _policy_config.create_trained_policy(config, "gs://openpi-assets/checkpoints/pi0_aloha_sim")

    # 创建动作块代理，只执行动作块的前半部分
    # action_horizon 是模型预测的动作序列长度
    broker = action_chunk_broker.ActionChunkBroker(
        policy,
        # 只执行动作块的前一半
        action_horizon=config.model.action_horizon // 2,
    )

    # 生成示例输入
    example = aloha_policy.make_aloha_example()
    # 模拟连续推理，执行一个完整的动作块周期
    # 每次 infer 只返回一个动作(14维)，而不是整个动作块
    for _ in range(config.model.action_horizon):
        outputs = broker.infer(example)
        # 验证输出动作形状: (14,) - 单个动作，不是动作序列
        assert outputs["actions"].shape == (14,)
