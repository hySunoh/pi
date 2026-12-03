# Pi0 模型配置。
#
# 本模块定义了 Pi0 和 Pi05 模型的配置类，包括：
# - Pi0Config: Pi0/Pi05 模型配置
# - 输入规格定义
# - 冻结过滤器（用于 LoRA 训练）
#
# Pi0 是一个流匹配扩散模型，用于机器人动作生成。
# Pi05 是 Pi0 的变体，使用 adaRMSNorm 注入流匹配时间步。
import dataclasses
from typing import TYPE_CHECKING

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
import openpi.models.gemma as _gemma
from openpi.shared import array_typing as at
import openpi.shared.nnx_utils as nnx_utils

if TYPE_CHECKING:
    from openpi.models.pi0 import Pi0


@dataclasses.dataclass(frozen=True)
class Pi0Config(_model.BaseModelConfig):
    # Pi0/Pi05 模型配置。
    #
    # 继承自 BaseModelConfig，定义了 Pi0 和 Pi05 模型的具体配置参数。
    #
    # 属性:
    #     dtype: 模型数据类型
    #     paligemma_variant: PaliGemma 主干模型变体
    #     action_expert_variant: 动作专家模型变体
    #     action_dim: 动作空间维度（默认 32）
    #     action_horizon: 动作序列长度（默认 50）
    #     max_token_len: 分词后提示的最大长度
    #     pi05: 是否为 Pi05 模式（使用 adaRMSNorm）
    #     discrete_state_input: 状态是否为离散输入
    #
    # Pi0 vs Pi05 区别：
    # - Pi05 将状态作为离散语言 tokens 的一部分
    # - Pi05 使用 adaRMSNorm 注入流匹配时间步
    # - Pi0 将状态作为连续输入（后缀的一部分）
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"
    action_expert_variant: _gemma.Variant = "gemma_300m"

    # Set the model specific defaults.
    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = None  # type: ignore
    # Pi05 has two differences from Pi0:
    # - the state input is part of the discrete language tokens rather than a continuous input that is part of the suffix
    # - the action expert uses adaRMSNorm to inject the flow matching timestep
    pi05: bool = False
    # This config option is not used directly by the model, but it is read by the ModelTransformFactory.
    discrete_state_input: bool = None  # type: ignore

    # PyTorch 编译模式由配置决定；设为 None 时关闭编译。
    pytorch_compile_mode: str | None = "max-autotune"

    def __post_init__(self):
        # 初始化后处理。
        #
        # 设置默认值：
        # - Pi05 使用更大的 max_token_len (200)，因为状态是离散的
        # - Pi0 使用较小的 max_token_len (48)
        # - discrete_state_input 默认为 pi05 的值
        if self.max_token_len is None:
            object.__setattr__(self, "max_token_len", 200 if self.pi05 else 48)
        if self.discrete_state_input is None:
            object.__setattr__(self, "discrete_state_input", self.pi05)
        if self.pytorch_compile_mode is not None:
            assert self.pytorch_compile_mode in [
                "default",
                "reduce-overhead",
                "max-autotune",
                "max-autotune-no-cudagraphs",
            ]

    @property
    @override
    def model_type(self) -> _model.ModelType:
        # 返回模型类型。
        if self.pi05:
            return _model.ModelType.PI05
        return _model.ModelType.PI0

    @override
    def create(self, rng: at.KeyArrayLike) -> "Pi0":
        # 创建 Pi0 模型实例。
        from openpi.models.pi0 import Pi0

        return Pi0(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        # 返回模型的输入规格。
        #
        # 参数:
        #     batch_size: 批次大小
        #
        # 返回:
        #     (observation_spec, action_spec) 元组
        # 图像规格
        image_spec = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)

        with at.disable_typechecking():
            # 观察规格
            observation_spec = _model.Observation(
                images={
                    "base_0_rgb": image_spec,
                    "left_wrist_0_rgb": image_spec,
                    "right_wrist_0_rgb": image_spec,
                },
                image_masks={
                    "base_0_rgb": image_mask_spec,
                    "left_wrist_0_rgb": image_mask_spec,
                    "right_wrist_0_rgb": image_mask_spec,
                },
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
            )
        # 动作规格
        action_spec = jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)

        return observation_spec, action_spec

    def get_freeze_filter(self) -> nnx.filterlib.Filter:
        r"""返回基于模型配置的冻结过滤器。

        用于 LoRA 训练时确定哪些参数需要冻结。

        逻辑：
        1. 如果 paligemma_variant 包含 "lora"，冻结 Gemma 参数（除了动作专家）
        2. 如果 action_expert_variant 包含 "lora"，冻结动作专家参数
        3. 如果任何 LoRA 被使用，排除所有 LoRA 参数（不冻结 LoRA 参数）

        返回:
            NNX 过滤器，用于选择需要冻结的参数
        """
        filters = []
        has_lora = False
        # Gemma 参数过滤器（匹配 llm 路径）
        gemma_params_filter = nnx_utils.PathRegex(".*llm.*")
        # 动作专家参数过滤器（匹配 llm 路径中的 _1 后缀）
        action_expert_params_filter = nnx_utils.PathRegex(".*llm.*_1.*")
        if "lora" in self.paligemma_variant:
            filters.append(
                gemma_params_filter,
            )
            if "lora" not in self.action_expert_variant:
                # 如果只冻结 Gemma 参数，排除动作专家参数
                filters.append(
                    nnx.Not(action_expert_params_filter),
                )
            has_lora = True
        elif "lora" in self.action_expert_variant:
            filters.append(
                action_expert_params_filter,
            )
            has_lora = True

        if has_lora:
            # 如果使用任何 LoRA，排除所有 LoRA 参数（不冻结 LoRA）
            filters.append(
                nnx.Not(nnx_utils.PathRegex(".*lora.*")),
            )
        if not filters:
            return nnx.Nothing
        return nnx.All(*filters)
