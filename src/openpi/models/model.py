# OpenPI 模型基类和接口定义。
#
# 本模块定义了 OpenPI 项目中所有模型的基础接口和公共组件，包括：
# - ModelType: 支持的模型类型枚举
# - Observation: 观察数据结构
# - Actions: 动作类型定义
# - BaseModelConfig: 模型配置基类
# - BaseModel: 模型基类
# - 参数恢复工具函数
#
# 所有具体模型实现（Pi0, Pi0-FAST等）都应继承自 BaseModel 和 BaseModelConfig。
import abc
from collections.abc import Sequence
import dataclasses
import enum
import logging
import pathlib
from typing import Generic, TypeVar

import augmax
from flax import nnx
from flax import struct
from flax import traverse_util
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import safetensors
import torch

from openpi.models_pytorch import pi0_pytorch
from openpi.shared import image_tools
import openpi.shared.array_typing as at

logger = logging.getLogger("openpi")

# 数组类型的类型变量，支持 JAX 数组、PyTorch 张量或 NumPy 数组
ArrayT = TypeVar("ArrayT", bound=jax.Array | torch.Tensor | np.ndarray)


class ModelType(enum.Enum):
    r"""支持的模型类型枚举。

    Attributes:
        PI0: 标准 Pi0 扩散模型
        PI0_FAST: Pi0-FAST 自回归模型
        PI05: Pi0.5 变体模型
    """

    PI0 = "pi0"
    PI0_FAST = "pi0_fast"
    PI05 = "pi05"


# 模型期望的图像键（3个视角：基座、左腕、右腕）
# 为后面Observation中的img和img_mask提供字典中的键
IMAGE_KEYS = (
    "base_0_rgb",
    "left_wrist_0_rgb",
    "right_wrist_0_rgb",
)


# 图像分辨率，如果需要发布小模型可能需要调整

IMAGE_RESOLUTION = (224, 224)


# Data format
#
# Data transforms produce the model input as a nested dictionary which is later converted
# into `Obesrvation` and `Actions` objects. See below.
#
# In the dictory form, this data should look like:
# {
#     # Observation data.
#     "image": {
#         "base_0_rgb": (float32|uint8)[*b, h, w, 3],  # RGB image in [-1, 1] or [0, 255]
#         ...  # Additional camera views
#     },
#     "image_mask": {
#         "base_0_rgb": bool[*b],  # True if image is valid
#         ...  # Masks for additional views
#     },
#     "state": float32[*b, s],  # Low-dimensional robot state
#     "tokenized_prompt": int32[*b, l],  # Optional, tokenized language prompt
#     "tokenized_prompt_mask": bool[*b, l],  # Optional, mask for tokenized prompt
#     "token_ar_mask": int32[*b, l],  # Optional, autoregressive mask for FAST model
#     "token_loss_mask": bool[*b, l],  # Optional, loss mask for FAST model
#
#      # Actions data.
#      "actions": float32[*b ah ad]
# }
# where:
#   *b = batch dimensions
#   h,w = image height/width
#   s = state dimension
#   l = sequence length
#
@at.typecheck
@struct.dataclass
class Observation(Generic[ArrayT]):
    r"""观察数据结构，包含模型的输入信息。

    这是模型输入的结构化表示，可以通过 from_dict 方法从嵌套字典转换而来。
    数据转换流程产生的字典格式应该与 from_dict 方法期望的格式一致。

    属性:
        images: 图像字典，键为图像名称，值为浮点图像张量（范围 [-1, 1]）
        image_masks: 图像掩码字典，与 images 具有相同的键
        state: 低维机器人状态向量
        tokenized_prompt: 可选的分词后语言提示
        tokenized_prompt_mask: 可选的提示掩码
        token_ar_mask: FAST 模型特有的自回归掩码
        token_loss_mask: FAST 模型特有的损失掩码
    """

    # 图像数据，float32 类型，范围 [-1, 1]
    images: dict[str, at.Float[ArrayT, "*b h w c"]]
    # 图像掩码，与图像具有相同的键
    image_masks: dict[str, at.Bool[ArrayT, "*b"]]
    # 低维机器人状态
    state: at.Float[ArrayT, "*b s"]

    # 分词后的语言提示
    tokenized_prompt: at.Int[ArrayT, "*b l"] | None = None
    # 提示掩码
    tokenized_prompt_mask: at.Bool[ArrayT, "*b l"] | None = None

    # pi0-fast 模型特有字段

    # 自回归掩码（用于 FAST 自回归模型）
    token_ar_mask: at.Int[ArrayT, "*b l"] | None = None
    # 损失掩码（用于 FAST 自回归模型）
    token_loss_mask: at.Bool[ArrayT, "*b l"] | None = None

    @classmethod
    # 将下面的函数注册为类方法，调用时，自动把类传给第一个参数 cls
    def from_dict(cls, data: at.PyTree[ArrayT]) -> "Observation[ArrayT]":
        r"""从字典创建 Observation 实例。

        定义了无结构化数据（嵌套字典）到结构化 Observation 格式的映射。
        如果图像是 uint8 类型，会自动转换为 [-1, 1] 范围的 float32。

        参数:
            data: 包含观察数据的嵌套字典

        返回:
            Observation 实例
        """
        # 确保 tokenized_prompt 和 tokenized_prompt_mask 同时提供
        if ("tokenized_prompt" in data) != ("tokenized_prompt_mask" in data):
            raise ValueError("tokenized_prompt and tokenized_prompt_mask must be provided together.")
        # 如果图像是 uint8，转换为 [-1, 1] float32
        for key in data["image"]:
            if data["image"][key].dtype == np.uint8:
                # 将[0,255]的rgb值 转为[-1.1]  公式：y= 2 * x/255 -1
                data["image"][key] = data["image"][key].astype(np.float32) / 255.0 * 2.0 - 1.0
            elif hasattr(data["image"][key], "dtype") and data["image"][key].dtype == torch.uint8:
                # PyTorch uint8 图像处理
                data["image"][key] = data["image"][key].to(torch.float32).permute(0, 3, 1, 2) / 255.0 * 2.0 - 1.0
        return cls(
            images=data["image"],
            image_masks=data["image_mask"],
            state=data["state"],
            tokenized_prompt=data.get("tokenized_prompt"),
            tokenized_prompt_mask=data.get("tokenized_prompt_mask"),
            token_ar_mask=data.get("token_ar_mask"),
            token_loss_mask=data.get("token_loss_mask"),
        )

    def to_dict(self) -> at.PyTree[ArrayT]:
        r"""将 Observation 转换为嵌套字典。

        返回:
            包含观察数据的嵌套字典
        """
        result = dataclasses.asdict(self)
        result["image"] = result.pop("images")
        result["image_mask"] = result.pop("image_masks")
        return result


# 动作格式定义，数据转换产生的字典中包含 "actions" 字段
# ah：action horizon 动作的步数  ad：动作的维度
Actions = at.Float[ArrayT, "*b ah ad"]


def preprocess_observation(
    rng: at.KeyArrayLike | None,
    observation: Observation,
    *,
    train: bool = False,
    image_keys: Sequence[str] = IMAGE_KEYS,
    image_resolution: tuple[int, int] = IMAGE_RESOLUTION,
) -> Observation:
    r"""预处理观察数据。

    执行图像数据增强（仅在 train=True 时）、调整大小（如果需要），
    并填充默认的图像掩码（如果需要）。

    参数:
        rng: 随机数生成器密钥，用于数据增强
        observation: 输入的观察数据
        train: 是否为训练模式（启用数据增强）
        image_keys: 期望的图像键列表
        image_resolution: 目标图像分辨率

    返回:
        预处理后的观察数据
    """

    if not set(image_keys).issubset(observation.images):
        raise ValueError(f"images dict missing keys: expected {image_keys}, got {list(observation.images)}")

    batch_shape = observation.state.shape[:-1]

    out_images = {}
    for key in image_keys:
        image = observation.images[key]
        # 调整图像大小（如果需要）
        if image.shape[1:3] != image_resolution:
            logger.info(f"Resizing image {key} from {image.shape[1:3]} to {image_resolution}")
            image = image_tools.resize_with_pad(image, *image_resolution)

        if train:
            # 从 [-1, 1] 转换为 [0, 1] 以进行数据增强
            image = image / 2.0 + 0.5

            transforms = []
            # 腕部相机不应用几何变换
            if "wrist" not in key:
                height, width = image.shape[1:3]
                transforms += [
                    # 随机裁剪
                    augmax.RandomCrop(int(width * 0.95), int(height * 0.95)),
                    # 调整回原始大小
                    augmax.Resize(width, height),
                    # 随机旋转
                    augmax.Rotate((-5, 5)),
                ]
            # 颜色抖动
            transforms += [
                augmax.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5),
            ]
            # 为每个批次元素生成不同的随机数
            sub_rngs = jax.random.split(rng, image.shape[0])
            image = jax.vmap(augmax.Chain(*transforms))(sub_rngs, image)

            # 转换回 [-1, 1]
            image = image * 2.0 - 1.0

        out_images[key] = image

    # 获取掩码
    out_masks = {}
    for key in out_images:
        if key not in observation.image_masks:
            # 默认不掩码
            out_masks[key] = jnp.ones(batch_shape, dtype=jnp.bool)
        else:
            out_masks[key] = jnp.asarray(observation.image_masks[key])

    return Observation(
        images=out_images,
        image_masks=out_masks,
        state=observation.state,
        tokenized_prompt=observation.tokenized_prompt,
        tokenized_prompt_mask=observation.tokenized_prompt_mask,
        token_ar_mask=observation.token_ar_mask,
        token_loss_mask=observation.token_loss_mask,
    )


@dataclasses.dataclass(frozen=True)
class BaseModelConfig(abc.ABC):
    r"""所有模型共享的配置基类。

    具体模型应该继承此类，并实现 create 方法来创建对应的模型实例。

    属性:
        action_dim: 动作空间维度
        action_horizon: 动作序列长度
        max_token_len: 分词后提示的最大长度
    """

    # Action space dimension.
    action_dim: int
    # Action sequence length.
    action_horizon: int
    # Tokenized prompt maximum length.
    max_token_len: int

    @property
    @abc.abstractmethod
    def model_type(self) -> ModelType:
        r"""模型类型。
        """

    @abc.abstractmethod
    def create(self, rng: at.KeyArrayLike) -> "BaseModel":
        r"""创建新模型，初始化参数。
        """

    def load(self, params: at.Params, *, remove_extra_params: bool = True) -> "BaseModel":
        r"""使用给定参数创建模型。

        参数:
            params: 模型参数字典
            remove_extra_params: 是否移除额外的参数

        返回:
            加载参数后的模型实例
        """
        model = nnx.eval_shape(self.create, jax.random.key(0))
        graphdef, state = nnx.split(model)
        if remove_extra_params:
            # 只保留与模型结构匹配的参数
            params = ocp.transform_utils.intersect_trees(state.to_pure_dict(), params)
        # 验证参数形状
        at.check_pytree_equality(expected=state.to_pure_dict(), got=params, check_shapes=True, check_dtypes=False)
        state.replace_by_pure_dict(params)
        return nnx.merge(graphdef, state)

    def load_pytorch(self, train_config, weight_path: str):
        # 加载 PyTorch 模型权重。
        #
        # 参数:
        #     train_config: 训练配置
        #     weight_path: 权重文件路径
        #
        # 返回:
        #     加载权重的 PyTorch 模型
        logger.info(f"train_config: {train_config}")
        model = pi0_pytorch.PI0Pytorch(config=train_config.model)
        safetensors.torch.load_model(model, weight_path)
        return model

    @abc.abstractmethod
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[Observation, Actions]:
        r"""返回模型的输入规格。Values are jax.ShapeDtypeStruct.

        参数:
            batch_size: 批次大小

        返回:
            (observation_spec, action_spec) 元组
        """

    def fake_obs(self, batch_size: int = 1) -> Observation:
        # 生成假观察数据用于测试。
        #
        # 参数:
        #     batch_size: 批次大小
        #
        # 返回:
        #     全为 1 的观察数据
        observation_spec, _ = self.inputs_spec(batch_size=batch_size)
        return jax.tree.map(lambda x: jnp.ones(x.shape, x.dtype), observation_spec)

    def fake_act(self, batch_size: int = 1) -> Actions:
        # 生成假动作数据用于测试。
        #
        # 参数:
        #     batch_size: 批次大小
        #
        # 返回:
        #     全为 1 的动作数据
        _, action_spec = self.inputs_spec(batch_size=batch_size)
        return jax.tree.map(lambda x: jnp.ones(x.shape, x.dtype), action_spec)


@dataclasses.dataclass
class BaseModel(nnx.Module, abc.ABC):
    r"""所有模型实现的基类。

    具体模型应该继承此类，并调用 super().__init__() 初始化共享属性
    """

    action_dim: int
    action_horizon: int
    max_token_len: int

    @abc.abstractmethod
    def compute_loss(
        self,
        rng: at.KeyArrayLike,
        observation: Observation,
        actions: Actions,
        *,
        train: bool = False,
    ) -> at.Float[at.Array, "*b ah"]: ...

    @abc.abstractmethod
    def sample_actions(self, rng: at.KeyArrayLike, observation: Observation, **kwargs) -> Actions: ...


def restore_params(
    params_path: pathlib.Path | str,
    *,
    restore_type: type[np.ndarray] | type[jax.Array] = jax.Array,
    dtype: jnp.dtype | None = None,
    sharding: jax.sharding.Sharding | None = None,
) -> at.Params:
    r"""从检查点恢复非结构化参数字典。

    支持与 openpi 训练期间使用 `save_state` 保存的检查点兼容，
    也支持预训练检查点。

    参数:
        params_path: 检查点目录的本地路径
        restore_type: 恢复参数的类型，可设置为 np.ndarray 以加载为 NumPy 数组
        dtype: 恢复参数的数据类型，如果未提供则使用检查点中的原始类型
        sharding: 参数的分片策略，如果未提供则在所有设备上复制

    返回:
        恢复的参数字典
    """
    params_path = pathlib.Path(params_path).resolve() if not str(params_path).startswith("gs://") else params_path

    if restore_type is jax.Array and sharding is None:
        # 默认使用单轴网格
        mesh = jax.sharding.Mesh(jax.devices(), ("x",))
        sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    with ocp.PyTreeCheckpointer() as ckptr:
        metadata = ckptr.metadata(params_path)
        item = {"params": metadata["params"]}

        params = ckptr.restore(
            params_path,
            ocp.args.PyTreeRestore(
                item=item,
                restore_args=jax.tree.map(
                    lambda _: ocp.ArrayRestoreArgs(sharding=sharding, restore_type=restore_type, dtype=dtype), item
                ),
            ),
        )["params"]

    # 如果参数是使用 `save_state` 保存的，每个键路径都会以 "value" 结尾，这是 `nnx.State` 添加的
    # 我们在这里移除 "value" 后缀，始终返回 NNX 所称的 "pure dict"
    flat_params = traverse_util.flatten_dict(params)
    if all(kp[-1] == "value" for kp in flat_params):
        flat_params = {kp[:-1]: v for kp, v in flat_params.items()}
    return traverse_util.unflatten_dict(flat_params)
