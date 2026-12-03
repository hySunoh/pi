# 数据变换 (Data Transforms) 模块
#
# 本模块提供用于机器人数据预处理和 post-processing 的各种变换函数。
# 支持图像调整大小、动作归一化/反归一化、Tokenization、Delta 动作转换等功能。
#
# 主要组件:
#     - DataTransformFn: 数据变换函数协议
#     - Group: 输入/输出变换组管理
#     - 各种具体变换类 (Normalize, ResizeImages, TokenizePrompt 等)
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import re
from typing import Protocol, TypeAlias, TypeVar, runtime_checkable

import flax.traverse_util as traverse_util
import jax
import numpy as np
from openpi_client import image_tools

from openpi.models import tokenizer as _tokenizer
from openpi.shared import array_typing as at
from openpi.shared import normalize as _normalize

# 类型别名定义
# 数据字典类型，可以是嵌套结构
DataDict: TypeAlias = at.PyTree
# 归一化统计信息类型
NormStats: TypeAlias = _normalize.NormStats


# 通用类型变量
T = TypeVar("T")
# 选择器类型变量
S = TypeVar("S")


@runtime_checkable
class DataTransformFn(Protocol):
    # 数据变换函数协议 (Protocol)
    #
    # 定义了数据变换函数的标准接口。所有变换类都应实现此协议。
    #
    # Example:
    #     >>> class MyTransform:
    #     ...     def __call__(self, data: DataDict) -> DataDict:
    #     ...         data['key'] = data['key'] * 2
    #     ...         return data
    def __call__(self, data: DataDict) -> DataDict:
        r"""对数据应用变换

        Args:
            data: 要应用变换的数据。这是一个可能嵌套的字典，包含未批处理的数据元素。
                  每个叶子节点应为 numpy 数组。允许使用 JAX 数组但不推荐，
                  因为这可能在数据加载器工作进程中导致额外的 GPU 内存使用。

        Returns:
            变换后的数据。可以是原地修改后的输入 `data`，或一个新的数据结构。
        """


@dataclasses.dataclass(frozen=True)
class Group:
    r"""变换组 (Transform Group)

    将输入变换和输出变换分组管理，用于模型推理的预处理和后处理。

    Attributes:
        inputs: 应用于模型输入数据的变换序列（按顺序执行）
        outputs: 应用于模型输出数据的变换序列（逆序执行）
    """

    # 应用于模型输入数据的变换
    inputs: Sequence[DataTransformFn] = ()

    # 应用于模型输出数据的变换
    outputs: Sequence[DataTransformFn] = ()

    def push(self, *, inputs: Sequence[DataTransformFn] = (), outputs: Sequence[DataTransformFn] = ()) -> "Group":
        r"""追加变换到组并返回新组

        Args:
            inputs: 追加到当前输入变换的*末尾*。
            outputs: 追加到当前输出变换的*开头*（因为是逆序处理）。

        Returns:
            包含追加变换的新 Group 实例（原实例因 frozen=True 不可变）
        """
        return Group(inputs=(*self.inputs, *inputs), outputs=(*outputs, *self.outputs))


@dataclasses.dataclass(frozen=True)
class CompositeTransform(DataTransformFn):
    r"""组合变换 (Composite Transform)

    将多个变换按顺序组合成单个变换函数。

    Attributes:
        transforms: 要按顺序应用的变换序列
    """

    transforms: Sequence[DataTransformFn]

    def __call__(self, data: DataDict) -> DataDict:
        # 依次应用所有变换
        for transform in self.transforms:
            data = transform(data)
        return data


def compose(transforms: Sequence[DataTransformFn]) -> DataTransformFn:
    r"""将变换序列组合成单个变换函数

    Args:
        transforms: 要组合的变换序列

    Returns:
        组合后的单一变换函数
    """
    return CompositeTransform(transforms)


@dataclasses.dataclass(frozen=True)
class RepackTransform(DataTransformFn):
    r"""数据重组变换 (Repack Transform)

    将输入字典按照指定结构重新打包成新字典。

    重组通过字典定义，键是新键，值是原键的扁平化路径（使用 '/' 作为分隔符）。

    Example:
        # 将嵌套结构扁平化后重新组织
        structure = {
            "images": {
                "cam_high": "observation.images.top",      # 原路径 -> 新键
            },
        }
        # 输入: {"observation": {"images": {"top": ...}, "state": ...}, "action": ...}
        # 输出: {"images": {"cam_high": ..., "cam_low": ...}, "state": ..., "actions": ...}
    """

    # 目标结构定义，值为原数据的扁平路径
    structure: at.PyTree[str]

    def __call__(self, data: DataDict) -> DataDict:
        # 执行数据重组
        # 扁平化输入数据
        flat_item = flatten_dict(data)
        # 根据 structure 中定义的路径映射，从扁平数据中提取值
        return jax.tree.map(lambda k: flat_item[k], self.structure)


@dataclasses.dataclass(frozen=True)
class InjectDefaultPrompt(DataTransformFn):
    # 注入默认提示词 (Inject Default Prompt)
    #
    # 当数据中不存在 prompt 键时，注入默认的提示词。
    # 用于为没有语言指令的数据提供默认任务描述。
    #
    # Attributes:
    #     prompt: 要注入的默认提示词字符串，若为 None 则不注入
    prompt: str | None

    def __call__(self, data: DataDict) -> DataDict:
        # 如果数据中无 prompt，则注入默认提示词
        if self.prompt is not None and "prompt" not in data:
            # 转为 numpy 数组存储
            data["prompt"] = np.asarray(self.prompt)
        return data


@dataclasses.dataclass(frozen=True)
class Normalize(DataTransformFn):
    # 数据归一化变换 (Normalization Transform)
    #
    # 使用统计信息（均值/标准差或分位数）对数据进行归一化处理。
    # 支持两种归一化模式：
    # - Z-score 归一化: (x - mean) / (std + eps)
    # - 分位数归一化: (x - q01) / (q99 - q01) * 2 - 1，将数据映射到 [-1, 1]
    #
    # Attributes:
    #     norm_stats: 归一化统计信息树结构
    #     use_quantiles: 是否使用分位数归一化（默认 False 使用 Z-score）
    #     strict: 是否严格要求 norm_stats 中的所有键都存在于数据中
    norm_stats: at.PyTree[NormStats] | None
    # 若启用，使用分位数归一化；否则使用标准 Z-score 归一化
    use_quantiles: bool = False
    # 若启用，当 norm_stats 中的键在数据中缺失时报错
    strict: bool = False

    def __post_init__(self):
        # 初始化后验证：若使用分位数归一化，确保统计信息包含分位数
        if self.norm_stats is not None and self.use_quantiles:
            _assert_quantile_stats(self.norm_stats)

    def __call__(self, data: DataDict) -> DataDict:
        # 应用归一化变换
        if self.norm_stats is None:
            # 无统计信息，跳过归一化
            return data

        return apply_tree(
            data,
            self.norm_stats,
            self._normalize_quantile if self.use_quantiles else self._normalize,
            strict=self.strict,
        )

    def _normalize(self, x, stats: NormStats):
        # Z-score 归一化: (x - mean) / (std + epsilon)
        #
        # 使用动态维度处理：根据输入维度截取对应的统计量
        mean, std = stats.mean[..., : x.shape[-1]], stats.std[..., : x.shape[-1]]
        return (x - mean) / (std + 1e-6)

    def _normalize_quantile(self, x, stats: NormStats):
        # 分位数归一化: 将数据映射到 [-1, 1] 范围
        #
        # 公式: (x - q01) / (q99 - q01 + eps) * 2 - 1
        assert stats.q01 is not None
        assert stats.q99 is not None
        q01, q99 = stats.q01[..., : x.shape[-1]], stats.q99[..., : x.shape[-1]]
        return (x - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0


@dataclasses.dataclass(frozen=True)
class Unnormalize(DataTransformFn):
    # 数据反归一化变换 (Unnormalization Transform)
    #
    # 将归一化后的数据还原到原始尺度。
    # 与 Normalize 类对应，支持 Z-score 和分位数两种模式的反归一化。
    #
    # Attributes:
    #     norm_stats: 归一化统计信息树结构
    #     use_quantiles: 是否使用分位数反归一化
    norm_stats: at.PyTree[NormStats] | None
    # 若启用，使用分位数反归一化；否则使用标准 Z-score 反归一化
    use_quantiles: bool = False

    def __post_init__(self):
        # 初始化后验证
        if self.norm_stats is not None and self.use_quantiles:
            _assert_quantile_stats(self.norm_stats)

    def __call__(self, data: DataDict) -> DataDict:
        # 应用反归一化变换
        if self.norm_stats is None:
            return data

        # 确保 norm_stats 中的所有键都存在于数据中
        return apply_tree(
            data,
            self.norm_stats,
            self._unnormalize_quantile if self.use_quantiles else self._unnormalize,
            strict=True,
        )

    def _unnormalize(self, x, stats: NormStats):
        # Z-score 反归一化: x * (std + eps) + mean
        mean = pad_to_dim(stats.mean, x.shape[-1], axis=-1, value=0.0)
        std = pad_to_dim(stats.std, x.shape[-1], axis=-1, value=1.0)
        return x * (std + 1e-6) + mean

    def _unnormalize_quantile(self, x, stats: NormStats):
        # 分位数反归一化: (x + 1) / 2 * (q99 - q01 + eps) + q01
        #
        # 将 [-1, 1] 范围的数据还原到原始分位数范围
        assert stats.q01 is not None
        assert stats.q99 is not None
        q01, q99 = stats.q01, stats.q99
        # 处理维度不匹配情况：若统计量维度小于数据维度，只反归一化前半部分
        if (dim := q01.shape[-1]) < x.shape[-1]:
            return np.concatenate([(x[..., :dim] + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01, x[..., dim:]], axis=-1)
        return (x + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01


@dataclasses.dataclass(frozen=True)
class ResizeImages(DataTransformFn):
    # 图像尺寸调整变换 (Image Resizing Transform)
    #
    # 将图像数据调整为指定尺寸，使用保持长宽比的填充方式。
    #
    # Attributes:
    #     height: 目标高度（像素）
    #     width: 目标宽度（像素）
    height: int
    width: int

    def __call__(self, data: DataDict) -> DataDict:
        # 调整所有图像到目标尺寸
        data["image"] = {k: image_tools.resize_with_pad(v, self.height, self.width) for k, v in data["image"].items()}
        return data


@dataclasses.dataclass(frozen=True)
class SubsampleActions(DataTransformFn):
    # 动作子采样变换 (Action Subsampling Transform)
    #
    # 对动作序列进行降采样，减少时间步数。
    # 常用于将高频采集的动作数据降采样到模型需要的频率。
    #
    # Attributes:
    #     stride: 采样步长（每隔 stride 个时间步取一个动作）
    stride: int

    def __call__(self, data: DataDict) -> DataDict:
        # 对动作进行步长采样
        data["actions"] = data["actions"][:: self.stride]
        return data


@dataclasses.dataclass(frozen=True)
class DeltaActions(DataTransformFn):
    r"""绝对动作转 Delta 动作变换

    将绝对动作空间转换为相对于当前状态的 Delta（增量）动作空间。
    公式: delta_action = absolute_action - current_state

    适用于某些需要预测增量而非绝对位置的策略。

    Attributes:
        mask: 需要进行 Delta 转换的动作维度布尔掩码。
              长度可以小于实际维度，未指定的维度保持原样。
              使用 make_bool_mask 辅助函数创建。
    """

    # Boolean mask for the action dimensions to be repacked into delta action space. Length
    # can be smaller than the actual number of dimensions. If None, this transform is a no-op.
    # See `make_bool_mask` for more details.
    mask: Sequence[bool] | None

    def __call__(self, data: DataDict) -> DataDict:
        # 执行绝对动作到 Delta 动作的转换
        if "actions" not in data or self.mask is None:
            # 无动作数据或无掩码，跳过
            return data

        state, actions = data["state"], data["actions"]
        mask = np.asarray(self.mask)
        dims = mask.shape[-1]
        # 对于掩码为 True 的维度，动作减去对应状态值
        actions[..., :dims] -= np.expand_dims(np.where(mask, state[..., :dims], 0), axis=-2)
        data["actions"] = actions

        return data


@dataclasses.dataclass(frozen=True)
class AbsoluteActions(DataTransformFn):
    r"""Delta 动作转绝对动作变换

    将 Delta（增量）动作空间还原为绝对动作空间。
    公式: absolute_action = delta_action + current_state

    通常作为输出变换，将模型预测的 Delta 动作还原为实际执行的动作。

    Attributes:
        mask: 需要还原的动作维度布尔掩码
    """

    # Boolean mask for the action dimensions to be repacked into absolute action space. Length
    # can be smaller than the actual number of dimensions. If None, this transform is a no-op.
    # See `make_bool_mask` for more details.
    mask: Sequence[bool] | None

    def __call__(self, data: DataDict) -> DataDict:
        # 执行 Delta 动作到绝对动作的转换
        if "actions" not in data or self.mask is None:
            return data

        state, actions = data["state"], data["actions"]
        mask = np.asarray(self.mask)
        dims = mask.shape[-1]
        # 对于掩码为 True 的维度，动作加上对应状态值
        actions[..., :dims] += np.expand_dims(np.where(mask, state[..., :dims], 0), axis=-2)
        data["actions"] = actions

        return data


@dataclasses.dataclass(frozen=True)
class TokenizePrompt(DataTransformFn):
    # 提示词 Tokenization 变换（用于标准 Pi0 模型）
    #
    # 将文本提示词转换为模型可处理的 token ID 序列。
    # 使用 PaligemmaTokenizer 进行编码。
    #
    # Attributes:
    #     tokenizer: Paligemma 分词器实例
    #     discrete_state_input: 是否将状态作为离散输入编码到 prompt 中
    tokenizer: _tokenizer.PaligemmaTokenizer
    discrete_state_input: bool = False

    def __call__(self, data: DataDict) -> DataDict:
        # 将提示词 token 化
        if (prompt := data.pop("prompt", None)) is None:
            # 提示词为必需字段
            raise ValueError("Prompt is required")

        if self.discrete_state_input:
            # 离散状态输入模式：需要状态信息
            if (state := data.get("state", None)) is None:
                raise ValueError("State is required.")
        else:
            state = None

        if not isinstance(prompt, str):
            # 从 numpy 数组中提取字符串
            prompt = prompt.item()

        # Tokenize 提示词（和状态）
        tokens, token_masks = self.tokenizer.tokenize(prompt, state)
        return {**data, "tokenized_prompt": tokens, "tokenized_prompt_mask": token_masks}


@dataclasses.dataclass(frozen=True)
class TokenizeFASTInputs(DataTransformFn):
    # FAST 模型输入 Tokenization 变换（用于 Pi0-FAST 模型）
    #
    # FAST (Fast Action via Sequential Transduction) 模型使用特殊的 tokenization 方式，
    # 将提示词、状态和动作都编码为统一的 token 序列。
    #
    # Attributes:
    #     tokenizer: FAST 分词器实例
    tokenizer: _tokenizer.FASTTokenizer

    def __call__(self, data: DataDict) -> DataDict:
        # 将输入 token 化为 FAST 格式
        if (prompt := data.pop("prompt", None)) is None:
            raise ValueError("Prompt is required")

        if not isinstance(prompt, str):
            prompt = prompt.item()

        state, actions = data["state"], data.get("actions")
        # FAST tokenizer 返回: tokens, token_mask, autoregressive_mask, loss_mask
        tokens, token_mask, ar_mask, loss_mask = self.tokenizer.tokenize(prompt, state, actions)
        return {
            **data,
            "tokenized_prompt": tokens,
            "tokenized_prompt_mask": token_mask,
            # 自回归掩码
            "token_ar_mask": ar_mask,
            # 损失计算掩码
            "token_loss_mask": loss_mask,
        }


@dataclasses.dataclass(frozen=True)
class ExtractFASTActions(DataTransformFn):
    # FAST 动作提取变换（用于 Pi0-FAST 模型输出处理）
    #
    # 从 FAST 模型的 token 输出中提取实际的动作值。
    # FAST 模型输出的是离散 token，需要解码为连续动作。
    #
    # Attributes:
    #     tokenizer: FAST 分词器实例
    #     action_horizon: 动作预测时域长度
    #     action_dim: 动作维度
    tokenizer: _tokenizer.FASTTokenizer
    action_horizon: int
    action_dim: int

    def __call__(self, data: DataDict) -> DataDict:
        # 从 token 中提取动作
        if "actions" not in data:
            return data
        # 模型输出保存在 "actions" 中，但对 FAST 模型这些实际上是 token
        tokens = data.pop("actions")
        # 解码 token 为连续动作
        actions = self.tokenizer.extract_actions(tokens.astype(np.int32), self.action_horizon, self.action_dim)
        return {
            **data,
            "actions": actions,
        }


@dataclasses.dataclass(frozen=True)
class PromptFromLeRobotTask(DataTransformFn):
    r"""从 LeRobot 数据集任务中提取提示词

    LeRobot 数据集使用 task_index 索引不同的任务描述，
    本变换根据 task_index 从任务映射中获取对应的语言提示词。

    Attributes:
        tasks: LeRobot 数据集任务映射 {task_index: task_description}
    """

    # Contains the LeRobot dataset tasks (dataset.meta.tasks).
    tasks: dict[int, str]

    def __call__(self, data: DataDict) -> DataDict:
        # 根据 task_index 提取提示词
        if "task_index" not in data:
            raise ValueError('Cannot extract prompt without "task_index"')

        task_index = int(data["task_index"])
        if (prompt := self.tasks.get(task_index)) is None:
            raise ValueError(f"{task_index=} not found in task mapping: {self.tasks}")

        return {**data, "prompt": prompt}


@dataclasses.dataclass(frozen=True)
class PadStatesAndActions(DataTransformFn):
    r"""状态和动作填充变换

    将状态和动作用零填充到模型的目标动作维度。
    用于处理不同机器人具有不同状态/动作维度的情况。

    Attributes:
        model_action_dim: 模型期望的动作维度
    """

    model_action_dim: int

    def __call__(self, data: DataDict) -> DataDict:
        # 将状态和动作填充到目标维度
        data["state"] = pad_to_dim(data["state"], self.model_action_dim, axis=-1)
        if "actions" in data:
            data["actions"] = pad_to_dim(data["actions"], self.model_action_dim, axis=-1)
        return data


def flatten_dict(tree: at.PyTree) -> dict:
    r"""将嵌套字典扁平化

    使用 '/' 作为分隔符，例如 {"a": {"b": 1}} -> {"a/b": 1}

    Args:
        tree: 嵌套字典（PyTree）

    Returns:
        扁平化的单层字典
    """
    return traverse_util.flatten_dict(tree, sep="/")


def unflatten_dict(tree: dict) -> at.PyTree:
    r"""将扁平化字典还原为嵌套结构

    假设使用 '/' 作为分隔符进行扁平化

    Args:
        tree: 扁平化字典

    Returns:
        还原后的嵌套字典（PyTree）
    """
    return traverse_util.unflatten_dict(tree, sep="/")


def transform_dict(patterns: Mapping[str, str | None], tree: at.PyTree) -> at.PyTree:
    r"""使用模式匹配变换嵌套字典结构

    通过正则表达式模式匹配键名，并将匹配的部分替换为新名称。
    支持使用正则表达式捕获组和反向引用。

    参数 patterns 定义了变换规则：
    - 键：要匹配的正则表达式模式（需完整匹配整个键）
    - 值：替换后的新键名，可为 None（表示删除），可使用 \1, \2 等引用捕获组

    patterns 字典的顺序很重要，只有第一个匹配的图案会被使用。

    Example:
        >>> patterns = {
        ...     r"observation/(.*)": r"obs/\1",  # observation/x -> obs/x
        ...     r"action": "actions",           # action -> actions
        ... }
        >>> transform_dict(patterns, {"observation": {"state": 1}, "action": 2})
        {"obs": {"state": 1}, "actions": 2}

    Args:
        patterns: 旧键到新键的映射（支持正则）
        tree: 要变换的嵌套字典

    Returns:
        变换后的嵌套字典

    Raises:
        ValueError: 如果输出结构无法解扁平化（键冲突）
    """
    data = flatten_dict(tree)

    # 编译正则表达式模式
    compiled = {re.compile(k): v for k, v in patterns.items()}

    output = {}
    for k in data:
        # 尝试每个模式，使用第一个匹配的
        for pattern, repl in compiled.items():
            if pattern.fullmatch(k):
                new_k = pattern.sub(repl, k, count=1) if repl is not None else None
                break
        else:
            # 无匹配时使用原键名
            new_k = k

        if new_k is not None:
            if new_k in output:
                raise ValueError(f"Key '{new_k}' already exists in output")
            output[new_k] = data[k]

    # 验证输出结构可以被解扁平化（避免键冲突如 "a" 和 "a/b" 同时存在）
    names = sorted(output)
    for i in range(len(names) - 1):
        name, next_name = names[i : i + 2]
        if next_name.startswith(name + "/"):
            raise ValueError(f"Leaf '{name}' aliases a node of '{next_name}'")

    return unflatten_dict(output)


def apply_tree(
    tree: at.PyTree[T], selector: at.PyTree[S], fn: Callable[[T, S], T], *, strict: bool = False
) -> at.PyTree[T]:
    # 在 PyTree 结构上应用选择性变换
    #
    # 根据 selector 中定义的选择器，对 tree 中对应位置的元素应用函数 fn。
    # 类似于 PyTree 的 "zip" 操作后映射。
    #
    # Args:
    #     tree: 目标数据树
    #     selector: 选择器树（定义要对哪些键应用变换）
    #     fn: 变换函数，接收 (tree_value, selector_value) 返回新值
    #     strict: 若 True，当 selector 中有键不在 tree 中时报错
    #
    # Returns:
    #     变换后的新树
    tree = flatten_dict(tree)
    selector = flatten_dict(selector)

    def transform(k: str, v: T) -> T:
        if k in selector:
            # 对选中键应用变换
            return fn(v, selector[k])
        # 未选中键保持原样
        return v

    if strict:
        for k in selector:
            if k not in tree:
                raise ValueError(f"Selector key {k} not found in tree")

    return unflatten_dict({k: transform(k, v) for k, v in tree.items()})


def pad_to_dim(x: np.ndarray, target_dim: int, axis: int = -1, value: float = 0.0) -> np.ndarray:
    r"""将数组沿指定轴填充到目标维度

    如果当前维度小于目标维度，用指定值填充；否则保持不变。

    Args:
        x: 输入数组
        target_dim: 目标维度大小
        axis: 要填充的轴（默认最后一个轴）
        value: 填充值（默认 0.0）

    Returns:
        填充后的数组
    """
    current_dim = x.shape[axis]
    if current_dim < target_dim:
        # 构建填充宽度：除目标轴外其他轴不填充
        pad_width = [(0, 0)] * len(x.shape)
        pad_width[axis] = (0, target_dim - current_dim)
        return np.pad(x, pad_width, constant_values=value)
    return x


def make_bool_mask(*dims: int) -> tuple[bool, ...]:
    r"""创建布尔掩码

    根据指定维度创建 True/False 交替的布尔掩码。
    正数表示 True 的个数，负数表示 False 的个数。

    Example:
        >>> make_bool_mask(2, -2, 2)
        (True, True, False, False, True, True)
        >>> make_bool_mask(2, 0, 2)  # 0 不产生任何元素
        (True, True, True, True)

    Args:
        dims: 维度指定（正数为 True 个数，负数为 False 个数）

    Returns:
        布尔元组掩码
    """
    result = []
    for dim in dims:
        if dim > 0:
            result.extend([True] * (dim))
        else:
            result.extend([False] * (-dim))
    return tuple(result)


def _assert_quantile_stats(norm_stats: at.PyTree[NormStats]) -> None:
    # 验证归一化统计信息包含分位数
    #
    # 使用分位数归一化时，每个统计信息必须包含 q01 和 q99 字段。
    #
    # Args:
    #     norm_stats: 归一化统计信息树
    #
    # Raises:
    #     ValueError: 如果任何统计信息缺少 q01 或 q99
    for k, v in flatten_dict(norm_stats).items():
        if v.q01 is None or v.q99 is None:
            raise ValueError(
                f"quantile stats must be provided if use_quantile_norm is True. Key {k} is missing q01 or q99."
            )
