# 分词器模块。
#
# 本模块实现了多种分词器，用于将文本、状态和动作转换为模型可用的 token 序列：
# - PaligemmaTokenizer: PaliGemma 基础分词器
# - FASTTokenizer: FAST 模型分词器（支持动作 token 化）
# - BinningTokenizer: 标准 RT-2 / OpenVLA 风格分词器
# - FSQTokenizer: FSQ 分词器（来自 FAST 论文基线）
#
# 分词器负责：
# 1. 将文本提示分词
# 2. 将状态离散化
# 3. 将动作编码为 tokens（或解码 tokens 为动作）
# 4. 生成适当的掩码（输入掩码、自回归掩码、损失掩码）
import logging
import os

import jax
import numpy as np
import orbax.checkpoint as ocp
import sentencepiece
from transformers import AutoProcessor

import openpi.models.utils.fsq_tokenizer as fsq_tokenizer
import openpi.shared.download as download


class PaligemmaTokenizer:
    # PaliGemma 基础分词器。
    #
    # 用于 Pi0 和 Pi05 模型，处理文本和状态的分词。
    #
    # 属性:
    #     _max_len: 最大序列长度
    #     _tokenizer: SentencePiece 分词器
    def __init__(self, max_len: int = 48):
        # 初始化分词器。
        #
        # 参数:
        #     max_len: 最大序列长度
        self._max_len = max_len

        # 下载 PaliGemma 分词器
        path = download.maybe_download("gs://big_vision/paligemma_tokenizer.model", gs={"token": "anon"})
        with path.open("rb") as f:
            self._tokenizer = sentencepiece.SentencePieceProcessor(model_proto=f.read())

    def tokenize(self, prompt: str, state: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        # 将提示和状态分词。
        #
        # 参数:
        #     prompt: 文本提示
        #     state: 状态数组（可选）
        #
        # 返回:
        #     (tokens, mask) 元组
        # 清理文本
        cleaned_text = prompt.strip().replace("_", " ").replace("\n", " ")
        if state is not None:
            # Pi05 格式：状态是离散语言输入的一部分
            # 将状态离散化为 256 个离散区间
            discretized_state = np.digitize(state, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
            state_str = " ".join(map(str, discretized_state))
            full_prompt = f"Task: {cleaned_text}, State: {state_str};\nAction: "
            tokens = self._tokenizer.encode(full_prompt, add_bos=True)
        else:
            # Pi0 格式：状态是连续动作专家输入的一部分
            # 单独分词 "\n" 作为 "答案开始" token
            tokens = self._tokenizer.encode(cleaned_text, add_bos=True) + self._tokenizer.encode("\n")
        tokens_len = len(tokens)
        if tokens_len < self._max_len:
            # 填充
            padding = [False] * (self._max_len - tokens_len)
            mask = [True] * tokens_len + padding
            tokens = tokens + padding
        else:
            if len(tokens) > self._max_len:
                logging.warning(
                    f"Token length ({len(tokens)}) exceeds max length ({self._max_len}), truncating. "
                    "Consider increasing the `max_token_len` in your model config if this happens frequently."
                )
            tokens = tokens[: self._max_len]
            mask = [True] * self._max_len

        return np.asarray(tokens), np.asarray(mask)


class FASTTokenizer:
    # FAST 模型分词器。
    #
    # 用于 Pi0-FAST 模型，结合 PaliGemma 分词器和 FAST 动作分词器。
    #
    # 属性:
    #     _max_len: 最大序列长度
    #     _paligemma_tokenizer: PaliGemma 分词器
    #     _fast_tokenizer: FAST 动作分词器
    #     _fast_skip_tokens: 跳过的特殊 token 数
    def __init__(self, max_len: int = 256, fast_tokenizer_path: str = "physical-intelligence/fast"):
        # 初始化 FAST 分词器。
        #
        # 参数:
        #     max_len: 最大序列长度
        #     fast_tokenizer_path: FAST 分词器路径
        self._max_len = max_len

        # 下载 PaliGemma 分词器
        path = download.maybe_download("gs://big_vision/paligemma_tokenizer.model", gs={"token": "anon"})
        with path.open("rb") as f:
            self._paligemma_tokenizer = sentencepiece.SentencePieceProcessor(model_proto=f.read())

        # 实例化 FAST 分词器
        self._fast_tokenizer = AutoProcessor.from_pretrained(fast_tokenizer_path, trust_remote_code=True)
        # 跳过 PaliGemma 词表最后的 128 个特殊 token
        self._fast_skip_tokens = 128

    def tokenize(
        self, prompt: str, state: np.ndarray, actions: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # 将提示、状态和动作分词。
        #
        # 参数:
        #     prompt: 文本提示
        #     state: 状态数组
        #     actions: 动作数组（可选，用于训练）
        #
        # 返回:
        #     (tokens, token_mask, ar_mask, loss_mask) 元组
        cleaned_text = prompt.lower().strip().replace("_", " ")

        # Convention:
        # 约定：状态被离散化为 256 个离散区间（假设归一化后范围：[-1, 1]）
        discretized_state = np.digitize(state, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1

        # Convention:
        # 约定：前缀包含提示和状态的字符串表示，后跟 ';'
        state_str = " ".join(map(str, discretized_state))
        prefix = f"Task: {cleaned_text}, State: {state_str};\n"
        prefix_tokens = self._paligemma_tokenizer.encode(prefix, add_bos=True)

        if actions is not None:
            # 使用 FAST 分词器分词动作 -> 映射到 PaliGemma 词表的最后部分
            action_tokens = self._fast_tokenizer(actions[None])[0]
            action_tokens_in_pg = self._act_tokens_to_paligemma_tokens(action_tokens)

            # Convention:
            # 约定：后缀包含 'Action:' 后跟 FAST tokens，后跟 '|'
            postfix_tokens = (
                self._paligemma_tokenizer.encode("Action: ")
                + action_tokens_in_pg.tolist()
                + self._paligemma_tokenizer.encode("|", add_eos=True)
            )
        else:
            postfix_tokens = []

        # 创建输出 token 序列和掩码
        # AR 掩码在前缀（双向注意力）为 0，在后缀（因果注意力）为 1
        tokens = prefix_tokens + postfix_tokens
        token_mask = [True] * len(tokens)
        ar_mask = [0] * len(prefix_tokens) + [1] * len(postfix_tokens)
        # 仅在后缀上计算损失
        loss_mask = [False] * len(prefix_tokens) + [True] * len(postfix_tokens)

        # 填充 tokens 到最大长度
        tokens_len = len(tokens)
        if tokens_len < self._max_len:
            padding = [False] * (self._max_len - tokens_len)
            tokens = tokens + padding
            token_mask = token_mask + padding
            ar_mask = ar_mask + padding
            loss_mask = loss_mask + padding
        else:
            if len(tokens) > self._max_len:
                logging.warning(
                    f"Token length ({len(tokens)}) exceeds max length ({self._max_len}), truncating. "
                    "Consider increasing the `max_token_len` in your model config if this happens frequently."
                )
            tokens = tokens[: self._max_len]
            token_mask = token_mask[: self._max_len]
            ar_mask = ar_mask[: self._max_len]
            loss_mask = loss_mask[: self._max_len]

        return np.asarray(tokens), np.asarray(token_mask), np.asarray(ar_mask), np.asarray(loss_mask)

    def extract_actions(self, tokens: np.ndarray, action_horizon: int, action_dim: int) -> np.ndarray:
        # 从预测的 tokens 中提取动作。
        #
        # 参数:
        #     tokens: 预测的 token 序列
        #     action_horizon: 动作序列长度
        #     action_dim: 动作维度
        #
        # 返回:
        #     动作数组，形状 [action_horizon, action_dim]
        # 解码预测的输出 tokens
        decoded_tokens = self._paligemma_tokenizer.decode(tokens.tolist())

        # 从 FAST 模型输出中提取动作
        if "Action: " not in decoded_tokens:
            return np.zeros((action_horizon, action_dim), dtype=np.float32)

        # 从解码的 tokens 中提取动作
        raw_action_tokens = np.array(
            self._paligemma_tokenizer.encode(decoded_tokens.split("Action: ")[1].split("|")[0].strip())
        )
        action_tokens = self._act_tokens_to_paligemma_tokens(raw_action_tokens)
        return self._fast_tokenizer.decode(
            [action_tokens.tolist()], time_horizon=action_horizon, action_dim=action_dim
        )[0]

    def _act_tokens_to_paligemma_tokens(self, tokens: np.ndarray | list[int]) -> np.ndarray:
        # 将动作 tokens 转换为 PaliGemma tokens。
        #
        # FAST tokens 映射到 PaliGemma 词表的最后部分。
        #
        # 参数:
        #     tokens: 动作 tokens
        #
        # 返回:
        if isinstance(tokens, list):
            tokens = np.array(tokens)
        return self._paligemma_tokenizer.vocab_size() - 1 - self._fast_skip_tokens - tokens


###########################################################################
## The tokenizers below are used for RoboArena baseline implementations. ##
## They are *not* used for pi0-style models.                             ##
###########################################################################


# ##########################################################################
# # 以下分词器用于 RoboArena 基线实现。##
# # 它们*不*用于 pi0 风格的模型。                             ##
# ##########################################################################
class BinningTokenizer:
    r"""
    标准 RT-2 / OpenVLA 风格分箱分词器。

    属性:
        _max_len: 最大序列长度
        _n_bins: 分箱数量
        _paligemma_tokenizer: PaliGemma 分词器
        _fast_skip_tokens: 跳过的特殊 token 数
    """

    def __init__(self, max_len: int = 256, n_bins: int = 256):
        # 初始化分词器。
        #
        # 参数:
        #     max_len: 最大序列长度
        #     n_bins: 分箱数量
        self._max_len = max_len
        self._n_bins = n_bins

        # 下载 PaliGemma 分词器
        path = download.maybe_download("gs://big_vision/paligemma_tokenizer.model", gs={"token": "anon"})
        with path.open("rb") as f:
            self._paligemma_tokenizer = sentencepiece.SentencePieceProcessor(model_proto=f.read())

        # 跳过 PaliGemma 词表最后的 128 个特殊 token
        self._fast_skip_tokens = 128

    def tokenize(
        self, prompt: str, state: np.ndarray, actions: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        r"""将提示和状态分词。

        参数:
            prompt: 文本提示
            state: 状态数组
            actions: 动作数组（必须为 None，动作编码当前不支持）

        返回:
            (tokens, token_mask, ar_mask, targets) 元组

        Raises:
            NotImplementedError: 如果 actions 不为 None。
        """
        cleaned_text = prompt.lower().strip().replace("_", " ")

        # Convention:
        # 约定：状态被离散化为 256 个离散区间（假设归一化后范围：[-1, 1]）
        discretized_state = np.digitize(state, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1

        # Convention:
        # 约定：前缀包含提示和状态的字符串表示，后跟 ';'
        state_str = " ".join(map(str, discretized_state))
        prefix = f"Task: {cleaned_text}, State: {state_str};\n"
        prefix_tokens = self._paligemma_tokenizer.encode(prefix, add_bos=True)

        if actions is not None:
            raise NotImplementedError("BinningTokenizer does not support encoding actions atm (only for inference use)")
        postfix_tokens = []

        # 创建输出 token 序列和掩码
        # AR 掩码在前缀（双向注意力）为 0，在后缀（因果注意力）为 1
        tokens = prefix_tokens + postfix_tokens
        token_mask = [True] * len(tokens)
        ar_mask = [0] * len(prefix_tokens) + [1] * len(postfix_tokens)
        # 仅在后缀上计算损失
        loss_mask = [False] * len(prefix_tokens) + [True] * len(postfix_tokens)

        # 填充 tokens 到最大长度
        tokens_len = len(tokens)
        if tokens_len < self._max_len:
            padding = [False] * (self._max_len - tokens_len)
            tokens = tokens + padding
            token_mask = token_mask + padding
            ar_mask = ar_mask + padding
            loss_mask = loss_mask + padding
        else:
            if len(tokens) > self._max_len:
                logging.warning(
                    f"Token length ({len(tokens)}) exceeds max length ({self._max_len}), truncating. "
                    "Consider increasing the `max_token_len` in your model config if this happens frequently."
                )
            tokens = tokens[: self._max_len]
            token_mask = token_mask[: self._max_len]
            ar_mask = ar_mask[: self._max_len]
            loss_mask = loss_mask[: self._max_len]

        return np.asarray(tokens), np.asarray(token_mask), np.asarray(ar_mask), np.asarray(loss_mask)

    def extract_actions(self, tokens: np.ndarray, action_horizon: int, action_dim: int) -> np.ndarray:
        # 从预测的 tokens 中提取动作。
        #
        # 参数:
        #     tokens: 预测的 token 序列
        #     action_horizon: 动作序列长度
        #     action_dim: 动作维度
        #
        # 返回:
        #     动作数组
        # 解码预测的输出 tokens
        decoded_tokens = self._paligemma_tokenizer.decode(tokens.tolist())

        # 从 FAST 模型输出中提取动作
        if "Action: " not in decoded_tokens:
            return np.zeros((action_horizon, action_dim), dtype=np.float32)

        # 从解码的 tokens 中提取动作
        raw_action_tokens = np.array(
            self._paligemma_tokenizer.encode(decoded_tokens.split("Action: ")[1].split("|")[0].strip())
        )
        action_tokens = self._act_tokens_to_paligemma_tokens(raw_action_tokens)
        if len(action_tokens) < action_horizon * action_dim:
            return np.zeros([action_horizon, action_dim], dtype=np.float32)
        action_tokens = action_tokens[: (action_horizon * action_dim)].reshape([action_horizon, action_dim])
        return action_tokens / self._n_bins * 2 - 1

    def _act_tokens_to_paligemma_tokens(self, tokens: np.ndarray | list[int]) -> np.ndarray:
        # 将动作 tokens 转换为 PaliGemma tokens。
        if isinstance(tokens, list):
            tokens = np.array(tokens)
        return self._paligemma_tokenizer.vocab_size() - 1 - self._fast_skip_tokens - tokens


class FSQTokenizer:
    r"""
    FAST 论文基线的 FSQ 分词器。

    属性:
        _max_len: 最大序列长度
        _params: FSQ 分词器参数
        _fsq_tokenizer: FSQ 分词器实例
        _tokenize_fn: JIT 编译的分词函数
        _detokenize_fn: JIT 编译的解分词函数
        _paligemma_tokenizer: PaliGemma 分词器
        _fast_skip_tokens: 跳过的特殊 token 数
    """

    def __init__(self, max_len: int = 256, fsq_tokenizer_path: str | None = None):
        # 初始化 FSQ 分词器。
        #
        # 参数:
        #     max_len: 最大序列长度
        #     fsq_tokenizer_path: FSQ 分词器检查点路径
        self._max_len = max_len

        assert fsq_tokenizer_path is not None, "fsq_tokenizer_path must be provided"
        # 下载分词器
        path = download.maybe_download(fsq_tokenizer_path)
        tok_path = os.path.join(path, os.listdir(path)[0])

        # 从路径中分割 step
        step = int(tok_path.split("/")[-1])
        base_path = tok_path.rsplit("/", 1)[0]

        mgr = ocp.CheckpointManager(
            base_path,
            item_handlers={
                "params": ocp.StandardCheckpointHandler(),
                "opt_state": ocp.StandardCheckpointHandler(),
                "config": ocp.JsonCheckpointHandler(),
            },
            options=ocp.CheckpointManagerOptions(max_to_keep=1),
        )

        try:
            restored = mgr.restore(
                step, args=ocp.args.Composite(config=ocp.args.JsonRestore(), params=ocp.args.StandardRestore())
            )
            config = restored["config"]
            self._params = restored["params"]
            self._fsq_tokenizer = fsq_tokenizer.FsqAttentionTokenizer(**config)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load FSQ tokenizer checkpoint from {fsq_tokenizer_path}. Error: {e!s}"
            ) from e

        # 编译分词和解分词函数
        self._tokenize_fn = jax.jit(
            lambda params, x: self._fsq_tokenizer.apply({"params": params}, x, method=self._fsq_tokenizer.tokenize)
        )
        self._detokenize_fn = jax.jit(
            lambda params, x: self._fsq_tokenizer.apply({"params": params}, x, method=self._fsq_tokenizer.detokenize)
        )

        # 下载 PaliGemma 分词器
        path = download.maybe_download("gs://big_vision/paligemma_tokenizer.model", gs={"token": "anon"})
        with path.open("rb") as f:
            self._paligemma_tokenizer = sentencepiece.SentencePieceProcessor(model_proto=f.read())

        # 跳过 PaliGemma 词表最后的 128 个特殊 token
        self._fast_skip_tokens = 128

    def tokenize(
        self, prompt: str, state: np.ndarray, actions: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # 将提示和状态分词。
        #
        # 参数:
        #     prompt: 文本提示
        #     state: 状态数组
        #     actions: 动作数组（必须为 None，动作编码当前不支持）
        #
        # 返回:
        #     (tokens, token_mask, ar_mask, loss_mask) 元组
        cleaned_text = prompt.lower().strip().replace("_", " ")

        # Convention:
        # 约定：状态被离散化为 256 个离散区间（假设归一化后范围：[-1, 1]）
        discretized_state = np.digitize(state, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1

        # Convention:
        # 约定：前缀包含提示和状态的字符串表示，后跟 ';'
        state_str = " ".join(map(str, discretized_state))
        prefix = f"Task: {cleaned_text}, State: {state_str};\n"
        prefix_tokens = self._paligemma_tokenizer.encode(prefix, add_bos=True)

        if actions is not None:
            raise NotImplementedError("FSQTokenizer does not support encoding actions atm (only for inference use)")
        postfix_tokens = []

        # 创建输出 token 序列和掩码
        # AR 掩码在前缀（双向注意力）为 0，在后缀（因果注意力）为 1
        tokens = prefix_tokens + postfix_tokens
        token_mask = [True] * len(tokens)
        ar_mask = [0] * len(prefix_tokens) + [1] * len(postfix_tokens)
        # 仅在后缀上计算损失
        loss_mask = [False] * len(prefix_tokens) + [True] * len(postfix_tokens)

        # 填充 tokens 到最大长度
        tokens_len = len(tokens)
        if tokens_len < self._max_len:
            padding = [False] * (self._max_len - tokens_len)
            tokens = tokens + padding
            token_mask = token_mask + padding
            ar_mask = ar_mask + padding
            loss_mask = loss_mask + padding
        else:
            if len(tokens) > self._max_len:
                logging.warning(
                    f"Token length ({len(tokens)}) exceeds max length ({self._max_len}), truncating. "
                    "Consider increasing the `max_token_len` in your model config if this happens frequently."
                )
            tokens = tokens[: self._max_len]
            token_mask = token_mask[: self._max_len]
            ar_mask = ar_mask[: self._max_len]
            loss_mask = loss_mask[: self._max_len]

        return np.asarray(tokens), np.asarray(token_mask), np.asarray(ar_mask), np.asarray(loss_mask)

    def extract_actions(self, tokens: np.ndarray, action_horizon: int, action_dim: int) -> np.ndarray:
        # 从预测的 tokens 中提取动作。
        #
        # 参数:
        #     tokens: 预测的 token 序列
        #     action_horizon: 动作序列长度
        #     action_dim: 动作维度
        #
        # 返回:
        #     动作数组
        # 解码预测的输出 tokens
        decoded_tokens = self._paligemma_tokenizer.decode(tokens.tolist())

        # 从 FAST 模型输出中提取动作
        if "Action: " not in decoded_tokens:
            return np.zeros((action_horizon, action_dim), dtype=np.float32)

        # 从解码的 tokens 中提取动作
        raw_action_tokens = np.array(
            self._paligemma_tokenizer.encode(decoded_tokens.split("Action: ")[1].split("|")[0].strip())
        )
        action_tokens = self._act_tokens_to_paligemma_tokens(raw_action_tokens)
        try:
            # 将计算移动到 CPU 并即时编译
            device = jax.devices("cpu")[0]
            with jax.default_device(device):
                detok_act = self._detokenize_fn(self._params, action_tokens[None, ...])[0]
            return detok_act[: action_horizon * action_dim].reshape([action_horizon, action_dim])
        except Exception as e:
            logging.warning(f"Error decoding FSQ: {e}")
            return np.zeros((action_horizon, action_dim))

    def _act_tokens_to_paligemma_tokens(self, tokens: np.ndarray | list[int]) -> np.ndarray:
        # 将动作 tokens 转换为 PaliGemma tokens。
        if isinstance(tokens, list):
            tokens = np.array(tokens)
        return self._paligemma_tokenizer.vocab_size() - 1 - self._fast_skip_tokens - tokens
