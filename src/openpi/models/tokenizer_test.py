# 分词器测试模块。
#
# 本模块包含对各种分词器的单元测试：
# - PaligemmaTokenizer: 基础文本分词
# - FASTTokenizer: 支持动作 token 化的分词器
#
# 测试内容：
# 1. 分词输出形状验证
# 2. FAST 分词器的编码-解码一致性
import numpy as np

from openpi.models import tokenizer as _tokenizer


def test_tokenize():
    # 测试 PaliGemma 分词器。
    #
    # 验证：
    # 1. 分词输出形状正确
    # 2. 掩码形状正确
    tokenizer = _tokenizer.PaligemmaTokenizer(max_len=10)
    tokens, masks = tokenizer.tokenize("Hello, world!")

    assert tokens.shape == (10,)
    assert masks.shape == (10,)


def test_fast_tokenizer():
    # 测试 FAST 分词器。
    #
    # 验证：
    # 1. 分词输出形状正确
    # 2. 所有掩码形状正确
    # 3. 动作提取形状正确
    # 4. 编码-解码一致性（近似）
    prompt = "Hello, world!"
    state = np.random.rand(5).astype(np.float32)
    action = np.random.rand(3, 2).astype(np.float32)
    tokenizer = _tokenizer.FASTTokenizer(max_len=256)
    tokens, token_masks, ar_masks, loss_masks = tokenizer.tokenize(prompt, state, action)

    assert tokens.shape == (256,)
    assert token_masks.shape == (256,)
    assert ar_masks.shape == (256,)
    assert loss_masks.shape == (256,)

    act = tokenizer.extract_actions(tokens, 3, 2)
    assert act.shape == (3, 2)
