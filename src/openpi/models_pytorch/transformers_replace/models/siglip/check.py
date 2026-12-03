# SigLIP transformers 替换检查模块
#
# 本模块用于验证 transformers_replace 是否正确安装。
# 由于本项目中使用了修改版的 transformers 模型实现（位于 transformers_replace 目录），
# 需要确保 transformers 库的版本与预期一致。
#
# check_whether_transformers_replace_is_installed_correctly():
#     检查 transformers 库的版本是否为 4.53.2，这是本项目所需的特定版本。
#     如果版本不匹配，可能会导致兼容性问题。
#
# 使用示例：
#     >>> from transformers.models.siglip import check
#     >>> if check.check_whether_transformers_replace_is_installed_correctly():
#     ...     print("transformers_replace 安装正确")
#     ... else:
#     ...     print("transformers_replace 版本不匹配，请安装 transformers==4.53.2")
#
# 相关配置：
#     - 正确版本：transformers==4.53.2
#     - 安装命令：uv pip install transformers==4.53.2
#     - 替换命令：cp -r ./src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/
import transformers

def check_whether_transformers_replace_is_installed_correctly():
    # 检查 transformers_replace 是否正确安装。
    #
    # 验证 transformers 库的版本是否为 4.53.2。
    # 这是确保自定义模型实现（transformers_replace）与底层库兼容的关键检查。
    #
    # 返回:
    #     bool: 如果 transformers 版本为 4.53.2 则返回 True，否则返回 False
    #
    # 示例:
    #     >>> is_correct = check_whether_transformers_replace_is_installed_correctly()
    #     >>> print(f"安装正确: {is_correct}")
    return transformers.__version__ == "4.53.2"