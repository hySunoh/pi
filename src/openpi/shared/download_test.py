# 下载模块的测试文件。
#
# 此模块包含对 download.py 中功能的单元测试，主要测试：
# - 本地文件下载/路径解析
# - Google Cloud Storage 文件下载
# - Google Cloud Storage 目录下载
# - fsspec 集成测试
# - 缓存机制验证
#
# 测试使用 pytest 框架，并配置了会话级别的 fixture 来设置临时缓存目录，
# 确保测试不会污染用户的实际缓存数据。
import pathlib

import pytest

import openpi.shared.download as download


@pytest.fixture(scope="session", autouse=True)
def set_openpi_data_home(tmp_path_factory):
    # 设置临时缓存目录的 pytest fixture。
    #
    # 此 fixture 在测试会话开始时执行，设置 OPENPI_DATA_HOME 环境变量
    # 指向临时目录，确保测试不会使用或污染用户的实际缓存数据。
    #
    # Args:
    #     tmp_path_factory: pytest 提供的临时路径工厂
    #
    # Yields:
    # 创建临时目录
    temp_dir = tmp_path_factory.mktemp("openpi_data")
    with pytest.MonkeyPatch().context() as mp:
        # 设置环境变量指向临时目录
        mp.setenv("OPENPI_DATA_HOME", str(temp_dir))
        yield


def test_download_local(tmp_path: pathlib.Path):
    # 测试本地文件路径处理。
    #
    # 验证：
    # - 本地文件路径正确解析并返回绝对路径
    # - 不存在的文件引发 FileNotFoundError
    #
    # Args:
    #     tmp_path: pytest 提供的临时路径
    # 创建一个测试文件
    local_path = tmp_path / "local"
    local_path.touch()

    # 测试正常下载（本地文件直接返回路径）
    result = download.maybe_download(str(local_path))
    # 验证返回的路径正确
    assert result == local_path

    # 测试不存在的文件引发错误
    with pytest.raises(FileNotFoundError):
        # bogus 是不存在的文件路径
        download.maybe_download("bogus")


def test_download_gs_dir():
    # 测试从 Google Cloud Storage 下载目录。
    #
    # 验证：
    # - 可以成功下载 GCS 目录
    # - 第二次下载返回相同的本地路径（缓存命中）
    # GCS 测试目录路径
    remote_path = "gs://openpi-assets/testdata/random"

    # 第一次下载
    local_path = download.maybe_download(remote_path)
    # 验证下载成功
    assert local_path.exists()

    # 第二次下载应该返回相同的缓存路径
    new_local_path = download.maybe_download(remote_path)
    # 验证缓存机制工作正常
    assert new_local_path == local_path


def test_download_gs():
    # 测试从 Google Cloud Storage 下载单个文件。
    #
    # 验证：
    # - 可以成功下载 GCS 文件
    # - 第二次下载返回相同的本地路径（缓存命中）
    # GCS 测试文件路径
    remote_path = "gs://openpi-assets/testdata/random/random_512kb.bin"

    # 第一次下载
    local_path = download.maybe_download(remote_path)
    # 验证下载成功
    assert local_path.exists()

    # 第二次下载应该返回相同的缓存路径
    new_local_path = download.maybe_download(remote_path)
    # 验证缓存机制工作正常
    assert new_local_path == local_path


def test_download_fsspec():
    # 测试 fsspec 集成和额外参数传递。
    #
    # 验证：
    # - 可以通过 fsspec 下载文件
    # - 可以传递额外的 fsspec 参数（如匿名访问令牌）
    # - 缓存机制正常工作
    # 使用公开可访问的 GCS 文件
    remote_path = "gs://big_vision/paligemma_tokenizer.model"

    # 使用匿名访问令牌下载
    local_path = download.maybe_download(remote_path, gs={"token": "anon"})
    # 验证下载成功
    assert local_path.exists()

    # 第二次下载应该返回相同的缓存路径
    new_local_path = download.maybe_download(remote_path, gs={"token": "anon"})
    # 验证缓存机制工作正常
    assert new_local_path == local_path
