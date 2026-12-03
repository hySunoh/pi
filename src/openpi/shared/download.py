# 文件下载和缓存管理模块。
#
# 此模块提供从远程文件系统（如 Google Cloud Storage）下载文件到本地缓存的功能，
# 并支持并发安全、缓存过期和权限管理。
#
# 主要功能：
# - maybe_download: 下载文件或目录到本地缓存
# - get_cache_dir: 获取缓存目录路径
# - 自动缓存过期管理（基于时间戳）
# - 文件权限设置（支持容器化运行时）
# - 下载进度显示
#
# 环境变量：
#     OPENPI_DATA_HOME: 控制缓存目录路径，默认为 ~/.cache/openpi
#
# 示例：
#     from openpi.shared import download
#
#     # 下载文件
#     local_path = download.maybe_download("gs://bucket/path/to/file")
#
#     # 强制重新下载
#     local_path = download.maybe_download("gs://bucket/path/to/file", force_download=True)
import concurrent.futures
import datetime
import logging
import os
import pathlib
import re
import shutil
import stat
import subprocess
import time
import urllib.parse

import filelock
import fsspec
import fsspec.generic
import tqdm_loggable.auto as tqdm

# 控制缓存目录路径的环境变量，默认使用 ~/.cache/openpi
_OPENPI_DATA_HOME = "OPENPI_DATA_HOME"
DEFAULT_CACHE_DIR = "~/.cache/openpi"

# 创建模块级日志记录器
logger = logging.getLogger(__name__)


def get_cache_dir() -> pathlib.Path:
    # 获取缓存目录路径。
    #
    # 从环境变量 OPENPI_DATA_HOME 获取缓存目录，或使用默认值 ~/.cache/openpi。
    # 如果目录不存在，则创建它，并设置适当的权限。
    #
    # Returns:
    #     缓存目录的绝对路径（pathlib.Path 对象）
    #
    # Note:
    #     此函数在多进程环境下是安全的。
    # 从环境变量获取缓存目录，展开用户目录并解析为绝对路径
    cache_dir = pathlib.Path(os.getenv(_OPENPI_DATA_HOME, DEFAULT_CACHE_DIR)).expanduser().resolve()
    # 创建目录（包括父目录）如果不存在
    cache_dir.mkdir(parents=True, exist_ok=True)
    # 设置目录权限
    _set_folder_permission(cache_dir)
    return cache_dir


def maybe_download(url: str, *, force_download: bool = False, **kwargs) -> pathlib.Path:
    r"""将文件或目录从远程文件系统下载到本地缓存，并返回本地路径。

    如果本地文件已存在且未过期，则直接返回本地路径而不重新下载。
    此函数在多进程环境下是安全的，使用文件锁防止并发下载冲突。

    Args:
        url: 要下载的文件的 URL，支持本地路径和各种远程协议（如 gs://, s3://, http://）
        force_download: 如果为 True，即使文件已在缓存中也重新下载
        **kwargs: 传递给 fsspec 的额外参数

    Returns:
        下载文件的本地绝对路径。该路径保证存在。

    Raises:
        FileNotFoundError: 如果 URL 是本地路径但文件不存在
        PermissionError: 如果下载过程中遇到权限问题

    Example:
        # 下载 Google Cloud Storage 文件
        local_path = maybe_download("gs://bucket/path/to/file.txt")

        # 下载目录
        local_path = maybe_download("gs://bucket/path/to/directory/")

        # 使用匿名访问
        local_path = maybe_download("gs://bucket/file", gs={"token": "anon"})
    """
    # 不使用 fsspec 解析 URL，以避免不必要的远程文件系统连接
    parsed = urllib.parse.urlparse(url)

    # 如果是本地路径，直接处理
    if parsed.scheme == "":
        path = pathlib.Path(url)
        if not path.exists():
            # 本地文件不存在
            raise FileNotFoundError(f"File not found at {url}")
        return path.resolve()

    cache_dir = get_cache_dir()

    # 构建本地缓存路径：cache_dir/netloc/path
    local_path = cache_dir / parsed.netloc / parsed.path.strip("/")
    local_path = local_path.resolve()

    # 检查是否需要使缓存失效
    invalidate_cache = False
    if local_path.exists():
        if force_download or _should_invalidate_cache(cache_dir, local_path):
            # 强制下载或缓存已过期
            invalidate_cache = True
        else:
            # 缓存有效，直接返回
            return local_path

    try:
        # 使用文件锁确保多进程安全
        lock_path = local_path.with_suffix(".lock")
        with filelock.FileLock(lock_path):
            # 确保锁文件具有一致的权限
            _ensure_permissions(lock_path)
            # 如果缓存已过期，先删除现有缓存
            if invalidate_cache:
                # 删除过期的缓存项
                logger.info(f"Removing expired cached entry: {local_path}")
                if local_path.is_dir():
                    shutil.rmtree(local_path)
                else:
                    local_path.unlink()

            # 取得文件锁后再次检查缓存，避免重复下载。
            if not local_path.exists():
                # 下载数据到临时路径
                # 开始下载
                logger.info(f"Downloading {url} to {local_path}")
                # 临时下载路径
                scratch_path = local_path.with_suffix(".partial")
                # Route openpi-assets through gsutil to avoid gcsfs auth issues with this bucket.
                # All other gs:// URLs (e.g. big_vision) continue to use gcsfs as normal.
                if parsed.scheme == "gs" and parsed.netloc == "openpi-assets":
                    _download_gsutil(url, scratch_path, **kwargs)
                else:
                    _download_fsspec(url, scratch_path, **kwargs)

                # 移动到最终位置并设置权限
                shutil.move(scratch_path, local_path)
                _ensure_permissions(local_path)

    except PermissionError as e:
        # 权限错误时提供清理建议
        msg = (
            f"Local file permission error was encountered while downloading {url}. "
            f"Please try again after removing the cached data using: `rm -rf {local_path}*`"
        )
        raise PermissionError(msg) from e

    return local_path


# 使用 gsutil 下载 openpi-assets；未安装 gsutil 时回退到 fsspec。
def _download_gsutil(url: str, local_path: pathlib.Path, **kwargs) -> None:
    """Download a file or directory from GCS using gsutil if available, otherwise fall back to gcsfs."""
    if shutil.which("gsutil") is None:
        logger.warning(
            "gsutil not found, falling back to gcsfs. This may fail if GCP credentials are not configured correctly."
        )
        _download_fsspec(url, local_path, **kwargs)
        return
    local_path.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["gsutil", "-m", "cp", "-r", f"{url}/*", str(local_path)],
        check=True,
    )


def _download_fsspec(url: str, local_path: pathlib.Path, **kwargs) -> None:
    r"""使用 fsspec 从远程文件系统下载文件。

    内部函数，用于实际执行下载操作，支持文件和目录下载，
    并显示下载进度条。

    Args:
        url: 远程文件或目录的 URL
        local_path: 本地保存路径
        **kwargs: 传递给 fsspec 的额外参数
    """
    # 获取文件系统对象
    fs, _ = fsspec.core.url_to_fs(url, **kwargs)
    info = fs.info(url)
    # 判断是否为目录：文件夹表示为 0 字节对象且以斜杠结尾
    if is_dir := (info["type"] == "directory" or (info["size"] == 0 and info["name"].endswith("/"))):
        # 计算目录总大小
        total_size = fs.du(url)
    else:
        # 文件大小
        total_size = info["size"]
    # 显示进度条并执行下载
    with tqdm.tqdm(total=total_size, unit="iB", unit_scale=True, unit_divisor=1024) as pbar:
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = executor.submit(fs.get, url, local_path, recursive=is_dir)
        # 定期更新进度条
        while not future.done():
            # 计算当前已下载大小
            current_size = sum(f.stat().st_size for f in [*local_path.rglob("*"), local_path] if f.is_file())
            # 更新进度
            pbar.update(current_size - pbar.n)
            time.sleep(1)
        # 确保进度条到达 100%
        pbar.update(total_size - pbar.n)


def _set_permission(path: pathlib.Path, target_permission: int):
    r"""设置文件或目录权限。

    chmod 需要设置可执行权限，因此如果权限已匹配则跳过。

    Args:
        path: 要设置权限的路径
        target_permission: 目标权限模式（八进制）
    """
    # 如果权限已匹配，则跳过
    if path.stat().st_mode & target_permission == target_permission:
        logger.debug(f"Skipping {path} because it already has correct permissions")
        return
    path.chmod(target_permission)
    logger.debug(f"Set {path} to {target_permission}")


def _set_folder_permission(folder_path: pathlib.Path) -> None:
    r"""设置目录权限为可读、可写和可搜索。

    Args:
        folder_path: 要设置权限的目录路径
    """
    # 设置用户、组和其他用户的读、写、执行权限
    _set_permission(folder_path, stat.S_IRWXU | stat.S_IRWXG | stat.S_IRWXO)


def _ensure_permissions(path: pathlib.Path) -> None:
    r"""确保缓存目录及其内容具有正确的权限。

    由于我们与容器化运行时以及训练脚本共享缓存目录，
    需要确保缓存目录具有正确的权限，以便不同用户/容器都能访问。

    Args:
        path: 要设置权限的路径（文件或目录）
    """

    def _setup_folder_permission_between_cache_dir_and_path(path: pathlib.Path) -> None:
        # 设置从缓存目录到目标路径之间所有目录的权限。
        cache_dir = get_cache_dir()
        # 获取相对路径
        relative_path = path.relative_to(cache_dir)
        moving_path = cache_dir
        # 遍历路径的每一部分，逐个设置权限
        for part in relative_path.parts:
            _set_folder_permission(moving_path / part)
            moving_path = moving_path / part

    def _set_file_permission(file_path: pathlib.Path) -> None:
        r"""设置文件为可读和可写，如果是脚本则保留可执行权限。
        """
        # 基础读写权限：用户、组和其他用户
        file_rw = stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IWGRP | stat.S_IROTH | stat.S_IWOTH
        # 如果文件原本有可执行权限，则保留
        if file_path.stat().st_mode & 0o100:
            _set_permission(file_path, file_rw | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        else:
            _set_permission(file_path, file_rw)

    # 设置从缓存目录到目标路径的所有目录权限
    _setup_folder_permission_between_cache_dir_and_path(path)
    # 遍历目录下的所有文件和子目录，设置权限
    for root, dirs, files in os.walk(str(path)):
        root_path = pathlib.Path(root)
        for file in files:
            file_path = root_path / file
            _set_file_permission(file_path)

        for dir in dirs:
            dir_path = root_path / dir
            _set_folder_permission(dir_path)


def _get_mtime(year: int, month: int, day: int) -> float:
    r"""获取指定日期午夜 UTC 时间的修改时间戳（mtime）。

    Args:
        year: 年份
        month: 月份
        day: 日期

    Returns:
        对应日期的 Unix 时间戳
    """
    date = datetime.datetime(year, month, day, tzinfo=datetime.UTC)
    return time.mktime(date.timetuple())


# 相对路径到过期时间戳的映射（mtime 格式），使用正则表达式匹配
# 从上到下进行部分匹配，选择第一个匹配的项
# 只有当缓存项的时间戳比过期时间戳新时，才会保留缓存项
# 用于控制特定检查点或数据集的缓存过期时间
_INVALIDATE_CACHE_DIRS: dict[re.Pattern, float] = {
    re.compile("openpi-assets/checkpoints/pi0_aloha_pen_uncap"): _get_mtime(2025, 2, 17),
    re.compile("openpi-assets/checkpoints/pi0_libero"): _get_mtime(2025, 2, 6),
    re.compile("openpi-assets/checkpoints/"): _get_mtime(2025, 2, 3),
}


def _should_invalidate_cache(cache_dir: pathlib.Path, local_path: pathlib.Path) -> bool:
    r"""检查缓存是否已过期，如果过期则返回 True。

    根据 _INVALIDATE_CACHE_DIRS 中定义的规则，检查缓存项是否需要失效。
    如果缓存项的修改时间早于对应的过期时间戳，则认为已过期。

    Args:
        cache_dir: 缓存目录的根路径
        local_path: 缓存项的本地路径

    Returns:
        如果缓存已过期返回 True，否则返回 False

    Raises:
        AssertionError: 如果 local_path 不存在
    """

    # 确保文件存在
    assert local_path.exists(), f"File not found at {local_path}"

    # 获取相对于缓存目录的路径
    relative_path = str(local_path.relative_to(cache_dir))
    # 遍历过期规则，从上到下匹配第一个适用的规则
    for pattern, expire_time in _INVALIDATE_CACHE_DIRS.items():
        if pattern.match(relative_path):
            # 如果修改时间不晚于过期时间戳，则使缓存失效
            return local_path.stat().st_mtime <= expire_time

    # 没有匹配的规则，缓存不过期
    return False
