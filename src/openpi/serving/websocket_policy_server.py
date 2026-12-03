# WebSocket策略服务器模块。
#
# 本模块实现了一个基于WebSocket协议的策略服务器，用于接收观测数据并返回推理得到的动作。
# 对应的客户端实现可参考 websocket_client_policy.py 文件。
#
# 主要功能：
# - 通过WebSocket协议提供策略推理服务
# - 支持健康检查端点 (/healthz)
# - 使用msgpack进行数据序列化/反序列化
# - 提供服务器端时序统计信息
#
# Main features:
import asyncio
import http
import logging
import time
import traceback

from openpi_client import base_policy as _base_policy
from openpi_client import msgpack_numpy
import websockets.asyncio.server as _server
import websockets.frames

# 创建模块级日志记录器
logger = logging.getLogger(__name__)


class WebsocketPolicyServer:
    r"""WebSocket策略服务器类。

    通过WebSocket协议提供策略服务。客户端实现可参考 websocket_client_policy.py 文件。

    当前仅实现了 `load` 和 `infer` 方法。
    """

    def __init__(
        self,
        policy: _base_policy.BasePolicy,
        host: str = "0.0.0.0",
        port: int | None = None,
        metadata: dict | None = None,
    ) -> None:
        # 初始化WebSocket策略服务器。
        #
        # 参数 (Args):
        #     policy: 策略实例，用于执行推理。
        #     host: 服务器监听地址，默认为 "0.0.0.0"。
        #     port: 服务器监听端口，默认为 None（自动选择）。
        #     metadata: 元数据字典，将在连接时发送给客户端。
        # 存储策略实例
        self._policy = policy
        # 服务器监听地址
        self._host = host
        # 服务器监听端口
        self._port = port
        # 元数据（如果未提供则使用空字典）
        self._metadata = metadata or {}
        # 设置websockets服务器的日志级别为INFO
        logging.getLogger("websockets.server").setLevel(logging.INFO)

    def serve_forever(self) -> None:
        # 启动服务器并永久运行（阻塞方法）。
        #
        # 此方法会阻塞当前线程，直到服务器停止。
        # 运行异步事件循环
        asyncio.run(self.run())

    async def run(self):
        # 异步运行WebSocket服务器。
        #
        # 配置并启动WebSocket服务器，处理传入的连接请求。
        # 创建WebSocket服务器上下文管理器
        async with _server.serve(
            # 连接处理函数
            self._handler,
            # 监听地址
            self._host,
            # 监听端口
            self._port,
            # 禁用压缩以提高性能
            compression=None,
            # 不限制消息大小
            max_size=None,
            # 健康检查处理函数
            process_request=_health_check,
        ) as server:
            # 永久运行服务器
            await server.serve_forever()

    async def _handler(self, websocket: _server.ServerConnection):
        # 处理单个WebSocket连接。
        #
        # 处理客户端连接的整个生命周期，包括接收观测数据、
        # 执行策略推理、返回动作数据。
        #
        # 参数 (Args):
        #     websocket: WebSocket服务器连接对象。
        # 记录客户端连接信息
        logger.info(f"Connection from {websocket.remote_address} opened")
        # 创建msgpack打包器，用于序列化数据
        packer = msgpack_numpy.Packer()

        # 首先发送元数据给客户端
        await websocket.send(packer.pack(self._metadata))

        # 记录上一次请求的总处理时间
        prev_total_time = None
        # 主循环：持续处理客户端请求
        while True:
            try:
                # 记录请求开始时间
                start_time = time.monotonic()
                # 接收并反序列化观测数据
                obs = msgpack_numpy.unpackb(await websocket.recv())

                # 记录推理开始时间
                infer_time = time.monotonic()
                # 执行策略推理，获取动作
                action = self._policy.infer(obs)
                # 计算推理耗时
                infer_time = time.monotonic() - infer_time

                # 在动作数据中添加服务器时序统计信息
                action["server_timing"] = {
                    # 推理耗时（毫秒）
                    "infer_ms": infer_time * 1000,
                }
                # 如果存在上一次请求的总耗时，也添加到响应中
                if prev_total_time is not None:
                    # 我们只能记录上一次的总耗时，因为我们也想包含发送时间。
                    action["server_timing"]["prev_total_ms"] = prev_total_time * 1000

                # 序列化并发送动作数据给客户端
                await websocket.send(packer.pack(action))
                # 计算本次请求的总耗时（包括接收、推理、发送）
                prev_total_time = time.monotonic() - start_time

            except websockets.ConnectionClosed:
                # 客户端连接已关闭，记录日志并退出循环
                logger.info(f"Connection from {websocket.remote_address} closed")
                break
            except Exception:
                # 发生异常时，发送错误追踪信息给客户端
                await websocket.send(traceback.format_exc())
                # 关闭连接并返回内部错误码
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error. Traceback included in previous frame.",
                )
                # 重新抛出异常，让上层处理
                raise


def _health_check(connection: _server.ServerConnection, request: _server.Request) -> _server.Response | None:
    # 处理健康检查请求。
    #
    # 用于Kubernetes等系统的健康检查，检查服务器是否正常运行。
    #
    # 参数 (Args):
    #     connection: WebSocket连接对象。
    #     request: HTTP请求对象。
    #
    # 返回 (Returns):
    #     如果是健康检查请求则返回OK响应，否则返回None继续正常处理。
    # 检查请求路径是否为健康检查端点
    if request.path == "/healthz":
        # 返回HTTP 200 OK响应
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    # 继续正常的请求处理流程
    return None
