"""限流配置 — 基于 slowapi

共享的 slowapi Limiter 实例，供各路由模块使用。
"""

from slowapi import Limiter
from slowapi.util import get_remote_address

# 全局限流器（使用客户端 IP 作为 key）
limiter = Limiter(key_func=get_remote_address, default_limits=["60/minute"])
