"""Shared async Redis connection pool manager with TTL-aware local MockRedis fallback."""
import fnmatch
import logging
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import redis.asyncio as aioredis

from app.core.config import settings

logger = logging.getLogger(__name__)


class MockRedis:
    """
    In-memory async Redis mock supporting TTL expiration, counters, sets, lists,
    and atomic NX locks for offline development and unit tests.
    """

    def __init__(self):
        self._store: Dict[str, Tuple[str, Optional[float]]] = {}
        self._sets: Dict[str, Set[str]] = {}
        self._lists: Dict[str, List[str]] = {}

    def _prune_if_expired(self, key: str) -> None:
        item = self._store.get(key)
        if item is not None:
            _, expires_at = item
            if expires_at is not None and time.monotonic() >= expires_at:
                del self._store[key]

    async def ping(self) -> bool:
        return True

    async def get(self, key: str) -> Optional[str]:
        k = str(key)
        self._prune_if_expired(k)
        item = self._store.get(k)
        return item[0] if item is not None else None

    async def mget(self, keys: List[str]) -> List[Optional[str]]:
        return [await self.get(k) for k in keys]

    async def set(
        self,
        key: str,
        value: Any,
        ex: Optional[int] = None,
        nx: bool = False,
    ) -> bool:
        k = str(key)
        self._prune_if_expired(k)
        if nx and k in self._store:
            return False
        expires_at = (time.monotonic() + ex) if ex and ex > 0 else None
        self._store[k] = (str(value), expires_at)
        return True

    async def incr(self, key: str, amount: int = 1) -> int:
        k = str(key)
        self._prune_if_expired(k)
        current = int(self._store[k][0]) if k in self._store else 0
        new_val = current + amount
        expires_at = self._store[k][1] if k in self._store else None
        self._store[k] = (str(new_val), expires_at)
        return new_val

    async def delete(self, *keys: str) -> int:
        count = 0
        for raw_k in keys:
            k = str(raw_k)
            if k in self._store:
                del self._store[k]
                count += 1
            if k in self._sets:
                del self._sets[k]
                count += 1
            if k in self._lists:
                del self._lists[k]
                count += 1
        return count

    async def exists(self, key: str) -> int:
        k = str(key)
        self._prune_if_expired(k)
        return 1 if (k in self._store or k in self._sets or k in self._lists) else 0

    async def sadd(self, key: str, *values: str) -> int:
        k = str(key)
        s = self._sets.setdefault(k, set())
        before = len(s)
        for v in values:
            s.add(str(v))
        return len(s) - before

    async def srem(self, key: str, *values: str) -> int:
        k = str(key)
        s = self._sets.get(k)
        if not s:
            return 0
        removed = 0
        for v in values:
            if str(v) in s:
                s.remove(str(v))
                removed += 1
        return removed

    async def sismember(self, key: str, value: str) -> bool:
        k = str(key)
        return str(value) in self._sets.get(k, set())

    async def lpush(self, key: str, *values: str) -> int:
        k = str(key)
        lst = self._lists.setdefault(k, [])
        for v in values:
            lst.insert(0, str(v))
        return len(lst)

    async def ltrim(self, key: str, start: int, end: int) -> bool:
        k = str(key)
        lst = self._lists.get(k, [])
        self._lists[k] = lst[start : end + 1] if end >= 0 else lst[start:]
        return True

    async def llen(self, key: str) -> int:
        return len(self._lists.get(str(key), []))

    async def zcard(self, key: str) -> int:
        return 0

    async def scan_iter(self, match: Optional[str] = None):
        keys = list(self._store.keys())
        for k in keys:
            self._prune_if_expired(k)
            if k in self._store:
                if match is None or fnmatch.fnmatch(k, match):
                    yield k

    async def close(self) -> None:
        pass


_mock_redis = MockRedis()
_redis_pool: Optional[aioredis.ConnectionPool] = None
_redis_client: Optional[aioredis.Redis] = None
_redis_available: Optional[bool] = None
_last_probe_time: float = 0.0
_PROBE_RETRY_INTERVAL_SECONDS = 15.0


async def init_redis() -> bool:
    """Initializes shared Redis connection pool and verifies connectivity."""
    global _redis_pool, _redis_client, _redis_available, _last_probe_time
    _last_probe_time = time.monotonic()
    try:
        _redis_pool = aioredis.ConnectionPool.from_url(
            settings.REDIS_URL,
            encoding="utf-8",
            decode_responses=True,
            max_connections=settings.REDIS_POOL_MAX_CONNECTIONS,
            socket_timeout=settings.REDIS_SOCKET_TIMEOUT,
            socket_connect_timeout=settings.REDIS_SOCKET_TIMEOUT,
        )
        _redis_client = aioredis.Redis(connection_pool=_redis_pool)
        await _redis_client.ping()
        _redis_available = True
        logger.info("Shared Redis connection pool initialized.")
        return True
    except Exception as exc:
        logger.warning(f"Redis unavailable ({exc}); falling back to in-memory MockRedis.")
        _redis_available = False
        if _redis_client is not None:
            try:
                await _redis_client.aclose()
            except Exception:
                pass
        _redis_client = None
        if _redis_pool is not None:
            try:
                await _redis_pool.disconnect()
            except Exception:
                pass
        _redis_pool = None
        return False


async def close_redis() -> None:
    """Gracefully closes the shared Redis client and pool."""
    global _redis_pool, _redis_client, _redis_available
    if _redis_client is not None:
        try:
            await _redis_client.aclose()
        except Exception:
            pass
        _redis_client = None
    if _redis_pool is not None:
        try:
            await _redis_pool.disconnect()
        except Exception:
            pass
        _redis_pool = None
    _redis_available = None


async def is_redis_connected() -> bool:
    """Checks live Redis availability (never returns True for MockRedis)."""
    client = await get_redis_client(allow_mock=False)
    if client is None:
        return False
    try:
        return bool(await client.ping())
    except Exception:
        return False


async def get_redis_client(allow_mock: bool = True) -> Any:
    """
    Returns the shared async Redis client, or MockRedis when Redis is unreachable.
    Re-probes lazily if Redis was previously unreachable after a backoff interval.
    """
    global _redis_available, _last_probe_time
    now = time.monotonic()

    if _redis_client is not None and _redis_available:
        try:
            return _redis_client
        except Exception:
            _redis_available = False

    if _redis_available is None or (
        not _redis_available and (now - _last_probe_time) >= _PROBE_RETRY_INTERVAL_SECONDS
    ):
        await init_redis()

    if _redis_available and _redis_client is not None:
        return _redis_client

    return _mock_redis if allow_mock else None
