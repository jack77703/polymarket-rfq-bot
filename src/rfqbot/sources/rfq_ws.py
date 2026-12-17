"""Listen-only client for Polymarket's combo RFQ feed. It can log in and receive, nothing else."""

import asyncio
import json
import logging
import random
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidHandshake, InvalidStatus

log = logging.getLogger(__name__)

LIVE_URL = "wss://combos-rfq-gateway-quoter.polymarket.com/ws/rfq"
ALLOWED_OUTBOUND = frozenset({"auth"})


class AuthFailed(Exception):
    """The gateway refused our login. Retrying would not help."""


class ForbiddenOutbound(Exception):
    """Something tried to send a message other than the login."""


class _FeedDead(Exception):
    pass


@dataclass(frozen=True)
class Credentials:
    api_key: str = field(repr=False)
    secret: str = field(repr=False)
    passphrase: str = field(repr=False)
    signer_address: str
    maker_address: str
    signature_type: int

    def auth_message(self) -> dict:
        return {
            "type": "auth",
            "auth": {"apiKey": self.api_key, "secret": self.secret, "passphrase": self.passphrase},
            "identity": {
                "signer_address": self.signer_address,
                "maker_address": self.maker_address,
                "signature_type": self.signature_type,
            },
        }


def wall_ms() -> int:
    return time.time_ns() // 1_000_000


def backoff_s(attempt: int, rand: float | None = None, minimum: float = 1.0) -> float:
    """Exponential delay capped at 60 s. Jitter keeps between half and all of it."""
    rand = random.random() if rand is None else rand
    return min(60.0, minimum * 2 ** min(attempt, 16)) * (0.5 + 0.5 * rand)


class RfqFeed:
    def __init__(
        self,
        url: str,
        creds: Credentials,
        on_message: Callable[[str, int, str], None],
        on_gap: Callable[[int, int], None],
        now_ms: Callable[[], int] = wall_ms,
        ping_every_s: float = 20,
        dead_after_s: float = 90,
        min_backoff_s: float = 1.0,
    ):
        self.url, self.creds = url, creds
        self.on_message, self.on_gap, self.now_ms = on_message, on_gap, now_ms
        self.ping_every_s, self.dead_after_s, self.min_backoff_s = ping_every_s, dead_after_s, min_backoff_s
        self.last_alive_ms: int | None = None

    async def _send(self, ws, message: dict) -> None:
        if message.get("type") not in ALLOWED_OUTBOUND:
            raise ForbiddenOutbound(str(message.get("type")))
        await ws.send(json.dumps(message))

    async def run(self) -> None:
        attempt = 0
        while True:
            alive_before = self.last_alive_ms
            try:
                await self._session()
            except InvalidStatus as exc:
                if exc.response.status_code in (401, 403, 451):
                    raise AuthFailed(f"gateway refused the connection: HTTP {exc.response.status_code}") from exc
                log.warning("feed unavailable: %s", exc)
            except (ConnectionClosed, InvalidHandshake, OSError, TimeoutError, _FeedDead) as exc:
                log.warning("feed disconnected: %s", type(exc).__name__)
            attempt = 0 if self.last_alive_ms != alive_before else attempt + 1
            await asyncio.sleep(backoff_s(attempt, minimum=self.min_backoff_s))

    async def _session(self) -> None:
        conn_id = uuid.uuid4().hex[:12]
        async with connect(self.url, ping_interval=None, close_timeout=1, open_timeout=15) as ws:
            await self._login(ws)
            now = self.now_ms()
            if self.last_alive_ms is not None:
                self.on_gap(self.last_alive_ms, now)
            self.last_alive_ms = now
            log.info("feed connected (%s)", conn_id)
            reader = asyncio.create_task(self._read(ws, conn_id))
            keeper = asyncio.create_task(self._keepalive(ws))
            try:
                done, _ = await asyncio.wait({reader, keeper}, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
            finally:
                reader.cancel()
                keeper.cancel()
                await asyncio.gather(reader, keeper, return_exceptions=True)

    async def _login(self, ws) -> None:
        await self._send(ws, self.creds.auth_message())
        async with asyncio.timeout(30):
            reply = json.loads(await ws.recv())
        if reply.get("type") != "auth" or not reply.get("success"):
            raise AuthFailed(str(reply.get("error", "unexpected login reply")))

    async def _read(self, ws, conn_id: str) -> None:
        while True:
            message = await ws.recv()
            now = self.now_ms()
            self._check_clock(now)
            self.last_alive_ms = now
            text = message if isinstance(message, str) else message.decode("utf-8", "replace")
            self.on_message(text, now, conn_id)

    async def _keepalive(self, ws) -> None:
        while True:
            await asyncio.sleep(self.ping_every_s)
            self._check_clock(self.now_ms())
            async with asyncio.timeout(self.dead_after_s):
                await (await ws.ping())
            self.last_alive_ms = self.now_ms()

    def _check_clock(self, now: int) -> None:
        """A large jump in wall time means the computer slept, so messages were missed."""
        if now - self.last_alive_ms > (self.dead_after_s + self.ping_every_s) * 1000:
            raise _FeedDead
