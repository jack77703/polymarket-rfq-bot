"""Local stand-in for the RFQ gateway. Each connection plays the next script."""

import asyncio
import json
from dataclasses import dataclass
from typing import Self

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed


@dataclass(frozen=True)
class MockStep:
    action: str
    value: object = None


def send(message: dict) -> MockStep:
    return MockStep("send", json.dumps(message))


def garbage(text: str) -> MockStep:
    return MockStep("send", text)


def wait(seconds: float) -> MockStep:
    return MockStep("wait", seconds)


def drop() -> MockStep:
    return MockStep("drop")


def freeze() -> MockStep:
    """Stop reading, so pings go unanswered while the socket stays open."""
    return MockStep("freeze")


class MockRfqServer:
    def __init__(
        self,
        scripts: list[list[MockStep]],
        accept_auth: bool = True,
        auth_replies: list[str] | None = None,
        http_status: list[int | None] | None = None,
        before_auth: list[dict] | None = None,
    ):
        self.scripts, self.accept_auth = list(scripts), accept_auth
        self.auth_replies = list(auth_replies or [])  # raw replies sent instead of a successful login
        self.http_status = list(http_status or [])  # HTTP refusals, one per connection, None to accept
        self.before_auth = list(before_auth or [])  # messages that arrive ahead of every login reply
        self.received: list[dict] = []
        self.url = ""

    async def __aenter__(self) -> Self:
        self._server = await serve(
            self._handle, "127.0.0.1", 0, process_request=self._gate, ping_interval=None, close_timeout=0.2
        )
        self.url = f"ws://127.0.0.1:{self._server.sockets[0].getsockname()[1]}"
        return self

    async def __aexit__(self, *exc) -> None:
        self._server.close()
        await self._server.wait_closed()

    def _gate(self, connection, request):
        status = self.http_status.pop(0) if self.http_status else None
        return connection.respond(status, "refused") if status else None

    async def _handle(self, ws) -> None:
        try:
            self.received.append(json.loads(await ws.recv()))
            for message in self.before_auth:
                await ws.send(json.dumps(message))
            if not self.accept_auth:
                await ws.send(json.dumps({"type": "auth", "success": False, "error": "invalid credentials"}))
                return
            if self.auth_replies:
                await ws.send(self.auth_replies.pop(0))
                return
            await ws.send(json.dumps({"type": "auth", "success": True, "address": "0xmock"}))
            for step in self.scripts.pop(0) if self.scripts else []:
                match step.action:
                    case "send":
                        await ws.send(step.value() if callable(step.value) else step.value)
                    case "wait":
                        await asyncio.sleep(step.value)
                    case "drop":
                        ws.transport.abort()
                        return
                    case "freeze":
                        ws.transport.pause_reading()
            async for message in ws:
                self.received.append(json.loads(message))
        except ConnectionClosed:
            pass
