import httpx
import pytest

from rfqbot.market_data import client as module


@pytest.fixture
def flaky(monkeypatch):
    """A client whose first requests fail with a dropped connection."""
    async def no_wait(_):
        pass

    def make(failures):
        calls = []

        async def get(url, params):
            calls.append(url)
            if len(calls) <= failures:
                raise httpx.ReadTimeout("slow")
            return httpx.Response(200, json={"data": 1}, request=httpx.Request("GET", url))

        client = module.PolymarketClient()
        monkeypatch.setattr(client.http, "get", get)
        return client, calls

    monkeypatch.setattr(module.asyncio, "sleep", no_wait)
    return make


async def test_a_dropped_connection_is_retried(flaky):
    client, calls = flaky(2)
    assert await client._get("http://x", {}) == {"data": 1} and len(calls) == 3


async def test_a_dead_connection_gives_up_with_the_real_error(flaky):
    client, calls = flaky(99)
    with pytest.raises(httpx.ReadTimeout):
        await client._get("http://x", {})
    assert len(calls) == 4
