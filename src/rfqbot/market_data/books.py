"""Order books kept in memory, reduced to the top of book and the depth near it."""

from rfqbot.types import to_e6

NEAR_TOUCH_E6 = 20_000  # depth counts levels within 2 cents of the best price


class BookCache:
    def __init__(self):
        self._books: dict[str, dict[str, dict[int, int]]] = {}
        self._confirmed: dict[str, int] = {}

    def apply(self, message: dict, now_ms: int) -> set[str]:
        """Apply a full book or a change. Returns the tokens whose best bid or ask moved."""
        if "bids" in message:
            token = message["asset_id"]
            before = self._touch(token)
            self._books[token] = {
                side: {to_e6(float(x["price"])): to_e6(float(x["size"])) for x in message.get(side) or []}
                for side in ("bids", "asks")
            }
            self._confirmed[token] = now_ms
            return {token} if self._touch(token) != before else set()
        moved = set()
        for change in message.get("price_changes") or []:
            token = change["asset_id"]
            if token not in self._books:
                continue
            before = self._touch(token)
            levels = self._books[token]["bids" if change["side"] == "BUY" else "asks"]
            price, size = to_e6(float(change["price"])), to_e6(float(change["size"]))
            if size:
                levels[price] = size
            else:
                levels.pop(price, None)
            self._confirmed[token] = now_ms
            if self._touch(token) != before:
                moved.add(token)
        return moved

    def confirm(self, now_ms: int, tokens=None) -> None:
        """The feed is alive, so books that did not change are still correct."""
        for token in self._books if tokens is None else tokens:
            if token in self._books:
                self._confirmed[token] = now_ms

    def _touch(self, token: str) -> tuple[int | None, int | None] | None:
        book = self._books.get(token)
        return book and (max(book["bids"], default=None), min(book["asks"], default=None))

    def snapshot(self, token: str) -> dict | None:
        if token not in self._books:
            return None
        book = self._books[token]
        bid, ask = self._touch(token)
        return {
            "bid_e6": bid,
            "ask_e6": ask,
            "bid_depth_e6": sum(s for p, s in book["bids"].items() if p >= bid - NEAR_TOUCH_E6),
            "ask_depth_e6": sum(s for p, s in book["asks"].items() if p <= ask + NEAR_TOUCH_E6),
            "confirmed_ms": self._confirmed[token],
        }
