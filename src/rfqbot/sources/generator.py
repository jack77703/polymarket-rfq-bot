"""A simulated market. It stands in for Polymarket in the demo, tests and generated datasets.

Every game is simulated to a final score, with a shared pace that the pricing model does not know about, and
prices are quoted with noise. Probabilities here come from simulation, not from the pricing code, so a
backtest on this data is not circular.
"""

import itertools
import json
from dataclasses import dataclass, field

import httpx
import numpy as np

from rfqbot.market_data.metadata import parse_gamma_market
from rfqbot.sources.mock_server import MockStep, drop, wait
from rfqbot.sources.rfq_ws import wall_ms
from rfqbot.store.events import EventStore
from rfqbot.types import MarketInfo

PACE_VARIANCE = 0.12  # soccer: how much open and closed games differ beyond plain luck
NFL_RHO = 0.18  # favorites win by more in high-scoring games
TOPIC_RHO = 0.45  # markets about one topic move together
DRAWS = 20_000
HOUR_MS = 3_600_000
START_MS = 1_790_000_000_000


@dataclass
class _Game:
    event_id: int
    sport: str
    start_ms: int
    end_ms: int
    draws: np.ndarray  # simulated scores, one row per draw
    outcome: np.ndarray  # the one draw that really happens
    claims: dict[str, np.ndarray] = field(default_factory=dict)  # leg ID to whether it wins in each draw
    result: dict[str, int] = field(default_factory=dict)  # leg ID to payout in e6
    void: bool = False


class MockWorld:
    def __init__(self, seed: int, games: int = 6, start_ms: int = START_MS, rho_scale: float = 1.0,
                 price_noise: float = 0.008, void_rate: float = 0.0, hours_apart: float = 3.0, topics: int = 0):
        self.rng = np.random.default_rng(seed)
        self.offline, self.finished = False, False
        self.markets: list[dict] = []
        self.infos: list[MarketInfo] = []
        self.games: list[_Game] = []
        self.mid: dict[str, float] = {}  # leg ID to quoted middle price
        self._ids = itertools.count(1)
        self.price_noise = price_noise
        for i in range(games):
            kickoff = start_ms + int((2 + i * hours_apart) * HOUR_MS)
            add = self._add_nfl if i % 3 == 2 else self._add_soccer
            add(i, kickoff, rho_scale, self.rng.random() < void_rate)
        end_ms = start_ms + int((4 + games * hours_apart) * HOUR_MS)
        for i in range(topics):
            self._add_topic(i, end_ms, rho_scale)
        self.by_leg = {info.leg_id: info for info in self.infos}
        self.game_of = {leg: game for game in self.games for leg in game.claims}

    # Building the world

    def _game(self, event_id: int, sport: str, start_ms: int, draws: np.ndarray, void: bool) -> _Game:
        """The last simulated row is the one that really happens."""
        game = _Game(event_id, sport, start_ms, start_ms + 2 * HOUR_MS, draws[:-1], draws[-1], void=void)
        self.games.append(game)
        return game

    def _market(self, game: _Game, bet_type, question, outcomes, claim, line=None, title=None, exclusive=False,
                event_id=None, tags=("sports",)) -> None:
        number = next(self._ids)
        ids = [str(number * 10), str(number * 10 + 1)]
        is_game = event_id is None
        kickoff = np.datetime64(game.start_ms, "ms").astype(str)[:19].replace("T", " ") + "+00"
        event = {"id": str(event_id or game.event_id), "slug": f"event-{event_id or game.event_id}"}
        if is_game:
            event["gameId"] = game.event_id
        market = {
            "id": str(number), "conditionId": f"0x{number:064x}", "question": question, "line": line,
            "outcomes": json.dumps(outcomes), "positionIds": ids, "clobTokenIds": json.dumps(ids),
            "sportsMarketType": bet_type, "groupItemTitle": title, "gameStartTime": kickoff if is_game else None,
            "negRisk": exclusive, "comboStatus": "enabled", "closed": False, "events": [event],
            "tags": [{"slug": t} for t in (*tags, game.sport) if t],
        }
        self.markets.append(market)
        self.infos += parse_gamma_market(market, 0, 0, "generated")
        wins, hit = claim(game.draws), bool(claim(game.outcome[None, :])[0])
        game.claims[ids[0]], game.claims[ids[1]] = wins, ~wins
        game.result[ids[0]] = 500_000 if game.void else 1_000_000 * hit
        game.result[ids[1]] = 1_000_000 - game.result[ids[0]]
        noisy = float(np.clip(wins.mean() + self.rng.normal(0, self.price_noise), 0.02, 0.98))
        self.mid[ids[0]], self.mid[ids[1]] = noisy, 1 - noisy

    def _add_soccer(self, index: int, start_ms: int, rho_scale: float, void: bool) -> None:
        rates = self.rng.uniform(1.35, 2.1), self.rng.uniform(0.8, 1.25)
        variance = max(PACE_VARIANCE * rho_scale, 1e-9)
        pace = self.rng.gamma(1 / variance, variance, DRAWS + 1)
        goals = np.stack([self.rng.poisson(r * pace) for r in rates], axis=1)
        game = self._game(1000 + index, "soccer", start_ms, goals, void)
        fav, dog = f"Team {index}A", f"Team {index}B"
        yn = ["Yes", "No"]
        self._market(game, "moneyline", f"Will {fav} win?", yn, lambda g: g[:, 0] > g[:, 1], title=fav,
                     exclusive=True)
        self._market(game, "moneyline", "Will it end in a draw?", yn, lambda g: g[:, 0] == g[:, 1],
                     title=f"Draw ({fav} vs. {dog})", exclusive=True)
        self._market(game, "moneyline", f"Will {dog} win?", yn, lambda g: g[:, 0] < g[:, 1], title=dog,
                     exclusive=True)
        self._market(game, "spreads", f"Spread: {fav} (-1.5)", [fav, dog], lambda g: g[:, 0] - g[:, 1] > 1.5,
                     line=-1.5)
        self._market(game, "both_teams_to_score", "Both teams to score?", yn, lambda g: g.min(axis=1) > 0)
        self._totals(game, fav, dog, (1.5, 2.5, 3.5))

    def _add_nfl(self, index: int, start_ms: int, rho_scale: float, void: bool) -> None:
        rho = NFL_RHO * rho_scale
        z = self.rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], DRAWS + 1)
        margin = np.rint(self.rng.uniform(1, 6) + 13 * z[:, 0])
        margin[margin == 0] = 3
        total = np.maximum(np.rint(44.5 + 13 * z[:, 1]), np.abs(margin))
        scores = np.stack([(total + margin) / 2, (total - margin) / 2], axis=1)
        game = self._game(1000 + index, "nfl", start_ms, scores, void)
        fav, dog = f"Team {index}A", f"Team {index}B"
        self._market(game, "moneyline", f"{fav} vs. {dog}", [fav, dog], lambda g: g[:, 0] > g[:, 1])
        self._market(game, "spreads", f"Spread: {fav} (-3.5)", [fav, dog], lambda g: g[:, 0] - g[:, 1] > 3.5,
                     line=-3.5)
        self._totals(game, fav, dog, (41.5, 44.5, 47.5))

    def _totals(self, game: _Game, fav: str, dog: str, lines: tuple[float, ...]) -> None:
        for line in lines:
            self._market(game, "totals", f"{fav} vs. {dog}: O/U {line}", ["Over", "Under"],
                         lambda g, line=line: g.sum(axis=1) > line, line=line)

    def _add_topic(self, index: int, end_ms: int, rho_scale: float) -> None:
        """Three political markets in separate events that are linked by one topic."""
        rho, topic = TOPIC_RHO * rho_scale, ("iran", "russia", "china")[index % 3]
        cov = np.full((3, 3), rho) + (1 - rho) * np.eye(3)
        z = self.rng.multivariate_normal(np.zeros(3), cov, DRAWS + 1)
        game = self._game(5000 + index, "", end_ms - 2 * HOUR_MS, z, False)
        for i in range(3):
            cut = self.rng.uniform(-0.5, 0.8)
            self._market(game, None, f"Will {topic} event {i + 1} happen?", ["Yes", "No"],
                         lambda g, i=i, cut=cut: g[:, i] > cut, event_id=9000 + index * 10 + i,
                         tags=("politics", topic))

    # Looking things up

    def leg_ids(self, game: int) -> list[str]:
        """One winnable leg per quantity: the favorite, the middle over, then the spread."""
        of_game = [x for x in self.infos if x.event_id == f"game:{self.games[game].event_id}" and not x.negated]
        pick = [next(x for x in of_game if x.bet_type == "moneyline")]
        pick.append([x for x in of_game if x.subject == "over"][1])
        pick.append(next(x for x in of_game if x.bet_type == "spreads"))
        return [x.leg_id for x in pick]

    def token(self, leg_id: str) -> str:
        return self.by_leg[leg_id].token_id

    def true_prob(self, legs: list[str]) -> float:
        """Chance that every leg wins, from simulation. Games are independent."""
        total = 1.0
        for game in {id(self.game_of[leg]): self.game_of[leg] for leg in legs}.values():
            total *= np.logical_and.reduce([game.claims[x] for x in legs if self.game_of[x] is game]).mean()
        return float(total)

    def book(self, leg_id: str, shift: float = 0.0) -> dict:
        mid, half = self.mid[leg_id] + shift, 0.01
        bid, ask = round(max(mid - half, 0.01), 3), round(min(mid + half, 0.99), 3)
        return {"event_type": "book", "asset_id": self.token(leg_id),
                "bids": [{"price": f"{bid}", "size": "5000"}], "asks": [{"price": f"{ask}", "size": "5000"}]}

    def random_legs(self, games: list[_Game] | None = None) -> list[str]:
        """Between 2 and 6 legs that can win together, often from the same game."""
        games = games or self.games
        size = int(self.rng.choice([2, 3, 4, 5, 6], p=[0.45, 0.27, 0.15, 0.08, 0.05]))
        same_game = self.rng.random() < 0.5
        legs: list[str] = []
        for _ in range(60):
            game = self.game_of[legs[0]] if same_game and legs else games[self.rng.integers(len(games))]
            leg = str(self.rng.choice(list(game.claims)))
            if leg not in legs and 0.04 < self.mid[leg] < 0.96 and self.true_prob([*legs, leg]) > 0.003:
                legs.append(leg)
            if len(legs) == size:
                break
        return legs if len(legs) >= 2 else self.random_legs(games)

    def request(self, rfq_id: str, now_ms: int, games: list[_Game] | None = None) -> dict:
        sell = self.rng.random() < 0.12
        dollars = float(np.clip(self.rng.lognormal(3.0, 1.1), 1, 2000))
        return {
            "type": "RFQ_REQUEST", "rfq_id": rfq_id, "requestor_public_id": "mock",
            "leg_position_ids": self.random_legs(games), "condition_id": f"0xc{rfq_id}", "yes_position_id": "1",
            "no_position_id": "2", "direction": "SELL" if sell else "BUY", "side": "YES",
            "requested_size": {"unit": "shares" if sell else "notional", "value_e6": str(int(dollars * 1e6))},
            "submission_deadline": now_ms + 400,
        }

    def trade(self, request: dict, now_ms: int, fill_rate: float) -> dict | None:
        """The trade another maker would have won, or None if the requester walked away."""
        fair = self.true_prob(request["leg_position_ids"])
        margin = 0.006 + 0.07 * fair * (1 - fair) + self.rng.normal(0, 0.008)
        buy = request["direction"] == "BUY"
        price = float(np.clip(fair + margin if buy else fair - margin, 0.001, 0.999))
        if self.rng.random() > fill_rate:
            return None
        size = int(request["requested_size"]["value_e6"])
        shares = int(size / price) if buy else size
        return {"type": "RFQ_TRADE", "rfq_id": request["rfq_id"], "requester_id": "mock",
                "condition_id": request["condition_id"], "leg_position_ids": request["leg_position_ids"],
                "direction": request["direction"], "side": "YES", "price_e6": str(round(price * 1000) * 1000),
                "size_e6": str(shares), "executed_at": now_ms}

    # The same interface as PolymarketClient

    def _online(self) -> None:
        if self.offline:
            raise httpx.ConnectError("offline")

    async def catalog(self):
        self._online()
        for market in self.markets:
            yield market

    async def markets_by_legs(self, leg_ids: list[str]) -> list[dict]:
        self._online()
        return [m for m in self.markets if set(m["positionIds"]) & set(leg_ids)]

    async def books(self, tokens: list[str]) -> list[dict]:
        self._online()
        return [self.book(t) for t in tokens if t in self.mid]

    async def resolutions(self, conditions: list[str]) -> list[dict]:
        self._online()
        if not self.finished:
            return []
        rows = []
        for m in self.markets:
            if m["conditionId"] in conditions:
                payouts = [self.game_of[x].result[x] for x in m["positionIds"]]
                rows.append({"condition_id": m["conditionId"], "status": "resolved", "payouts": payouts})
        return rows

    def finish_all_games(self) -> None:
        self.finished = True

    def live_scripts(self, seconds: float) -> list[list[MockStep]]:
        """Two connections of simulated traffic, separated by a drop."""
        scripts, started = [], wall_ms() // 1000  # so that IDs differ between recordings
        for part in range(2):
            steps = []
            for i in range(max(4, int(seconds * 8))):
                holder: dict = {}

                def ask(name=f"mock-{started}-{part}-{i}", holder=holder):
                    holder["request"] = self.request(name, wall_ms())
                    return json.dumps(holder["request"])

                def fill(holder=holder):
                    trade = self.trade(holder["request"], wall_ms(), 0.6)
                    return json.dumps(trade or {"type": "HEARTBEAT"})

                steps += [MockStep("send", ask), wait(0.02), MockStep("send", fill), wait(0.02)]
            scripts.append([*steps, drop()] if part == 0 else steps)
        return scripts


def generate(store: EventStore, seed: int, n_rfqs: int, days: float = 10, rho_scale: float = 1.0,
             fill_rate: float = 0.6, source: str = "generated") -> None:
    """Write a whole simulated dataset through the same raw messages the recorder would save."""
    games = max(6, int(days * 6))
    world = MockWorld(seed, games=games, rho_scale=rho_scale, void_rate=0.02, topics=3,
                      hours_apart=days * 24 / games)
    rng = np.random.default_rng(seed + 1)
    span = int(days * 24 * HOUR_MS)
    times = np.sort(rng.integers(0, span, n_rfqs)) + START_MS
    todo: list[tuple[int, int, str, dict]] = []  # time, tie-break, kind, payload
    order = itertools.count()
    known: set[str] = set()

    def add(ms: int, kind: str, payload: dict) -> None:
        todo.append((int(ms), next(order), kind, payload))

    def price(ms: int, leg: str, empty: bool = False) -> None:
        book = world.book(leg, float(rng.normal(0, 0.003)))
        (bid,), (ask,) = book["bids"], book["asks"]
        add(ms, "leg_price", {
            "leg_id": leg, "bid_e6": None if empty else round(float(bid["price"]) * 1e6), "ask_e6": round(float(ask["price"]) * 1e6),
            "bid_depth_e6": 5_000_000_000, "ask_depth_e6": 5_000_000_000, "confirmed_ms": int(ms), "kind": "book"})

    market_of = {leg: m for m in world.markets for leg in m["positionIds"]}
    gap_start = int(times[int(n_rfqs * 0.4)]) + 1_000  # one RFQ is open when the feed drops
    gap_end = gap_start + 20 * 60_000
    used: dict[str, _Game] = {}
    for i, now in enumerate(times):
        now = int(now)
        soon = [g for g in world.games if not g.sport or now + 60_000 < g.start_ms < now + 48 * HOUR_MS]
        if gap_start <= now < gap_end:
            now = gap_end + int(now - gap_start) // 60  # nothing is received while disconnected
        request = world.request(f"{source}-{seed}-{i}", now, soon)
        legs = request["leg_position_ids"]
        stale = rng.random() < 0.06
        events = {world.by_leg[x].event_id for x in legs}
        winners = [x.leg_id for x in world.infos
                   if x.event_id in events and x.bet_type == "moneyline" and not x.negated]
        for leg in dict.fromkeys([*legs, *winners]):
            market = market_of[leg]
            if market["conditionId"] not in known:
                known.add(market["conditionId"])
                add(now - 50, "gamma_market", market)
            used[leg] = world.game_of[leg]
            if stale and leg == legs[0]:
                if rng.random() < 0.3:
                    price(now + 340, leg)  # it arrives, but too late to quote in time
                continue  # otherwise it never arrives, as happens when a book is empty
            price(now - 20, leg)
        add(now, "rfq_ws", request)
        # Kept for the report only. Nothing reads this kind of record into an event, so the bot cannot see it.
        add(now, "simulation_truth", {"rfq_id": request["rfq_id"], "prob": world.true_prob(legs)})
        if rng.random() < 0.15:  # a leg moves while the RFQ is open
            price(now + int(rng.integers(50, 2_000)), str(rng.choice(legs)))
        if rng.random() < 0.02:  # buyers vanish from one leg, so the draft must be cancelled
            price(now + 120, str(rng.choice(legs)), empty=True)
        done = now + int(rng.integers(1_500, 9_000))
        if trade := world.trade(request, done, fill_rate):
            add(done, "rfq_ws", trade)
    add(gap_start, "gap", {"start_ms": gap_start, "end_ms": None})
    add(gap_end, "gap", {"start_ms": gap_start, "end_ms": gap_end})
    for leg, game in used.items():
        add(game.end_ms, "settlement", {"leg_id": leg, "payout_e6": game.result[leg]})
    for ms, _, kind, payload in sorted(todo, key=lambda x: x[:2]):
        if kind == "rfq_ws" and gap_start <= ms < gap_end:
            continue
        store.record(source, kind, json.dumps(payload), ms, "generated")
