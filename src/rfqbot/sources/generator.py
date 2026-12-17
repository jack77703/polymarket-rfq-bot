"""A simulated market. It stands in for Polymarket in the demo, tests and generated datasets.

Games have their own true correlations, deliberately different from the pricing defaults, and prices are
quoted with noise. Probabilities here come from simulation, not from the pricing code, so a backtest on
this data is not circular.
"""

import itertools
import json
from dataclasses import dataclass, field

import httpx
import numpy as np
from scipy.special import ndtri

from rfqbot.market_data.metadata import parse_gamma_market
from rfqbot.sources.mock_server import MockStep, drop, wait
from rfqbot.sources.rfq_ws import wall_ms
from rfqbot.types import MarketInfo

TRUE_RHO = {"soccer": (0.12, 0.10, 0.62), "nfl": (0.18, 0.0, 0.0)}  # margin-total, margin-btts, total-btts
DRAWS = 40_000
START_MS = 1_790_000_000_000


@dataclass
class _Game:
    event_id: int
    sport: str
    start_ms: int
    end_ms: int
    draws: np.ndarray  # simulated margin, total and both-score variables
    outcome: np.ndarray  # the one draw that really happens
    claims: dict[str, np.ndarray] = field(default_factory=dict)  # leg ID to whether it wins in each draw
    result: dict[str, int] = field(default_factory=dict)  # leg ID to payout in e6
    void: bool = False


class MockWorld:
    def __init__(self, seed: int, games: int = 6, start_ms: int = START_MS, rho_scale: float = 1.0,
                 price_noise: float = 0.008, void_rate: float = 0.0, hours_apart: float = 3.0):
        self.rng = np.random.default_rng(seed)
        self.offline, self.finished = False, False
        self.markets: list[dict] = []
        self.infos: list[MarketInfo] = []
        self.games: list[_Game] = []
        self.mid: dict[str, float] = {}  # leg ID to quoted middle price
        self._ids = itertools.count(1)
        self.price_noise = price_noise
        for i in range(games):
            kickoff = start_ms + int((2 + i * hours_apart) * 3_600_000)
            self._add_game(i, "nfl" if i % 3 == 2 else "soccer", kickoff, rho_scale, void_rate)
        self.by_leg = {info.leg_id: info for info in self.infos}
        self.game_of = {leg: game for game in self.games for leg in game.claims}

    # Building the world

    def _add_game(self, index: int, sport: str, start_ms: int, rho_scale: float, void_rate: float) -> None:
        mt, mb, tb = (rho_scale * x for x in TRUE_RHO[sport])
        cov = np.array([[1, mt, mb], [mt, 1, tb], [mb, tb, 1]])
        game = _Game(1000 + index, sport, start_ms, start_ms + 2 * 3_600_000,
                     self.rng.multivariate_normal(np.zeros(3), cov, DRAWS),
                     self.rng.multivariate_normal(np.zeros(3), cov), void=self.rng.random() < void_rate)
        self.games.append(game)
        fav, dog = f"Team {index}A", f"Team {index}B"
        win = self.rng.uniform(0.45, 0.68)
        kickoff = np.datetime64(start_ms, "ms").astype(str)[:19].replace("T", " ") + "+00"

        def add(bet_type, question, outcomes, claim, line=None, title=None, exclusive=False):
            number = next(self._ids)
            ids = [str(number * 10), str(number * 10 + 1)]
            market = {
                "id": str(number), "conditionId": f"0x{number:064x}", "question": question, "line": line,
                "outcomes": json.dumps(outcomes), "positionIds": ids, "clobTokenIds": json.dumps(ids),
                "sportsMarketType": bet_type, "groupItemTitle": title, "gameStartTime": kickoff,
                "negRisk": exclusive, "comboStatus": "enabled", "closed": False,
                "events": [{"id": str(game.event_id), "slug": f"game-{index}", "gameId": game.event_id}],
                "tags": [{"slug": "sports"}, {"slug": sport}],
            }
            self.markets.append(market)
            self.infos += parse_gamma_market(market, 0, 0, "generated")
            wins = claim(game.draws)
            hit = bool(claim(game.outcome[None, :])[0])
            game.claims[ids[0]], game.claims[ids[1]] = wins, ~wins
            game.result[ids[0]] = 500_000 if game.void else 1_000_000 * hit
            game.result[ids[1]] = 1_000_000 - game.result[ids[0]]
            noisy = float(np.clip(wins.mean() + self.rng.normal(0, self.price_noise), 0.02, 0.98))
            self.mid[ids[0]], self.mid[ids[1]] = noisy, 1 - noisy

        if sport == "soccer":
            draw = self.rng.uniform(0.20, 0.26)
            hi, lo = -ndtri(win), -ndtri(win + draw)
            yn = ["Yes", "No"]
            add("moneyline", f"Will {fav} win?", yn, lambda d: d[:, 0] > hi, title=fav, exclusive=True)
            add("moneyline", "Will it end in a draw?", yn, lambda d: (d[:, 0] <= hi) & (d[:, 0] > lo),
                title=f"Draw ({fav} vs. {dog})", exclusive=True)
            add("moneyline", f"Will {dog} win?", yn, lambda d: d[:, 0] <= lo, title=dog, exclusive=True)
            base, lines = self.rng.uniform(0.48, 0.60), ((1.5, 0.7), (2.5, 0.0), (3.5, -0.65))
            cover = -ndtri(win * 0.55)
            add("spreads", f"Spread: {fav} (-1.5)", [fav, dog], lambda d: d[:, 0] > cover, line=-1.5)
            both = -ndtri(self.rng.uniform(0.48, 0.6))
            add("both_teams_to_score", "Both teams to score?", yn, lambda d: d[:, 2] > both)
        else:
            hi = -ndtri(win)
            add("moneyline", f"{fav} vs. {dog}", [fav, dog], lambda d: d[:, 0] > hi)
            base, lines = 0.5, ((41.5, 0.3), (44.5, 0.0), (47.5, -0.3))
            cover = -ndtri(win - 0.09)
            add("spreads", f"Spread: {fav} (-3.5)", [fav, dog], lambda d: d[:, 0] > cover, line=-3.5)
        for line, shift in lines:
            cut = -ndtri(base) - shift
            add("totals", f"{fav} vs. {dog}: O/U {line}", ["Over", "Under"],
                lambda d, cut=cut: d[:, 1] > cut, line=line)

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

    def book(self, leg_id: str) -> dict:
        mid, half = self.mid[leg_id], 0.01
        bid, ask = round(max(mid - half, 0.01), 3), round(min(mid + half, 0.99), 3)
        return {"event_type": "book", "asset_id": self.token(leg_id),
                "bids": [{"price": f"{bid}", "size": "5000"}], "asks": [{"price": f"{ask}", "size": "5000"}]}

    def random_legs(self) -> list[str]:
        """Between 2 and 6 legs that can win together, often from the same game."""
        size = int(self.rng.choice([2, 3, 4, 5, 6], p=[0.45, 0.27, 0.15, 0.08, 0.05]))
        same_game = self.rng.random() < 0.5
        legs: list[str] = []
        for _ in range(60):
            game = self.games[0 if same_game and legs else self.rng.integers(len(self.games))]
            if same_game and legs:
                game = self.game_of[legs[0]]
            leg = str(self.rng.choice(list(game.claims)))
            if leg not in legs and 0.04 < self.mid[leg] < 0.96 and self.true_prob([*legs, leg]) > 0.003:
                legs.append(leg)
            if len(legs) == size:
                break
        return legs

    def request(self, rfq_id: str, now_ms: int) -> dict:
        sell = self.rng.random() < 0.12
        dollars = float(np.clip(self.rng.lognormal(3.0, 1.1), 1, 2000))
        return {
            "type": "RFQ_REQUEST", "rfq_id": rfq_id, "requestor_public_id": "mock",
            "leg_position_ids": self.random_legs(), "condition_id": f"0xc{rfq_id}", "yes_position_id": "1",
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
        scripts = []
        for part in range(2):
            steps = []
            for i in range(max(4, int(seconds * 8))):
                holder: dict = {}

                def ask(name=f"mock-{part}-{i}", holder=holder):
                    holder["request"] = self.request(name, wall_ms())
                    return json.dumps(holder["request"])

                def fill(holder=holder):
                    trade = self.trade(holder["request"], wall_ms(), 0.6)
                    return json.dumps(trade or {"type": "HEARTBEAT"})

                steps += [MockStep("send", ask), wait(0.02), MockStep("send", fill), wait(0.02)]
            scripts.append([*steps, drop()] if part == 0 else steps)
        return scripts
