from rfqbot.config import DEFAULT
from rfqbot.pricing.combo import price_combo
from rfqbot.pricing.latent import Rho
from rfqbot.pricing.legs import LegEstimate
from rfqbot.pricing.scores import ScoreModel
from rfqbot.types import MarketInfo

BASE = {
    "seq": 0, "recv_ms": 0, "source": "mock", "leg_id": "L", "market_id": "m", "event_id": "e",
    "outcome": "Yes", "outcome_index": 0, "question": "q", "sport": "soccer", "bet_type": "moneyline",
    "line": None, "tags": (), "start_ms": None, "exclusive_event": False, "status": "enabled",
}


def info(**kw) -> MarketInfo:
    return MarketInfo(**(BASE | kw))


class Const:
    """A correlation model with fixed answers."""

    def __init__(self, value=0.0, lo=None, hi=None, score=None):
        self.value = Rho(value, value if lo is None else lo, value if hi is None else hi, 0)
        self.score = score or ScoreModel(0.0, -0.1, 0.1)

    def rho(self, a, b):
        return self.value

    def score_model(self):
        return self.score


def soccer(kind, subject="yes", line=None, negated=False, game="game:1", question="q", **kw):
    name = f"{kind}|{subject if kind == 'moneyline' else question}|{line}"
    side = "no" if negated else subject
    index = int(negated or subject == "under")
    if kind == "spreads":
        name, index = f"spreads|{min((subject, line), ('', 99))}", 0
    return info(leg_id=f"{game}|{name}|{side}", market_id=f"{game}|{name}", event_id=game, bet_type=kind,
                subject=subject, line=line, negated=negated, outcome_index=index, question=question,
                exclusive_event=kind in ("moneyline", "soccer_exact_score"), **kw)


def nfl(kind, subject, line=None, game="game:9", sport="nfl", **kw):
    key = f"{game}|{kind}|{None if line is None else abs(line)}"
    return info(leg_id=f"{key}|{subject}", market_id=key, event_id=game, sport=sport, bet_type=kind,
                subject=subject, line=line, outcome_index=int(subject in ("under", "B")), **kw)


def both_sides(p, game="game:9", sport="nfl"):
    return [(nfl("moneyline", "A", game=game, sport=sport), p), (nfl("moneyline", "B", game=game, sport=sport), 1 - p)]


def topic(name, *tags, event=None, exclusive=False, negated=False):
    return info(leg_id=f"{name}{'-no' if negated else ''}", market_id=name, event_id=event or f"ev-{name}", sport="",
                bet_type="", tags=tags, exclusive_event=exclusive, negated=negated, outcome_index=int(negated))


def price(pairs, model=None, cfg=None, siblings=(), sigma=0.01):
    ests = {leg.leg_id: LegEstimate(leg.leg_id, p, sigma) for leg, p in pairs}
    return price_combo([leg for leg, _ in pairs], ests, model or Const(), cfg or DEFAULT, siblings)
