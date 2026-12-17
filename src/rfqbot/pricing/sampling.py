"""Random joint results for portfolio risk, drawn from the same models that price combos."""

import zlib
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
from scipy.special import ndtri

from rfqbot.config import DEFAULT, Config
from rfqbot.pricing.combo import MARGIN_TOTAL_SPORTS, favorite_of
from rfqbot.pricing.latent import CorrelationModel, Region, Var, claim, correlation_matrix, leg_var
from rfqbot.pricing.legs import Rejected
from rfqbot.pricing.scores import GRID_TYPES, GamePricer, Siblings, leg_mask
from rfqbot.types import MarketInfo

Columns = dict[int, np.ndarray]  # position in the leg list -> which draws the leg wins


def _ranked_uniform(score: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Uniform draws that are smallest where `score` is highest, with ties broken at random."""
    order = np.lexsort((rng.random(len(score)), -score))
    out = np.empty(len(score))
    out[order] = (np.arange(len(score)) + 0.5) / len(score)
    return out


def _wins(var: Var, legs: dict[int, MarketInfo], probs: dict[str, float], z: np.ndarray, ref: str | None) -> Columns:
    """Results of every leg on one hidden variable. Each leg keeps its own probability."""
    out: Columns = {}
    if var.kind.startswith("winner:"):
        yes = {leg.market_id: 1 - probs[leg.leg_id] if leg.negated else probs[leg.leg_id] for leg in legs.values()}
        scale, top, bands = max(1.0, sum(yes.values())), 0.0, {}
        for market in sorted(yes):  # stack the candidates, so at most one wins
            bands[market] = (top, top + yes[market] / scale)
            top = bands[market][1]
        for i, leg in legs.items():
            start, end = (-ndtri(np.clip(x, 0, 1)) for x in bands[leg.market_id])
            won = (z <= start) & (z > end)
            out[i] = ~won if leg.negated else won
        return out
    for i, leg in legs.items():
        above, _ = claim(leg, var, ref)
        out[i] = z > -ndtri(probs[leg.leg_id]) if above else z < ndtri(probs[leg.leg_id])
    return out


def _soccer(legs: dict[int, MarketInfo], probs, siblings: Siblings, model, n, rng, cfg) -> Columns:
    """Every leg the score table can express. Returns nothing when there is no moneyline to build it from."""
    score = model.score_model()
    usable, pricer = {}, None
    for i, leg in legs.items():
        if leg.bet_type in GRID_TYPES:
            try:
                GamePricer([leg], siblings, score, cfg)
                usable[i] = leg
            except Rejected:
                continue
    if not usable:
        return {}
    chosen = tuple(usable.values())
    # Prices taken at different times can contradict each other. Then rely on the moneyline alone.
    for constraints in (chosen, tuple(x for x in chosen if x.bet_type == "moneyline"), ()):
        try:
            pricer = GamePricer(chosen, siblings, score, cfg)
            table = pricer.table(constraints, probs, score.dc, cfg.neutral_goals[0])
            break
        except Rejected:
            continue
    else:
        return {}
    cells = rng.choice(len(table), n, p=table / table.sum())
    out = {i: leg_mask(leg, pricer.teams)[1][cells] for i, leg in usable.items()}
    strength = min(max(score.strength, 0.0), 1.0)
    if strength < 1:  # weaker link: in a share of draws, each quantity comes from its own score
        groups = {i: leg_mask(leg, pricer.teams)[0] for i, leg in usable.items()}
        apart = rng.random(n) >= strength
        for name in sorted(set(groups.values())):
            own = rng.choice(len(table), n, p=table / table.sum())
            for i in (i for i, g in groups.items() if g == name):
                out[i] = np.where(apart, leg_mask(usable[i], pricer.teams)[1][own], out[i])
    return out


def _margin_and_total(by_var: dict[Var, dict[int, MarketInfo]], probs, siblings, model, n, rng, cfg) -> Columns:
    margin, total = sorted(by_var, key=lambda v: v.kind)
    try:
        ref, strength = favorite_of(siblings, margin.event_id, cfg)
    except Rejected:
        return {}
    rho = model.rho(margin, total).value * strength
    x = rng.standard_normal(n)
    y = rho * x + np.sqrt(1 - rho**2) * rng.standard_normal(n)
    return _wins(margin, by_var[margin], probs, x, ref) | _wins(total, by_var[total], probs, y, None)


def _game(legs: dict[int, MarketInfo], probs, siblings: Siblings, model, n, rng, cfg) -> Columns:
    """One game. Whatever its model cannot express is fully linked to the rest, the cautious choice."""
    by_var: dict[Var, dict[int, MarketInfo]] = defaultdict(dict)
    for i, leg in legs.items():
        by_var[leg_var(leg, cfg)][i] = leg
    sport, out = next(iter(legs.values())).sport, {}
    if sport == "soccer":
        out = _soccer(legs, probs, siblings, model, n, rng, cfg)
    elif sport in MARGIN_TOTAL_SPORTS:
        core = {v: group for v, group in by_var.items() if v.kind in ("margin", "total")}
        if len(core) == 2:
            out = _margin_and_total(core, probs, siblings, model, n, rng, cfg)
    for var in sorted(by_var, key=lambda v: v.name):
        rest = {i: leg for i, leg in by_var[var].items() if i not in out}
        if not rest:
            continue
        wins = np.sum(list(out.values()), axis=0) if out else np.zeros(n)
        z = -ndtri(_ranked_uniform(wins, rng))
        first = next(iter(rest.values()))
        ref = first.subject if var.kind.endswith("margin") else None
        if not var.kind.startswith("winner:") and not claim(first, var, ref)[0]:
            z = -z  # the first leg should win when the others do
        out |= _wins(var, rest, probs, z, ref)
    return out


def _topics(legs: dict[int, MarketInfo], probs, model, n, seed: int, cfg) -> Columns:
    """Everything that is not a game. One hidden variable per event, so date ladders are fully linked."""
    by_event: dict[str, dict[int, MarketInfo]] = defaultdict(dict)
    for i, leg in legs.items():
        by_event[leg.event_id][i] = leg
    events = sorted(by_event)
    variables = []
    for event in events:
        tags = tuple(sorted({t for leg in by_event[event].values() for t in leg_var(leg, cfg).themes}))
        variables.append(Var(event, event, "", "market", tags))
    corr = correlation_matrix([Region(v, ((0.0, np.inf),)) for v in variables], model)
    noise = np.stack([_rng(seed, event).standard_normal(n) for event in events])
    z = np.linalg.cholesky(corr) @ noise
    out: Columns = {}
    for row, (event, var) in enumerate(zip(events, variables, strict=True)):
        races: dict[Var, dict[int, MarketInfo]] = defaultdict(dict)
        for i, leg in by_event[event].items():
            own = leg_var(leg, cfg)
            races[own if own.kind.startswith("winner:") else var][i] = leg
        for group_var, group in races.items():
            out |= _wins(replace(group_var, themes=()), group, probs, z[row], None)
    return out


def _rng(seed: int, name: str) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(name.encode())])


def sample_payouts(
    legs: Sequence[MarketInfo],
    probs: dict[str, float],
    model: CorrelationModel,
    n: int,
    seed: int,
    siblings: Siblings = (),
    cfg: Config = DEFAULT,
) -> np.ndarray:
    """n joint results, one column per leg, 1 when the leg wins.

    Each game has its own random stream, so adding legs elsewhere never changes a game's results.
    """
    games: dict[str, dict[int, MarketInfo]] = defaultdict(dict)
    topics: dict[int, MarketInfo] = {}
    for i, leg in enumerate(legs):
        if leg.sport:
            games[leg.event_id][i] = leg
        else:
            topics[i] = leg
    columns: Columns = _topics(topics, probs, model, n, seed, cfg) if topics else {}
    for event, members in games.items():
        own = [(s, p) for s, p in siblings if s.event_id == event]
        columns |= _game(members, probs, own, model, n, _rng(seed, event), cfg)
    out = np.zeros((n, len(legs)), dtype=np.uint8)
    for i, won in columns.items():
        out[:, i] = won
    return out
