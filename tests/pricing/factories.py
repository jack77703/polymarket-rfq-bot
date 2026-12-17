from rfqbot.types import MarketInfo

BASE = {
    "seq": 0, "recv_ms": 0, "source": "mock", "leg_id": "L", "market_id": "m", "event_id": "e",
    "outcome": "Yes", "outcome_index": 0, "question": "q", "sport": "soccer", "bet_type": "moneyline",
    "line": None, "tags": (), "start_ms": None, "exclusive_event": False, "status": "enabled",
}


def info(**kw) -> MarketInfo:
    return MarketInfo(**(BASE | kw))
