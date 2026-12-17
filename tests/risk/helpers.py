from rfqbot.types import MarketInfo


def info(leg, market=None, event="game:1", tags=("sports",), sport="soccer"):
    return MarketInfo(0, 0, "mock", leg, market or f"m-{leg}", event, "Yes", 0, "q", sport, "moneyline", None,
                      tags, None, False, "enabled")


def politics(leg, event, tag="iran"):
    return info(leg, event=event, tags=("politics", tag), sport="")
