"""Reads final leg payouts from Polymarket's resolution records."""

from rfqbot.types import E6


def resolved_payouts(rows: list[dict]) -> dict[str, list[int]]:
    """Condition ID to payout per outcome, for markets that are fully resolved."""
    out = {}
    for row in rows:
        payouts = row.get("payouts") or []
        if row.get("status") == "resolved" and payouts and all(0 <= p <= E6 for p in payouts):
            out[row["condition_id"]] = [int(p) for p in payouts]
    return out
