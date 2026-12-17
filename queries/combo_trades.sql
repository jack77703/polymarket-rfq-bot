-- Executed Polymarket combos. Run at dune.com, export the result as CSV, then:
--   uv run rfqbot import-dune path/to/export.csv
-- Only requests that traded are on the blockchain. Unfilled and expired RFQs are not.
SELECT t.block_time, t.tx_hash, t.evt_index, t.market_id, t.outcome,
       t.maker_side AS trader_side, t.price, t.shares, t.amount, d.legs
FROM polymarket_polygon.combo_trades_v2 t
LEFT JOIN polymarket_polygon.combo_details_v2 d
  ON t.outcome_id = d.outcome_id
WHERE t.is_taker_side
  AND t.block_month >= DATE '2026-12-01'
  AND t.block_time >= NOW() - INTERVAL '6' DAY   -- 1-minute leg prices are kept for about 7 days
ORDER BY t.block_time
LIMIT 1000
