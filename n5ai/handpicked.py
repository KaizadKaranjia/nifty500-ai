"""'AI Handpicked' - a short list taken from the day's short-term buy calls, tracked as paper trades in two tabs.

Rule (research on 2017-2026 NSE data; see HISTORY below for what it achieved):
  pool    short-term (2-week) buy calls of the day: call type 'Strong Buy' or 'Buy'
  gate M  the market is in an uptrend: Nifty 500 close above its 50-day AND its 200-day average on the signal day
  filter H the stock closes no more than 5% below its 52-week high (close >= 0.95 x highest high of the last
          252 sessions, today included)

  Tab A  the same levels as the main call: entry up to close + 1 ATR, stop close - 1.5 ATR, target close + 3 ATR,
         at most 10 sessions (TF_RULES['ST'])
  Tab B  the SAME stocks and entry / stop / time limit, only a closer target: close + 2 ATR

Both tabs are paper-traded exactly like the main calls (tracker._eval_trade: enter at the next open if within the entry
limit, then stop / target / time exit, 0.3% costs) in the table hp_calls of data/recommendations.db. A call that
repeats while the same tab's paper trade in that stock is still Pending / Open counts once (repeat_count goes up).

Sessions from 25-Sep-2026 up to the first run with this module are seeded once from the stored daily calls
(daily_calls) with prices and index closes as known on each day (no look-ahead): those rows are marked
source='simulated'. Rows logged by the daily job on the day are source='live'; sessions that were only caught up later
(the job missed the day and ran it with --asof) are filled the same way and marked source='catchup'.

The AI confidence stored with a call (ai_conf) is the target-hit rate of the call's model rank group in the research
('rank-group rate'); it is the same for many stocks and does NOT rank the buy calls - shown for information only.

handpicked.json (written next to signals.json for the APEX popup; compact ASCII JSON, percentages in percent units,
prices in rupees rounded to 2 decimals):
  {schema, kind, session_date, generated_utc,
   gate:   {open, n500_close, sma50, sma200, n500_date, stale},
   rules:  {A: {label, entry_atr, stop_atr, target_atr, max_days, history}, B: {...}},
   today:  {A: [row, ...], B: [row, ...]}        row = TODAY_FIELDS (same stocks in both tabs, own target)
   live:   {A: {calls, by_status, completed, running, not_triggered, target_hit_pct, made_money_pct, avg_result_pct,
                mature, target_hit_pct_mature, made_money_pct_mature, first_date, last_date, by_source, by_month},
            B: {...}}                               calls logged by the daily job (source 'live' / 'catchup')
   rebuilt: {A: {same fields + note}, B: {...}}   the one-time seed (source 'simulated') - kept apart, not evidence
   recent: {A: [last 40 calls, RECENT_FIELDS], B: [...]},
   note}

Research / paper-trading tool - not investment advice.
"""
from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from . import tracker as tk
from .apex_export import _date, _int, _num, _txt
from .common import TF_RULES

log = logging.getLogger("n5ai.handpicked")

SCHEMA_VERSION = 1
POOL_TYPES = ("Strong Buy", "Buy")
NEAR_HIGH = 0.95                       # filter H: close >= 95% of the 52-week high
HIGH_BARS, HIGH_MIN_BARS = 252, 200    # 52-week window (min. bars as in features.dist_52w_high)
SMA_FAST, SMA_SLOW = 50, 200           # gate M on the Nifty 500
GATE_INDEX = "NIFTY500"
BACKFILL_START = pd.Timestamp("2026-09-25")
RECENT_N = 40
NOTE = "research / paper trading only - not investment advice"

_LAB, _SM, _TM, _CM, _HOLD = TF_RULES["ST"]
RULES = {
    "A": {"label": "A - Standard target", "entry_atr": _CM, "stop_atr": _SM, "target_atr": _TM, "max_days": _HOLD},
    "B": {"label": "B - Closer target", "entry_atr": _CM, "stop_atr": _SM, "target_atr": 2.0, "max_days": _HOLD},
}

# What the rule achieved in the research back-test of 3-Dec-2026 on the repaired data (update here when it is re-run).
# Basis: every eligible Nifty 500 stock passing H + M on the day (the AI's calls only exist from 25-Sep-2026), the
# exact paper-trade rules of tracker._eval_trade (next-open entry within the limit, same-bar stop first, 10 sessions,
# 0.3% costs), one open trade per stock at a time. Out-of-sample = Jan-2022 to 24-Sep-2026 (no overlap with the live
# period); the rule was found on 2017-2021. 'likely range' = 95% interval from resampling whole months (trades bunch on
# the same dates, so the plain binomial interval is too narrow). 'avg_stock' = every eligible stock, same levels.
# 'all_signal_days' counts every qualifying stock-day (overlapping trades in the same stock).
_BASIS = ("every eligible Nifty 500 stock passing H + M (the AI calls only exist from 25-Sep-2026), next-open entry, "
          "one open trade per stock, 0.3% costs")
_NOTE = ("likely range = 95% interval from resampling whole months; average stock = every eligible Nifty 500 stock "
         "with the same levels")
HISTORY = {
    "A": {"period": "Jan-2022 to 24-Sep-2026 (out-of-sample back-test)", "period_short": "2022-26", "basis": _BASIS,
          "trades": 11999, "target_hit_pct": 22.7, "target_hit_pct_low": 20.0, "target_hit_pct_high": 25.1,
          "stop_hit_pct": 43.4, "time_exit_pct": 33.9, "made_money_pct": 44.1, "avg_result_pct": 0.11,
          "avg_win_pct": 8.76, "avg_stop_loss_pct": -5.24, "target_distance_pct": 9.0,
          "avg_stock_target_hit_pct": 18.0, "avg_stock_made_money_pct": 43.0, "avg_stock_avg_result_pct": 0.0,
          "by_year": {"2022": 20.5, "2023": 28.5, "2024": 21.7, "2025": 17.9, "2026": 15.9},
          "avg_stock_by_year": {"2022": 16.3, "2023": 23.1, "2024": 18.9, "2025": 15.9, "2026": 16.2},
          "recent": {"period": "Jan-2025 to 24-Sep-2026", "period_short": "2025-26", "trades": 2602,
                     "target_hit_pct": 17.1, "target_hit_pct_low": 14.1, "target_hit_pct_high": 19.9,
                     "made_money_pct": 40.0, "avg_result_pct": -0.41, "avg_stock_target_hit_pct": 16.0},
          "in_sample": {"period": "Apr-2017 to Dec-2021 (the rule was found here)", "period_short": "2017-21",
                        "trades": 7642, "target_hit_pct": 22.0, "made_money_pct": 43.1, "avg_result_pct": -0.02,
                        "avg_stock_target_hit_pct": 17.1},
          "all_signal_days": {"trades": 60321, "target_hit_pct": 20.7, "made_money_pct": 43.3, "avg_result_pct": -0.03},
          "note": _NOTE},
    "B": {"period": "Jan-2022 to 24-Sep-2026 (out-of-sample back-test)", "period_short": "2022-26", "basis": _BASIS,
          "trades": 13957, "target_hit_pct": 38.1, "target_hit_pct_low": 34.9, "target_hit_pct_high": 40.9,
          "stop_hit_pct": 41.8, "time_exit_pct": 20.1, "made_money_pct": 48.2, "avg_result_pct": -0.06,
          "avg_win_pct": 5.57, "avg_stop_loss_pct": -5.24, "target_distance_pct": 6.0,
          "avg_stock_target_hit_pct": 33.8, "avg_stock_made_money_pct": 46.4, "avg_stock_avg_result_pct": -0.1,
          "by_year": {"2022": 34.3, "2023": 45.1, "2024": 37.2, "2025": 32.3, "2026": 29.0},
          "avg_stock_by_year": {"2022": 31.5, "2023": 40.3, "2024": 35.1, "2025": 31.4, "2026": 30.7},
          "recent": {"period": "Jan-2025 to 24-Sep-2026", "period_short": "2025-26", "trades": 2930,
                     "target_hit_pct": 31.0, "target_hit_pct_low": 27.2, "target_hit_pct_high": 34.9,
                     "made_money_pct": 42.7, "avg_result_pct": -0.51, "avg_stock_target_hit_pct": 31.1},
          "in_sample": {"period": "Apr-2017 to Dec-2021 (the rule was found here)", "period_short": "2017-21",
                        "trades": 8869, "target_hit_pct": 37.4, "made_money_pct": 47.0, "avg_result_pct": -0.16,
                        "avg_stock_target_hit_pct": 32.6},
          "all_signal_days": {"trades": 60321, "target_hit_pct": 36.6, "made_money_pct": 47.6, "avg_result_pct": -0.09},
          "note": _NOTE},
}
REBUILT_NOTE = ("rebuilt afterwards from the stored AI calls of a period that was looked at while the rule was chosen - "
                "shown for information, not evidence")

SCHEMA = """
CREATE TABLE IF NOT EXISTS hp_calls (
    hp_id             INTEGER PRIMARY KEY AUTOINCREMENT,
    rule              TEXT NOT NULL,
    signal_date       TEXT NOT NULL,
    symbol            TEXT NOT NULL,
    company           TEXT,
    sector            TEXT,
    timeframe         TEXT NOT NULL DEFAULT 'ST',
    call_type         TEXT,
    side              INTEGER NOT NULL DEFAULT 1,
    close             REAL,
    atr               REAL,
    atr_pct           REAL,
    high_52w          REAL,
    dist_52w_high_pct REAL,
    entry_limit       REAL,
    target            REAL,
    stop              REAL,
    max_days          INTEGER,
    entry_atr         REAL,
    stop_atr          REAL,
    target_atr        REAL,
    ai_conf           REAL,
    n500_close        REAL,
    n500_sma50        REAL,
    n500_sma200       REAL,
    source            TEXT NOT NULL DEFAULT 'live',
    status            TEXT NOT NULL DEFAULT 'Pending',
    outcome           TEXT,
    note              TEXT,
    entry_date        TEXT,
    entry_price       REAL,
    exit_date         TEXT,
    exit_price        REAL,
    result_pct        REAL,
    days_held         INTEGER,
    last_date         TEXT,
    last_price        REAL,
    repeat_count      INTEGER NOT NULL DEFAULT 0,
    last_seen         TEXT,
    created_at        TEXT DEFAULT (datetime('now', 'localtime')),
    updated_at        TEXT,
    UNIQUE (rule, symbol, signal_date)
);
CREATE INDEX IF NOT EXISTS ix_hp_status ON hp_calls (rule, status);
CREATE INDEX IF NOT EXISTS ix_hp_symbol ON hp_calls (rule, symbol);
CREATE TABLE IF NOT EXISTS hp_meta (
    key        TEXT PRIMARY KEY,
    value      TEXT,
    updated_at TEXT
);
"""
OPEN_STATES = tk.OPEN_STATES
DONE_STATES = ("Target hit", "Stop hit", "Time exit")

TODAY_FIELDS = ["symbol", "company", "sector", "call_type", "close", "atr", "atr_pct", "high_52w", "dist_52w_high_pct",
                "entry_limit", "stop", "target", "potential_pct", "loss_pct", "max_days", "ai_conf_pct",
                "tracked_since", "tracked_status"]
RECENT_FIELDS = ["signal_date", "symbol", "company", "call_type", "source", "close", "entry_limit", "target", "stop",
                 "status", "outcome", "entry_date", "entry_price", "exit_date", "exit_price", "result_pct",
                 "days_held", "max_days", "last_date", "last_price", "repeat_count", "last_seen", "note"]


def ensure_schema(con: sqlite3.Connection):
    con.executescript(SCHEMA)
    con.commit()


def _meta_get(con, key: str):
    r = con.execute("SELECT value FROM hp_meta WHERE key = ?", (key,)).fetchone()
    return None if r is None else r[0]


def _meta_set(con, key: str, value: str):
    con.execute("INSERT OR REPLACE INTO hp_meta (key, value, updated_at) VALUES (?, ?, datetime('now','localtime'))",
                (key, value))


def _sector(v) -> str:
    """Same spelling as the 'Sector' column of signals.json."""
    return "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else str(v).title().replace("It", "IT")


# ------------------------------------------------------------------------------------------------------------------
# rule
# ------------------------------------------------------------------------------------------------------------------
def market_gate(bench: dict, asof) -> dict:
    """Gate M: Nifty 500 close > its 50-day and > its 200-day simple average on `asof` (index closes known then).
    'stale' = the last close is not from `asof` or is a carried-forward placeholder bar (O = H = L = C, volume 0, as
    data_update writes when the index file is missing) - shown in the popup; the gate itself is computed as before."""
    asof = pd.Timestamp(asof)
    out = {"open": False, "n500_close": None, "sma50": None, "sma200": None, "n500_date": None, "stale": None}
    b = bench.get(GATE_INDEX) if bench else None
    if b is None or b.empty:
        return out
    b = b.sort_index()
    c = b["close"]
    c = c[c.index <= asof].dropna()
    if c.empty:
        return out
    out.update(n500_close=float(c.iloc[-1]), n500_date=str(c.index[-1].date()))
    try:                                                  # informational only: it must never stop the step
        last = b[b.index == c.index[-1]].iloc[-1]
        px = pd.to_numeric(pd.Series([last.get(k) for k in ("open", "high", "low", "close", "volume")]),
                           errors="coerce")
        flat = bool(px.iloc[:4].notna().all() and px.iloc[:4].nunique() == 1)
        vol0 = bool(pd.isna(px.iloc[4]) or px.iloc[4] <= 0)
        out["stale"] = bool(c.index[-1].normalize() != asof.normalize() or (flat and vol0))
    except Exception:
        out["stale"] = None
    if len(c) >= SMA_SLOW:
        out.update(sma50=float(c.iloc[-SMA_FAST:].mean()), sma200=float(c.iloc[-SMA_SLOW:].mean()))
        out["open"] = bool(out["n500_close"] > out["sma50"] and out["n500_close"] > out["sma200"])
    return out


def near_high(df: pd.DataFrame | None, asof) -> tuple[float, float] | None:
    """(close on asof, highest high of the last 252 sessions incl. asof) from the price history, or None."""
    if df is None or df.empty:
        return None
    d = df[df.index <= pd.Timestamp(asof)]
    if len(d) < HIGH_MIN_BARS:
        return None
    hi = float(d["high"].iloc[-HIGH_BARS:].max())
    c = float(d["close"].iloc[-1])
    if not (np.isfinite(hi) and np.isfinite(c)) or hi <= 0:
        return None
    return c, hi


def passes_h(close: float, high_52w: float) -> bool:
    return bool(close >= NEAR_HIGH * high_52w)


def levels(close: float, atr: float) -> dict:
    """Entry limit / stop / targets exactly as engine.decide computes them for a short-term buy (side +1)."""
    c, at = float(close), float(atr)
    return {"entry_limit": c + _CM * at, "stop": c - _SM * at, "target_a": c + RULES["A"]["target_atr"] * at,
            "target_b": c + RULES["B"]["target_atr"] * at}


def _pick(cands: pd.DataFrame, prices: dict, bench: dict, asof, universe: pd.DataFrame | None) -> tuple:
    """cands: symbol, call_type, close, atr, ai_conf (the pool) -> rows passing H on `asof`, plus the gate M."""
    g = market_gate(bench, asof)
    cols = ["symbol", "company", "sector", "call_type", "close", "atr", "atr_pct", "high_52w", "dist_52w_high_pct",
            "entry_limit", "stop", "target_a", "target_b", "potential_a_pct", "potential_b_pct", "loss_pct",
            "ai_conf"]
    if not g["open"] or cands.empty:
        return pd.DataFrame(columns=cols), g
    comp, sect = {}, {}
    if universe is not None and len(universe):
        comp = dict(zip(universe["symbol"], universe["company"]))
        sect = dict(zip(universe["symbol"], universe["industry"]))
    rows = []
    for x in cands.itertuples(index=False):
        c, at = tk._f(x.close), tk._f(x.atr)
        if c is None or at is None or c <= 0 or at <= 0:
            continue
        nh = near_high(prices.get(x.symbol), asof)
        if nh is None or not passes_h(*nh):
            continue
        lv = levels(c, at)
        rows.append({"symbol": x.symbol, "company": comp.get(x.symbol, ""), "sector": _sector(sect.get(x.symbol)),
                     "call_type": x.call_type, "close": c, "atr": at, "atr_pct": 100 * at / c, "high_52w": nh[1],
                     "dist_52w_high_pct": 100 * (nh[0] / nh[1] - 1), **lv,
                     "potential_a_pct": 100 * (lv["target_a"] - c) / c, "potential_b_pct": 100 * (lv["target_b"] - c) / c,
                     "loss_pct": 100 * (c - lv["stop"]) / c, "ai_conf": tk._f(x.ai_conf)})
    R = pd.DataFrame(rows, columns=cols)
    return R.sort_values("symbol", kind="stable").reset_index(drop=True), g   # alphabetical: no ranking implied


def select(decisions: pd.DataFrame, prices: dict, bench: dict, asof, universe: pd.DataFrame | None = None) -> tuple:
    """Today's handpicked rows from the engine decisions of the session `asof` -> (DataFrame, gate dict)."""
    D = decisions
    m = (D["tf"] == "ST") & (D["side"] > 0) & D["type"].isin(POOL_TYPES)
    if "eligible" in D:
        m &= D["eligible"].astype(bool)
    P = D.loc[m, ["symbol", "type", "close", "atr"]].rename(columns={"type": "call_type"})
    P["ai_conf"] = D.loc[m, "conf_buy"] if "conf_buy" in D else np.nan   # rank-group target-hit rate (not a ranking)
    return _pick(P, prices, bench, asof, universe)


def select_from_daily(con, date, prices: dict, bench: dict, universe: pd.DataFrame | None = None) -> tuple:
    """Same rule from the stored daily calls of a past session (used for the seed and for caught-up sessions)."""
    d = str(pd.Timestamp(date).date())
    P = pd.read_sql_query("SELECT symbol, call_type, close, atr, conf_buy AS ai_conf FROM daily_calls "
                          "WHERE call_date = ? AND timeframe = 'ST' AND side > 0 AND call_type IN (?, ?)",
                          con, params=(d, *POOL_TYPES))
    return _pick(P, prices, bench, pd.Timestamp(d), universe)


# ------------------------------------------------------------------------------------------------------------------
# paper trades
# ------------------------------------------------------------------------------------------------------------------
def log_calls(con, rows: pd.DataFrame, date, gate: dict | None = None, source: str = "live",
              commit: bool = True) -> dict:
    """Store the day's handpicked calls for both tabs; a repeat of a still running call counts once.
    commit=False leaves the transaction open (run_latest / backfill commit or roll back the whole step)."""
    d = str(pd.Timestamp(date).date())
    gate = gate or {}
    out = {}
    for rule, rr in RULES.items():
        new = rep = 0
        tcol = "target_a" if rule == "A" else "target_b"
        for _, x in rows.iterrows():
            row = con.execute("SELECT hp_id, last_seen FROM hp_calls WHERE rule = ? AND symbol = ? AND status IN "
                              "('Pending','Open') ORDER BY signal_date DESC LIMIT 1", (rule, x["symbol"])).fetchone()
            if row is not None:
                if (row[1] or "") < d:
                    con.execute("UPDATE hp_calls SET repeat_count = repeat_count + 1, last_seen = ?, "
                                "updated_at = datetime('now','localtime') WHERE hp_id = ?", (d, row[0]))
                    rep += 1
                continue
            cur = con.execute(
                "INSERT OR IGNORE INTO hp_calls (rule, signal_date, symbol, company, sector, timeframe, call_type, side, "
                "close, atr, atr_pct, high_52w, dist_52w_high_pct, entry_limit, target, stop, max_days, entry_atr, "
                "stop_atr, target_atr, ai_conf, n500_close, n500_sma50, n500_sma200, source, status, last_seen, "
                "updated_at) VALUES (?,?,?,?,?,'ST',?,1,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'Pending',?,"
                "datetime('now','localtime'))",
                (rule, d, x["symbol"], x["company"], x["sector"], x["call_type"], tk._f(x["close"]), tk._f(x["atr"]),
                 tk._f(x["atr_pct"]), tk._f(x["high_52w"]), tk._f(x["dist_52w_high_pct"]), tk._f(x["entry_limit"]),
                 tk._f(x[tcol]), tk._f(x["stop"]), int(rr["max_days"]), rr["entry_atr"], rr["stop_atr"],
                 rr["target_atr"], tk._f(x["ai_conf"]), tk._f(gate.get("n500_close")), tk._f(gate.get("sma50")),
                 tk._f(gate.get("sma200")), source, d))
            new += cur.rowcount
        out[rule] = {"new": new, "repeat": rep}
    if commit:
        con.commit()
    log.info("handpicked calls for %s (%s): %s", d, source, out)
    return out


def evaluate(con, prices: dict, ca: pd.DataFrame | None = None, upto=None, commit: bool = True) -> dict:
    """Re-check every Pending/Open handpicked call - same paper-trade rules and corporate-action factors as
    Tracker.evaluate. `upto` = judge with the prices known on that day only (seed / catch-up)."""
    recs = pd.read_sql_query("SELECT * FROM hp_calls WHERE status IN ('Pending','Open')", con)
    if recs.empty:
        return {}
    ca = ca if ca is not None else pd.DataFrame(columns=["symbol", "ex_date", "factor"])
    if len(ca):
        ca = ca.assign(ex_date=pd.to_datetime(ca["ex_date"]))
    upto = None if upto is None else pd.Timestamp(upto)
    counts: dict = {}
    for _, r in recs.iterrows():
        df = prices.get(r["symbol"])
        if df is None or df.empty:
            continue
        if upto is not None:
            df = df[df.index <= upto]
        sd = pd.Timestamp(r["signal_date"])
        cf = float(np.prod(ca.loc[(ca["symbol"] == r["symbol"]) & (ca["ex_date"] > sd), "factor"].astype(float)))
        upd = tk._eval_trade(r, df, sd, cf)
        if upd:
            upd["updated_at"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
            cols = ", ".join(f"{k} = ?" for k in upd)
            con.execute(f"UPDATE hp_calls SET {cols} WHERE hp_id = ?", (*upd.values(), int(r["hp_id"])))
            st = upd.get("status", r["status"])
            counts[st] = counts.get(st, 0) + 1
    if commit:
        con.commit()
    return counts


def backfill(con, prices: dict, bench: dict, universe: pd.DataFrame | None, ca: pd.DataFrame | None, until,
             start=BACKFILL_START, source: str = "simulated", mark: bool = True, commit: bool = True) -> dict:
    """Seed hp_calls for the stored sessions start <= date < until, day by day with only the prices known then.
    With mark=True it runs once (marker 'backfill_done' in hp_meta). commit=False (from run_latest) writes nothing
    permanent until the caller commits, so a failure part-way leaves no half seed behind."""
    if commit:
        ensure_schema(con)                                # (executescript commits; run_latest calls it up front)
    if mark and _meta_get(con, "backfill_done") is not None:
        return {"skipped": "already done"}
    start, until = pd.Timestamp(start), pd.Timestamp(until)
    dates = [pd.Timestamp(r[0]) for r in con.execute("SELECT DISTINCT call_date FROM daily_calls ORDER BY call_date")]
    dates = [d for d in dates if start <= d < until]
    n_rows = {"A": 0, "B": 0}
    for d in dates:
        evaluate(con, prices, ca, upto=d, commit=False)   # repeats are judged with the trades as they stood that day
        rows, g = select_from_daily(con, d, prices, bench, universe)
        if len(rows):
            got = log_calls(con, rows, d, g, source, commit=False)
            for k in n_rows:
                n_rows[k] += got[k]["new"]
    info = {"sessions": len(dates), "first": str(dates[0].date()) if dates else None,
            "last": str(dates[-1].date()) if dates else None, "new_calls": n_rows, "source": source}
    if dates:
        _set_last_session(con, dates[-1])
    if mark:
        _meta_set(con, "backfill_done", json.dumps({**info, "start": str(start.date()), "until": str(until.date()),
                                                     "utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")}))
    if commit:
        con.commit()
    if dates or mark:
        log.info("handpicked %s rows for %d session(s) %s..%s: %s", source, len(dates), info["first"], info["last"],
                 n_rows)
    return info


def _set_last_session(con, d):
    d = str(pd.Timestamp(d).date())
    old = _meta_get(con, "last_session")
    if old is None or old < d:
        _meta_set(con, "last_session", d)


def run_latest(con, decisions: pd.DataFrame, prices: dict, bench: dict, universe: pd.DataFrame | None,
               ca: pd.DataFrame | None, session_date) -> dict:
    """Daily step for the latest session: seed once / fill caught-up sessions, re-check the running handpicked
    trades, select and log today's calls. Returns today's rows (with the tracked trade of each) and the gate.
    All of it is ONE transaction: committed at the end, rolled back on any error (no half seed / catch-up)."""
    ensure_schema(con)                                    # executescript commits - so it runs before any write
    d = pd.Timestamp(session_date).normalize()
    info: dict = {}
    try:
        if _meta_get(con, "backfill_done") is None:
            info["backfill"] = backfill(con, prices, bench, universe, ca, until=d, start=BACKFILL_START,
                                        source="simulated", commit=False)
        else:
            last = _meta_get(con, "last_session")    # sessions only caught up with --asof since the last run
            if last is not None and pd.Timestamp(last) < d:
                cu = backfill(con, prices, bench, universe, ca, until=d, start=pd.Timestamp(last) + pd.Timedelta(days=1),
                              source="catchup", mark=False, commit=False)
                if cu["sessions"]:
                    info["catchup"] = cu
        evaluate(con, prices, ca, commit=False)
        # the day's pool from the stored AI calls (daily_calls, as the seed and catch-up use); the engine decisions
        # only when the day's calls were not stored
        if con.execute("SELECT 1 FROM daily_calls WHERE call_date = ? LIMIT 1", (str(d.date()),)).fetchone():
            rows, gate = select_from_daily(con, d, prices, bench, universe)
            info["pool"] = "daily_calls"
        else:
            rows, gate = select(decisions, prices, bench, d, universe)
            info["pool"] = "decisions"
        info["log"] = log_calls(con, rows, d, gate, "live", commit=False)
        _set_last_session(con, d)
        info["evaluated"] = evaluate(con, prices, ca, commit=False)
        con.commit()
    except Exception:
        con.rollback()
        raise
    tracked = {}
    for rule in RULES:
        for sym, sd, st in con.execute("SELECT symbol, signal_date, status FROM hp_calls WHERE rule = ? AND "
                                       "last_seen = ? ORDER BY signal_date", (rule, str(d.date()))):
            tracked[(rule, sym)] = (sd, st)
    log.info("AI Handpicked %s: gate %s (Nifty 500 %.2f, 50-day %s, 200-day %s), %d stock(s); %s", d.date(),
             "open" if gate["open"] else "closed", gate["n500_close"] or float("nan"), _num(gate["sma50"], 2),
             _num(gate["sma200"], 2), len(rows), info["log"])
    return {"today": rows, "gate": gate, "tracked": tracked, **info}


# ------------------------------------------------------------------------------------------------------------------
# export
# ------------------------------------------------------------------------------------------------------------------
def _rate(num, den, nd=1):
    return round(100.0 * num / den, nd) if den else None


def _stats(T: pd.DataFrame) -> dict:
    done = T[T["status"].isin(DONE_STATES)]
    res = pd.to_numeric(done["result_pct"], errors="coerce")
    return {"calls": int(len(T)), "completed": int(len(done)), "running": int(T["status"].isin(OPEN_STATES).sum()),
            "not_triggered": int(T["status"].eq("Not triggered").sum()),
            "target_hit_pct": _rate(int(done["status"].eq("Target hit").sum()), len(done)),
            "made_money_pct": _rate(int((res > 0).sum()), len(done)),
            "avg_result_pct": _num(res.mean(), 3) if len(done) else None}


def live_summary(T: pd.DataFrame) -> dict:
    """Success of one tab's paper trades: totals by status, rates over completed trades, by source and by month."""
    if T.empty:
        return {**_stats(T), "by_status": {}, "mature": 0, "target_hit_pct_mature": None,
                "made_money_pct_mature": None, "first_date": None, "last_date": None, "by_source": {}, "by_month": []}
    out = _stats(T)
    out["by_status"] = {k: int(v) for k, v in T["status"].value_counts().sort_index().items()}
    # 'mature' = every call of that signal date is finished (no early-close bias from trades still running)
    open_days = set(T.loc[T["status"].isin(OPEN_STATES), "signal_date"])
    M = T[T["status"].isin(DONE_STATES) & ~T["signal_date"].isin(open_days)]
    mres = pd.to_numeric(M["result_pct"], errors="coerce")
    out.update(mature=int(len(M)), target_hit_pct_mature=_rate(int(M["status"].eq("Target hit").sum()), len(M)),
               made_money_pct_mature=_rate(int((mres > 0).sum()), len(M)),
               first_date=str(T["signal_date"].min()), last_date=str(T["signal_date"].max()))
    out["by_source"] = {s: _stats(g) for s, g in T.groupby("source", sort=True)}
    mon = T["signal_date"].astype(str).str[:7]
    out["by_month"] = [{"month": m, **_stats(g)} for m, g in T.groupby(mon, sort=True)]
    return out


def _today_rows(rows: pd.DataFrame, rule: str, tracked: dict) -> list[dict]:
    out = []
    tcol, pcol = ("target_a", "potential_a_pct") if rule == "A" else ("target_b", "potential_b_pct")
    for _, x in rows.iterrows():
        sd, st = tracked.get((rule, x["symbol"]), (None, None))
        v = {"symbol": _txt(x["symbol"], 40), "company": _txt(x["company"], 200), "sector": _txt(x["sector"], 100),
             "call_type": _txt(x["call_type"], 60), "close": _num(x["close"], 2), "atr": _num(x["atr"], 2),
             "atr_pct": _num(x["atr_pct"], 2), "high_52w": _num(x["high_52w"], 2),
             "dist_52w_high_pct": _num(x["dist_52w_high_pct"], 2), "entry_limit": _num(x["entry_limit"], 2),
             "stop": _num(x["stop"], 2), "target": _num(x[tcol], 2), "potential_pct": _num(x[pcol], 2),
             "loss_pct": _num(x["loss_pct"], 2), "max_days": int(RULES[rule]["max_days"]),
             # the rank-group rate is measured for the 3-ATR target, so it is not shown for tab B's 2-ATR target
             "ai_conf_pct": None if rule != "A" or tk._f(x["ai_conf"]) is None else _num(100 * float(x["ai_conf"]), 2),
             "tracked_since": _date(sd), "tracked_status": _txt(st, 30)}
        out.append({k: v[k] for k in TODAY_FIELDS})
    return out


def _recent_rows(T: pd.DataFrame) -> list[dict]:
    T = T.sort_values(["signal_date", "symbol"], ascending=[False, True], kind="stable").head(RECENT_N)
    out = []
    for _, x in T.iterrows():
        out.append({"signal_date": _date(x["signal_date"]), "symbol": _txt(x["symbol"], 40),
                    "company": _txt(x["company"], 200), "call_type": _txt(x["call_type"], 60),
                    "source": _txt(x["source"], 20), "close": _num(x["close"], 2),
                    "entry_limit": _num(x["entry_limit"], 2), "target": _num(x["target"], 2),
                    "stop": _num(x["stop"], 2), "status": _txt(x["status"], 30), "outcome": _txt(x["outcome"], 10),
                    "entry_date": _date(x["entry_date"]), "entry_price": _num(x["entry_price"], 2),
                    "exit_date": _date(x["exit_date"]), "exit_price": _num(x["exit_price"], 2),
                    "result_pct": _num(x["result_pct"], 3), "days_held": _int(x["days_held"]),
                    "max_days": _int(x["max_days"]),          # the call's own time limit (sessions)
                    "last_date": _date(x["last_date"]), "last_price": _num(x["last_price"], 2),
                    "repeat_count": _int(x["repeat_count"]), "last_seen": _date(x["last_seen"]),
                    "note": _txt(x["note"], 500)})
    return out


def build(con, session_date, today: pd.DataFrame | None, gate: dict, generated_utc: str,
          tracked: dict | None = None) -> dict:
    """The handpicked.json document (pure data; see the module docstring). 'live' counts the calls logged by the
    daily job (source 'live' and 'catchup'); the seeded calls (source 'simulated') are kept apart in 'rebuilt'."""
    ensure_schema(con)
    today = today if today is not None else pd.DataFrame()
    tracked = tracked or {}
    T = pd.read_sql_query("SELECT * FROM hp_calls", con)
    sim = T["source"].eq("simulated")
    rules = {k: {**{kk: (float(vv) if kk.endswith("_atr") else vv) for kk, vv in r.items()},
                 "history": HISTORY.get(k)} for k, r in RULES.items()}
    doc = {"schema": SCHEMA_VERSION, "kind": "handpicked", "session_date": str(pd.Timestamp(session_date).date()),
           "generated_utc": generated_utc,
           "gate": {"open": bool(gate.get("open")), "n500_close": _num(gate.get("n500_close"), 2),
                    "sma50": _num(gate.get("sma50"), 2), "sma200": _num(gate.get("sma200"), 2),
                    "n500_date": gate.get("n500_date"),
                    "stale": None if gate.get("stale") is None else bool(gate.get("stale"))},
           "rules": rules,
           "today": {k: (_today_rows(today, k, tracked) if len(today) else []) for k in RULES},
           "live": {k: live_summary(T[(T["rule"] == k) & ~sim]) for k in RULES},
           "rebuilt": {k: {**live_summary(T[(T["rule"] == k) & sim]), "note": REBUILT_NOTE} for k in RULES},
           "recent": {k: _recent_rows(T[T["rule"] == k]) for k in RULES},
           "note": NOTE}
    return doc


def export(out_dir, session_date, con, today: pd.DataFrame | None, gate: dict, generated_utc: str | None = None,
           tracked: dict | None = None) -> Path:
    """Write out_dir/handpicked.json (compact ASCII JSON, written atomically)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gen = generated_utc or pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    doc = build(con, session_date, today, gate, gen, tracked)
    path = out_dir / "handpicked.json"
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="ascii") as fh:
        json.dump(doc, fh, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    tmp.replace(path)
    log.info("handpicked.json written: gate %s, today A %d / B %d", "open" if doc["gate"]["open"] else "closed",
             len(doc["today"]["A"]), len(doc["today"]["B"]))
    return path
