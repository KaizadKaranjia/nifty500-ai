"""Quick self-checks of the parsers, the trade evaluation and the corporate-action logic (no network needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from n5ai import data_update as du  # noqa: E402
from n5ai import handpicked as hp  # noqa: E402
from n5ai import tracker as tk  # noqa: E402

ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok &= bool(cond)


# 1. NSE index close file (format of ind_close_all_DDMMYYYY.csv)
raw = (b'Index Name,Index Date,Open Index Value,High Index Value,Low Index Value,Closing Index Value,Points Change,'
       b'Change(%),Volume,Turnover (Rs. Cr.),P/E,P/B,Div Yield\n'
       b'Nifty 50,25-09-2026,23035.00,23162.70,23020.95,23140.50,77.40,0.34,242720711,21000.5,20.1,3.4,1.3\n'
       b'Nifty Next 50,25-09-2026,60000,60500,59800,60200,10,0.1,1000,500,20,3,1\n'
       b'Nifty 500,25-09-2026,21000,21100,20900,21050,10,0.1,1000,500,20,3,1\n'
       b'Nifty Midcap 150,25-09-2026,-,-,-,19500.25,10,0.1,1000,500,20,3,1\n'
       b'Nifty Smallcap 250,25-09-2026,15000,15100,14900,15050,10,0.1,1000,500,20,3,1\n')
x = du.read_ind_close(raw)
check("index file parsed (5 indices)", len(x) == 5 and abs(x["NIFTY50"][3] - 23140.50) < 1e-9)
check("missing open/high/low fall back to close", x["MIDCAP150"][0] == 19500.25)

# 2. trade evaluation
idx = pd.bdate_range("2026-09-01", periods=15)
def frame(o, h, l, c):
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c}, index=idx[:len(o)])
base = dict(entry_limit=101.0, target=106.0, stop=97.0, side=1, max_days=10, close=100.0)
sd = idx[0]
df = frame([100, 100.5, 101, 104], [100, 101, 103, 107], [100, 99.5, 100, 103], [100, 100.8, 102, 106.5])
u = tk._eval_trade(pd.Series(base), df, sd, 1.0)
check("target hit on day 3 at the target price", u["status"] == "Target hit" and u["exit_price"] == 106.0
      and u["days_held"] == 3 and abs(u["result_pct"] - 100 * (106 / 100.5 - 1 - 0.003)) < 1e-9)
df = frame([100, 100.5, 99, 96], [100, 101, 99.5, 97], [100, 99.5, 98, 95], [100, 100, 98.5, 95.5])
u = tk._eval_trade(pd.Series(base), df, sd, 1.0)
check("gap below the stop exits at the open", u["status"] == "Stop hit" and u["exit_price"] == 96 and u["outcome"] == "Loss")
df = frame([100, 102], [100, 103], [100, 101], [100, 102])
u = tk._eval_trade(pd.Series(base), df, sd, 1.0)
check("open above the entry limit = not triggered", u["status"] == "Not triggered")
df = frame([100] + [100.2] * 10, [100] + [101] * 10, [100] + [99] * 10, [100] + [100.9] * 10)
u = tk._eval_trade(pd.Series(base), df, sd, 1.0)
check("time exit after 10 sessions", u["status"] == "Time exit" and u["days_held"] == 10 and u["exit_price"] == 100.9)
df = frame([100, 100.2, 100.4], [100, 101, 101], [100, 99, 99], [100, 100.5, 100.6])
u = tk._eval_trade(pd.Series(base), df, sd, 1.0)
check("still running -> Open with mark-to-market", u["status"] == "Open" and u["days_held"] == 2)
df = frame([200, 201, 203, 208], [200, 202, 206, 214], [200, 199, 200, 206], [200, 201.6, 204, 213])
u = tk._eval_trade(pd.Series(base), df, sd, 2.0)
check("levels follow a 1:1 bonus (factor 2)", u["status"] == "Target hit" and abs(u["exit_price"] - 106.0) < 1e-9)
short = dict(entry_limit=99.0, target=94.0, stop=103.0, side=-1, max_days=10, close=100.0)
df = frame([100, 99.5, 97, 95], [100, 100, 98, 95.5], [100, 98, 96, 93.5], [100, 98.2, 96.5, 94])
u = tk._eval_trade(pd.Series(short), df, sd, 1.0)
check("short trade target", u["status"] == "Target hit" and u["exit_price"] == 94.0 and u["outcome"] == "Win")

# 3. avoid evaluation vs the average stock
closes = pd.DataFrame({"A": np.linspace(100, 90, 15), "B": np.linspace(100, 110, 15), "C": np.linspace(100, 105, 15)},
                      index=idx)
rec = pd.Series(dict(max_days=10, close=100.0))
dfA = pd.DataFrame({"close": closes["A"]})
u = tk._eval_avoid(rec, dfA, closes, idx[0], 1.0)
check("avoid call on a laggard is correct", u["status"] == "Correct" and u["excess_pct"] < 0)
dfB = pd.DataFrame({"close": closes["B"]})
u = tk._eval_avoid(rec, dfB, closes, idx[0], 1.0)
check("avoid call on a leader is wrong", u["status"] == "Wrong")

# 4. corporate action from PREV_CLOSE
class S:  # minimal stand-in for PriceStore
    prices = {"XYZ": pd.DataFrame({c: [100.0, 102.0] for c in ("open", "high", "low", "close")} |
                                  {"volume": [1000.0, 1000.0], "deliv_qty": [500.0, 500.0], "trades": [10.0, 10.0],
                                   "series": ["EQ", "EQ"], "deliv_per": [50.0, 50.0], "turnover_cr": [0.01, 0.01]},
                                  index=pd.DatetimeIndex(["2026-09-24", "2026-09-25"], name="date"))}
    ca_new = []
    ca_run = []
b = pd.DataFrame({"SERIES": ["EQ"], "PREV_CLOSE": [51.0], "OPEN_PRICE": [51.5], "HIGH_PRICE": [52.0], "LOW_PRICE": [50.5],
                  "CLOSE_PRICE": [51.8], "TTL_TRD_QNTY": [2500.0], "DELIV_QTY": [1000.0], "NO_OF_TRADES": [30.0]},
                 index=["XYZ"])
st = du.apply_bhav(S, pd.Timestamp("2026-09-28"), b)
d = S.prices["XYZ"]
check("1:1 split detected and history halved", st["ca"] == 1 and abs(d["close"].iloc[1] - 51.0) < 1e-9
      and abs(d["volume"].iloc[0] - 2000.0) < 1e-9 and len(d) == 3 and d.index[-1] == pd.Timestamp("2026-09-28"))
# 5. holiday copies on the mirror: a file named for 14-Sep that holds 11-Sep data is treated as "not available"
rows = "\n".join(f"SYM{i}, EQ, 11-Sep-2026, 100, 100, 101, 99, 100, 100.5, 100, 1000, 1, 10, 500, 50" for i in range(600))
raw = ("SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE, AVG_PRICE, "
       "TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER\n" + rows).encode()
try:
    du.validate_bhav_for(pd.Timestamp("2026-09-14"))(raw)
    stale = False
except du.StaleFile:
    stale = True
check("stale holiday copy detected", stale)
try:
    du.validate_bhav_for(pd.Timestamp("2026-09-11"))(raw)
    good = True
except Exception:
    good = False
check("same file accepted for its own date", good)

# 6. a new Nifty 500 member whose tracker history runs past the store must not move the store's last session
#    (1-Dec-2026: HEGRAPHITE had 30-Nov, the store ended 27-Nov, so the 30-Nov bhavcopy was never downloaded)
import tempfile  # noqa: E402


class FakeFetcher:
    def __init__(self, files):
        self.files, self.urls = files, []

    def get(self, url):
        self.urls.append(url)
        return ("ok", self.files[url]) if url in self.files else ("missing", None)


def bars(dates):
    ix = pd.DatetimeIndex(pd.to_datetime(dates), name="date")
    one = [100.0] * len(ix)
    return pd.DataFrame({"open": one, "high": one, "low": one, "close": one, "volume": [1000.0] * len(ix),
                         "deliv_qty": [500.0] * len(ix), "trades": [10.0] * len(ix), "series": ["EQ"] * len(ix),
                         "deliv_per": [50.0] * len(ix), "turnover_cr": [0.01] * len(ix)}, index=ix)


def tracker_csv(dates):
    return ("Date,Open,High,Low,Close,Volume,Series,TOTAL_TRADES,QTY_PER_TRADE,DLV_QTY\n" +
            "".join(f"{d},540.0,542.0,529.8,529.8,643706,BE,3303,194.89,643706\n" for d in dates)).encode()


def bhav_csv(date1, rows):
    """sec_bhavdata_full file for one session: rows = {symbol: (prev_close, close)}, padded to 520 rows."""
    rows = dict(rows) | {f"FILL{i}": (50.0, 50.0) for i in range(520 - len(rows))}
    return ("SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE, AVG_PRICE, "
            "TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER\n" +
            "".join(f"{s}, EQ, {date1}, {p}, {c}, {c}, {c}, {c}, {c}, {c}, 1000, 1, 10, 500, 50\n"
                    for s, (p, c) in rows.items())).encode()


with tempfile.TemporaryDirectory() as tmp:
    store = du.PriceStore(Path(tmp))
    old = [f"S{i:03d}" for i in range(460)]
    store.prices = {s: bars(["2026-11-26", "2026-11-27"]) for s in old[:5] + ["GONE"]}
    store.universe = pd.DataFrame({"symbol": old + ["GONE"], "company": old + ["Gone Ltd"],
                                   "industry": ["X"] * 461, "status": ["ok"] * 461, "note": [""] * 461})
    cons = ("Company Name,Industry,Symbol,Series,ISIN Code\n" +
            "".join(f"{s} Ltd,X,{s},EQ,INE{i:09d}\n" for i, s in enumerate(old + ["NEWA", "NEWB"]))).encode()
    hist = "https://tracker.test/{symbol_lower}.csv"
    ff = FakeFetcher({"https://list.test/n500.csv": cons,
                      hist.format(symbol_lower="newa"): tracker_csv(["2026-11-26", "2026-11-27", "2026-11-30"]),
                      hist.format(symbol_lower="newb"): tracker_csv(["2026-11-30"])})
    scfg = {"constituents_url": "https://list.test/n500.csv", "history_url": hist, "refresh_days": "7",
            "nse_bhav_url": "https://bhav.test/{ddmmyyyy}.csv", "mirror_bhav_url": ""}
    du.refresh_universe(store, ff, scfg, pd.Timestamp("2026-12-01"), force=True)
    U = store.universe.set_index("symbol")
    check("new members added, leaver marked removed", U.at["NEWA", "status"] == "ok" and U.at["NEWB", "status"] == "ok"
          and U.at["GONE", "status"] == "removed")
    check("tracker bars after the store's last session are left out",
          store.prices["NEWA"].index.max() == pd.Timestamp("2026-11-27") and len(store.prices["NEWA"]) == 2)
    check("store's last session stays 27-Nov, so 30-Nov is still downloaded",
          store.last_date() == pd.Timestamp("2026-11-27"))
    check("stock listed after the store's last session starts empty, no 400-day backfill",
          len(store.prices["NEWB"]) == 0 and not any(u.startswith("https://bhav.test/") for u in ff.urls))
    ff.files["https://bhav.test/30112026.csv"] = bhav_csv("30-Nov-2026", {**{s: (100.0, 101.0) for s in old[:5]},
                                                                          "NEWA": (529.8, 531.0), "NEWB": (0.0, 99.0)})
    applied = du.update_prices(store, ff, scfg, pd.Timestamp("2026-12-01"))
    check("30-Nov downloaded and applied to old and new members, no false corporate action",
          applied == [pd.Timestamp("2026-11-30")] and store.prices["S000"].index.max() == pd.Timestamp("2026-11-30")
          and store.prices["NEWA"].index.max() == pd.Timestamp("2026-11-30") and len(store.prices["NEWB"]) == 1
          and not store.ca_run)

# 7. tracker bars on dates the store never downloaded (a Sunday Muhurat session) are left out for new members
with tempfile.TemporaryDirectory() as tmp:
    store = du.PriceStore(Path(tmp))
    old = [f"S{i:03d}" for i in range(460)]
    days = ["2026-11-06", "2026-11-09", "2026-11-27"]
    store.prices = {s: bars(days) for s in old[:5]}
    store.bench = {"NIFTY50": bars(days)[["open", "high", "low", "close", "volume"]]}
    store.universe = pd.DataFrame({"symbol": old, "company": old, "industry": ["X"] * 460, "status": ["ok"] * 460,
                                   "note": [""] * 460})
    cons = ("Company Name,Industry,Symbol,Series,ISIN Code\n" +
            "".join(f"{s} Ltd,X,{s},EQ,INE{i:09d}\n" for i, s in enumerate(old + ["NEWC"]))).encode()
    ff = FakeFetcher({"https://list.test/n500.csv": cons,
                      hist.format(symbol_lower="newc"): tracker_csv(["2016-06-03", "2026-11-06", "2026-11-08",
                                                                     "2026-11-09", "2026-11-27"])})
    du.refresh_universe(store, ff, scfg, pd.Timestamp("2026-12-01"), force=True)
    check("stray Sunday bar dropped, older history and store sessions kept",
          [str(x.date()) for x in store.prices["NEWC"].index] == ["2016-06-03", "2026-11-06", "2026-11-09", "2026-11-27"])

# 8. a store where one stock is already ahead (saved by the old code) downloads the missing session for the rest
with tempfile.TemporaryDirectory() as tmp:
    store = du.PriceStore(Path(tmp))
    old = [f"S{i:03d}" for i in range(5)]
    hist70 = [str(x.date()) for x in pd.bdate_range(end="2026-11-27", periods=70)]
    store.prices = {s: bars(hist70) for s in old}
    store.prices["AHEAD"] = bars(hist70 + ["2026-11-30"])
    store.universe = pd.DataFrame({"symbol": old + ["AHEAD"], "company": old + ["Ahead"], "industry": ["X"] * 6,
                                   "status": ["ok"] * 6, "note": [""] * 6})
    ff = FakeFetcher({"https://bhav.test/30112026.csv": bhav_csv("30-Nov-2026", {s: (100.0, 102.0) for s in old}
                                                                 | {"AHEAD": (100.0, 102.0)}),
                      "https://bhav.test/01122026.csv": bhav_csv("01-Dec-2026", {s: (102.0, 103.0) for s in old}
                                                                 | {"AHEAD": (100.0, 101.0)})})
    applied = du.update_prices(store, ff, scfg, pd.Timestamp("2026-12-01"))
    check("missing 30-Nov fetched for the stocks behind, no false corporate actions",
          applied == [pd.Timestamp("2026-11-30"), pd.Timestamp("2026-12-01")] and not store.ca_run
          and pd.Timestamp("2026-11-30") in store.prices["S000"].index and len(store.prices["AHEAD"]) == 72)

# 9. 'AI Handpicked' (n5ai/handpicked.py): gate M, filter H, levels of tabs A / B, repeats, paper trades, JSON
import json  # noqa: E402

from n5ai.common import TF_RULES  # noqa: E402

hdays = pd.bdate_range("2025-06-02", periods=260)
hasof = hdays[-1]


def n500(closes):
    c = np.asarray(closes, dtype=float)
    return {"NIFTY500": pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 0.0}, index=hdays)}


up = np.linspace(20000.0, 24000.0, 260)
g = hp.market_gate(n500(up), hasof)
check("gate M open in an uptrend, with the Nifty 500 close and its 50/200-day averages",
      g["open"] and g["n500_close"] == 24000.0 and abs(g["sma50"] - up[-50:].mean()) < 1e-6
      and abs(g["sma200"] - up[-200:].mean()) < 1e-6 and g["n500_date"] == str(hasof.date()))
g = hp.market_gate(n500(up[::-1]), hasof)
check("gate M closed in a downtrend", not g["open"] and g["n500_close"] == 20000.0)
dip = np.r_[np.full(200, 100.0), np.full(59, 110.0), 105.0]           # above the 200-day, below the 50-day
g = hp.market_gate(n500(dip), hasof)
check("gate M closed when the close is above the 200-day but not above the 50-day average",
      not g["open"] and g["sma200"] < 105.0 < g["sma50"])
check("gate M closed (no numbers) without the Nifty 500 history", not hp.market_gate({}, hasof)["open"])


def stock(last_close, old_high=None):
    c = np.full(260, 90.0)
    h = c.copy()
    h[-100] = 100.0                                                     # 52-week high 100
    if old_high is not None:
        h[-253] = old_high                                              # just outside the 252-session window
    c[-1] = h[-1] = last_close
    return pd.DataFrame({"open": c, "high": h, "low": c, "close": c}, index=hdays)


nh = hp.near_high(stock(95.0, old_high=200.0), hasof)
check("52-week high = highest high of the last 252 sessions (older high ignored)", nh == (95.0, 100.0))
check("filter H: exactly 5% below the 52-week high passes", hp.passes_h(*hp.near_high(stock(95.0), hasof)))
check("filter H: 5.01% below the 52-week high fails", not hp.passes_h(*hp.near_high(stock(94.99), hasof)))
check("filter H: fewer than 200 sessions of history -> not picked", hp.near_high(stock(95.0).iloc[-150:], hasof) is None)

lab, sm, tm, cm, hold = TF_RULES["ST"]
dec = []
for sym, tf, typ, side, c_, at in (("NEARHI", "ST", "Buy", 1, 95.0, 2.5), ("FAR", "ST", "Strong Buy", 1, 94.99, 2.5),
                                   ("SHORTX", "ST", "Short Sell", -1, 95.0, 2.5), ("HOLDX", "ST", "Hold / No fresh trade",
                                                                                   0, 95.0, 2.5),
                                   ("NEARHI", "MT", "Buy", 1, 95.0, 2.5)):
    r = {"symbol": sym, "tf": tf, "type": typ, "side": side, "eligible": True, "close": c_, "atr": at, "conf_buy": 0.21}
    if side > 0:                                                        # exactly as engine.decide sets the levels
        r.update(entry=c_ + cm * at, target=c_ + tm * at, stop=c_ - sm * at)
    elif side < 0:
        r.update(entry=c_ - cm * at, target=c_ - tm * at, stop=c_ + sm * at)
    dec.append(r)
dec = pd.DataFrame(dec)
hprices = {"NEARHI": stock(95.0), "FAR": stock(94.99), "SHORTX": stock(95.0), "HOLDX": stock(95.0)}
huni = pd.DataFrame({"symbol": ["NEARHI", "FAR"], "company": ["Near High Ltd", "Far Ltd"],
                     "industry": ["INFORMATION TECHNOLOGY", "METALS"]})
rows, g = hp.select(dec, hprices, n500(up), hasof, huni)
x = rows.iloc[0] if len(rows) else None
d0 = dec.iloc[0]
check("pool = short-term Strong Buy / Buy calls passing H (short, hold, mid-term and far-from-high left out)",
      g["open"] and list(rows["symbol"]) == ["NEARHI"] and x["sector"] == "Information Technology")
check("tab A levels identical to the main call (entry limit, stop, 3-ATR target)",
      x is not None and x["entry_limit"] == d0["entry"] and x["stop"] == d0["stop"] and x["target_a"] == d0["target"])
check("tab B: same entry limit and stop, target 2 ATR (100.00)", x is not None and x["target_b"] == 100.0
      and abs(x["potential_a_pct"] - 100 * 7.5 / 95) < 1e-9 and abs(x["potential_b_pct"] - 100 * 5 / 95) < 1e-9
      and abs(x["loss_pct"] - 100 * 3.75 / 95) < 1e-9)
rows_closed, gc = hp.select(dec, hprices, n500(up[::-1]), hasof, huni)
check("gate M closed -> no handpicked calls", rows_closed.empty and not gc["open"])

with tempfile.TemporaryDirectory() as tmp:
    trk = tk.Tracker(Path(tmp) / "recommendations.db")
    con = trk.con
    hp.ensure_schema(con)
    d1, d2 = hasof, hasof + pd.offsets.BDay(1)
    a = hp.log_calls(con, rows, d1, g, "live")
    b = hp.log_calls(con, rows, d1, g, "live")
    c2 = hp.log_calls(con, rows, d2, g, "live")
    T = pd.read_sql_query("SELECT * FROM hp_calls ORDER BY rule", con)
    check("one paper trade per tab; same day again = no change; next day while running = repeat (counted once)",
          a == {"A": {"new": 1, "repeat": 0}, "B": {"new": 1, "repeat": 0}}
          and b == {"A": {"new": 0, "repeat": 0}, "B": {"new": 0, "repeat": 0}}
          and c2 == {"A": {"new": 0, "repeat": 1}, "B": {"new": 0, "repeat": 1}} and len(T) == 2
          and list(T["repeat_count"]) == [1, 1] and set(T["last_seen"]) == {str(d2.date())}
          and list(T["target"]) == [x["target_a"], 100.0] and list(T["source"]) == ["live", "live"])
    # price path after the signal: enter 95.5; day 2 high 100.2 (B target 100, A target 102.5 not reached);
    # day 3 low 91.0 (stop 91.25)
    nxt = pd.bdate_range(hasof + pd.offsets.BDay(1), periods=3)
    path = pd.DataFrame({"open": [95.5, 97.0, 95.0], "high": [96.0, 100.2, 95.5], "low": [95.0, 96.5, 91.0],
                         "close": [95.8, 99.0, 92.0]}, index=nxt)
    full = {"NEARHI": pd.concat([stock(95.0), path])}
    hp.evaluate(con, full, None, upto=nxt[1])
    T = pd.read_sql_query("SELECT * FROM hp_calls ORDER BY rule", con).set_index("rule")
    check("tab B hits its closer target (exit 100.00, day 2) while tab A is still open",
          T.at["B", "status"] == "Target hit" and T.at["B", "exit_price"] == 100.0 and T.at["B", "days_held"] == 2
          and abs(T.at["B", "result_pct"] - 100 * (100.0 / 95.5 - 1 - 0.003)) < 1e-9 and T.at["A", "status"] == "Open")
    hp.evaluate(con, full, None)
    T = pd.read_sql_query("SELECT * FROM hp_calls ORDER BY rule", con).set_index("rule")
    check("tab A stopped out at its stop (91.25) on day 3",
          T.at["A", "status"] == "Stop hit" and T.at["A", "exit_price"] == 91.25 and T.at["A", "outcome"] == "Loss")
    e = hp.log_calls(con, rows, nxt[2], g, "live")
    check("after the paper trade has finished the same stock starts a new call",
          e == {"A": {"new": 1, "repeat": 0}, "B": {"new": 1, "repeat": 0}}
          and con.execute("SELECT COUNT(*) FROM hp_calls").fetchone()[0] == 4)
    tracked = {(r_, "NEARHI"): (str(nxt[2].date()), "Pending") for r_ in "AB"}
    p = hp.export(Path(tmp) / "out", nxt[2], con, rows, g, "2026-12-02T12:00:00Z", tracked)
    raw = p.read_bytes()
    j = json.loads(raw)
    keys_ok = (set(j) == {"schema", "kind", "session_date", "generated_utc", "gate", "rules", "today", "live", "rebuilt",
                          "recent", "note"} and set(j["gate"]) >= {"open", "n500_close", "sma50", "sma200", "stale"}
               and set(j["rules"]) == {"A", "B"} and set(j["today"]) == {"A", "B"} and set(j["live"]) == {"A", "B"}
               and set(j["recent"]) == {"A", "B"})
    rl = j["rules"]
    check("handpicked.json: compact ASCII JSON with the expected sections",
          keys_ok and raw.isascii() and raw == json.dumps(j, separators=(",", ":"), ensure_ascii=True).encode()
          and j["session_date"] == str(nxt[2].date()) and "not investment advice" in j["note"])
    check("handpicked.json: rules A (1.5 / 3 ATR) and B (1.5 / 2 ATR), 10 sessions, research history attached",
          (rl["A"]["stop_atr"], rl["A"]["target_atr"], rl["A"]["max_days"]) == (1.5, 3.0, 10)
          and (rl["B"]["stop_atr"], rl["B"]["target_atr"], rl["B"]["max_days"]) == (1.5, 2.0, 10)
          and rl["A"]["history"] == hp.HISTORY["A"] and rl["B"]["history"] == hp.HISTORY["B"]
          and all(hp.HISTORY[t_][k_] is not None for t_ in "AB" for k_ in
                  ("trades", "target_hit_pct", "target_hit_pct_low", "target_hit_pct_high", "avg_stock_target_hit_pct")))
    ta, tb = j["today"]["A"], j["today"]["B"]
    check("handpicked.json: same stocks in both tabs, own target, tracked trade shown",
          len(ta) == len(tb) == 1 and list(ta[0]) == hp.TODAY_FIELDS and ta[0]["symbol"] == tb[0]["symbol"] == "NEARHI"
          and ta[0]["target"] == 102.5 and tb[0]["target"] == 100.0 and ta[0]["entry_limit"] == tb[0]["entry_limit"]
          == 97.5 and ta[0]["stop"] == tb[0]["stop"] == 91.25 and ta[0]["tracked_since"] == str(nxt[2].date()))
    la, lb = j["live"]["A"], j["live"]["B"]
    check("handpicked.json: live success per tab (status totals, rates, by source and month, recent calls)",
          la["calls"] == 2 and la["completed"] == 1 and la["running"] == 1 and la["target_hit_pct"] == 0.0
          and la["made_money_pct"] == 0.0 and lb["target_hit_pct"] == 100.0 and lb["by_status"] == {"Pending": 1,
                                                                                                     "Target hit": 1}
          and lb["by_source"]["live"]["calls"] == 2 and len(lb["by_month"]) >= 1
          and len(j["recent"]["A"]) == 2 and list(j["recent"]["A"][0]) == hp.RECENT_FIELDS)
    check("handpicked.json: recent calls carry each call's own time limit (max_days 10 in both tabs)",
          all(len(j["recent"][t_]) == 2 and all(r_.get("max_days") == 10 for r_ in j["recent"][t_]) for t_ in "AB"))
    check("handpicked.json: tab B rows carry no AI confidence (it is measured for the 3-ATR target only)",
          ta[0]["ai_conf_pct"] == 21.0 and tb[0]["ai_conf_pct"] is None)
    con.execute("UPDATE hp_calls SET source = 'simulated' WHERE signal_date = ?", (str(hasof.date()),))
    con.commit()
    j2 = hp.build(con, nxt[2], rows, g, "2026-12-02T12:00:00Z", tracked)
    check("handpicked.json: seeded (simulated) calls are kept out of 'live' and shown apart in 'rebuilt'",
          j2["live"]["A"]["calls"] == 1 and j2["live"]["A"]["completed"] == 0 and j2["rebuilt"]["A"]["calls"] == 1
          and j2["rebuilt"]["B"]["target_hit_pct"] == 100.0 and "not evidence" in j2["rebuilt"]["A"]["note"]
          and "simulated" not in j2["live"]["A"]["by_source"] and len(j2["recent"]["A"]) == 2)
    trk.close()

# gate M: a missing or carried-forward Nifty 500 bar is flagged 'stale' (the gate itself is unchanged)
real = {"NIFTY500": pd.DataFrame({"open": up - 5, "high": up + 10, "low": up - 10, "close": up, "volume": 1e6},
                                 index=hdays)}
check("gate M: a real Nifty 500 bar of the day is not stale; a placeholder bar or an older bar is",
      hp.market_gate(real, hasof)["stale"] is False and hp.market_gate(n500(up), hasof)["stale"] is True
      and hp.market_gate(real, hasof + pd.offsets.BDay(1))["stale"] is True
      and hp.market_gate(real, hasof + pd.offsets.BDay(1))["open"])

with tempfile.TemporaryDirectory() as tmp:                             # one-time seed from the stored daily calls
    trk = tk.Tracker(Path(tmp) / "recommendations.db")
    con = trk.con
    con.execute("INSERT INTO daily_calls (call_date, symbol, timeframe, call_type, side, conf_buy, close, atr) VALUES "
                "(?, 'NEARHI', 'ST', 'Buy', 1, 0.21, 95.0, 2.5)", (str(hasof.date()),))
    con.commit()
    s1 = hp.backfill(con, hprices, n500(up), huni, None, until=hasof + pd.offsets.BDay(1), start=hdays[0])
    s2 = hp.backfill(con, hprices, n500(up), huni, None, until=hasof + pd.offsets.BDay(1), start=hdays[0])
    T = pd.read_sql_query("SELECT rule, source, entry_limit, target, stop FROM hp_calls ORDER BY rule", con)
    check("seed from daily_calls runs once and marks the rows 'simulated' (same levels)",
          s1["new_calls"] == {"A": 1, "B": 1} and "skipped" in s2 and list(T["source"]) == ["simulated"] * 2
          and list(T["target"]) == [102.5, 100.0] and list(T["stop"]) == [91.25, 91.25])
    # next runs: a session caught up with --asof (only in daily_calls) is filled in before the latest session
    d2_, d3_ = hasof + pd.offsets.BDay(1), hasof + pd.offsets.BDay(2)
    con.execute("INSERT INTO daily_calls (call_date, symbol, timeframe, call_type, side, conf_buy, close, atr) VALUES "
                "(?, 'NEARHI', 'ST', 'Buy', 1, 0.21, 95.0, 2.5)", (str(d2_.date()),))
    con.commit()
    r3 = hp.run_latest(con, dec, hprices, n500(up), huni, None, d3_)
    T = pd.read_sql_query("SELECT * FROM hp_calls ORDER BY rule", con)
    check("latest run: caught-up session filled from daily_calls, today's call = repeat of the running trade",
          r3.get("catchup", {}).get("sessions") == 1 and r3["log"] == {"A": {"new": 0, "repeat": 1},
                                                                       "B": {"new": 0, "repeat": 1}}
          and len(T) == 2 and list(T["repeat_count"]) == [2, 2] and set(T["last_seen"]) == {str(d3_.date())}
          and r3["tracked"][("A", "NEARHI")] == (str(hasof.date()), "Pending")
          and hp._meta_get(con, "last_session") == str(d3_.date()) and r3["pool"] == "decisions")
    # the day's calls are stored -> the pool comes from daily_calls (as in the seed), not the recomputed decisions
    d4_ = hasof + pd.offsets.BDay(3)
    con.execute("INSERT INTO daily_calls (call_date, symbol, timeframe, call_type, side, conf_buy, close, atr) VALUES "
                "(?, 'NEARHI', 'ST', 'Hold / No fresh trade', 0, 0.21, 95.0, 2.5)", (str(d4_.date()),))
    con.commit()
    r4 = hp.run_latest(con, dec, hprices, n500(up), huni, None, d4_)
    check("latest run: stored daily calls of the day are the pool (a Hold there = no handpicked call)",
          r4["pool"] == "daily_calls" and r4["today"].empty and r4["log"] == {"A": {"new": 0, "repeat": 0},
                                                                              "B": {"new": 0, "repeat": 0}})
    trk.close()

with tempfile.TemporaryDirectory() as tmp:                             # a failure part-way leaves no half seed
    trk = tk.Tracker(Path(tmp) / "recommendations.db")
    con = trk.con
    for dd in (hdays[-3], hdays[-2]):
        con.execute("INSERT INTO daily_calls (call_date, symbol, timeframe, call_type, side, conf_buy, close, atr) "
                    "VALUES (?, 'NEARHI', 'ST', 'Buy', 1, 0.21, 95.0, 2.5)", (str(dd.date()),))
    con.commit()
    s3 = stock(95.0)
    s3.loc[hdays[-3]:, ["open", "high", "low", "close"]] = 95.0          # passes H on the seeded days too
    hp3 = {**hprices, "NEARHI": s3}
    real_sfd, seen = hp.select_from_daily, []

    def failing_sfd(con_, date, *a, **k):
        seen.append(date)
        if len(seen) == 2:
            raise RuntimeError("forced failure on the 2nd seeded session")
        return real_sfd(con_, date, *a, **k)

    hp.select_from_daily, real_start, hp.BACKFILL_START = failing_sfd, hp.BACKFILL_START, hdays[0]
    try:
        hp.run_latest(con, dec, hp3, n500(up), huni, None, hasof)
        failed = False
    except RuntimeError:
        failed = True
    finally:
        hp.select_from_daily = real_sfd
    con.rollback()                                                      # as nifty500_daily does
    n_rows = con.execute("SELECT COUNT(*) FROM hp_calls").fetchone()[0]
    check("seed failing part-way: the error reaches the caller and nothing is kept (no rows, no marker)",
          failed and len(seen) == 2 and n_rows == 0 and hp._meta_get(con, "backfill_done") is None
          and hp._meta_get(con, "last_session") is None)
    r5 = hp.run_latest(con, dec, hp3, n500(up), huni, None, hasof)
    hp.BACKFILL_START = real_start
    T5 = pd.read_sql_query("SELECT rule, signal_date, source, repeat_count FROM hp_calls ORDER BY rule", con)
    check("the next run seeds again from scratch: one trade per tab, repeats counted once, no overlaps",
          r5["backfill"]["new_calls"] == {"A": 1, "B": 1} and len(T5) == 2
          and list(T5["source"]) == ["simulated"] * 2 and list(T5["repeat_count"]) == [2, 2])
    trk.close()
print("ALL PASS" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
