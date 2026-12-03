#!/usr/bin/env python3
"""One-time repair of the price store for November 2026 (a second run does nothing).

What went wrong
  * 2-Nov-2026 (Mon): ICICILIFE was re-added to the Nifty 500 with tracker history up to 2-Nov. That moved the store's
    last session to 2-Nov, so the 2-Nov bhavcopy was never downloaded (only ICICILIFE has a 2-Nov bar) and the job
    logged "calls" for 2-Nov that were computed from that single stock.
  * 3-Nov: apply_bhav compared NSE PREV_CLOSE (= the 2-Nov close) with the store's 30-Oct close and logged false
    'auto' corporate actions (ex-date 2026-11-03): each affected history before 3-Nov was multiplied by
    close(2-Nov) / close(30-Oct) (prices x f, volume and delivery quantity / f).
  * 8-Nov (Sunday, Muhurat trading): never downloaded because update_prices walks Monday-Friday only; on 9-Nov false
    corporate actions (ex-date 2026-11-09) were logged the same way.

What this script does (every decision comes from the official NSE files)
  1. Checks for every stock whether a REAL corporate action happened on 2-, 3-, 8- or 9-Nov: NSE PREV_CLOSE of that
     day differs from the NSE CLOSE of the stock's previous session by more than CA_TOL (same test as apply_bhav).
  2. Undoes every 'auto' row with ex-date 3-Nov / 9-Nov exactly (prices / f, volume and delivery quantity x f, with f
     as it was applied = nse_prev_close / last_close_before), after checking that the store really holds that factor,
     and removes the row from corporate_actions.csv. A real corporate action found in step 1 is applied again with
     its true factor and logged (source 'auto-repair'); deliv_per and turnover_cr do not change under a factor
     (ratio / price x volume), exactly as apply_factor leaves them. A stock whose history is not NSE close x the
     logged factors (before or after the undo) is left untouched and listed for manual review.
  3. Inserts the missing 2-Nov and 8-Nov bars for every stock of the store that is in those bhavcopies (same row
     format as apply_bhav / bhav_row, EQ > BE > BZ as read_bhav), scaled by any later corporate action the store
     already holds; ICICILIFE's existing 2-Nov bar is compared with NSE (kept if equal, replaced if not).
  4. Adds the Nifty 50 / Next 50 / 500 / Midcap 150 / Smallcap 250 bars of 2-Nov and 8-Nov from ind_close_all.
  5. Calls: shows in memory how the repair changes the tracked calls (nothing is rewritten); only with
     --drop-2nov-calls it deletes the 1-stock calls of 2-Nov (daily_calls, recommendations, success_daily).
  6. Checks every repaired close of 30-Oct, 2-, 3-, 6-, 8- and 9-Nov against NSE and stops before writing if one
     does not match. Saves with a backup of every file it changes and writes a before/after report (text + JSON).

NSE files needed (read from data/incoming or data/bhav first, otherwise downloaded from nsearchives.nseindia.com into
data/incoming): sec_bhavdata_full_{30102026,02112026,03112026,06112026,08112026,09112026}.csv and
ind_close_all_{02112026,08112026}.csv.

Usage (from the repository folder; run it while the daily job is NOT running - it takes the same lock file):
  python ci/repair_2026_11.py                     repair data/ and write repair_report.txt / .json
  python ci/repair_2026_11.py --dry-run           everything except writing the data (report marked DRY RUN)
  python ci/repair_2026_11.py --drop-2nov-calls   also delete the 1-stock calls of 2-Nov (also works later, alone)
Options: --data-dir DIR (default data, relative to the repository), --offline (no download), --extra-nse-dir DIR
(read-only NSE files used only for the spot checks, e.g. a later bhavcopy whose PREV_CLOSE gives 27-Nov),
--report FILE (default repair_report.txt in the repository folder).
Exit codes: 0 = repaired / nothing to do, 1 = stopped (nothing written), 2 = the daily job holds the lock.
Research / paper-trading tool - not investment advice.
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import random
import shutil
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from n5ai import data_update as du  # noqa: E402
from n5ai import tracker as tk  # noqa: E402
from n5ai.common import INDEX_NAMES  # noqa: E402

REPAIR_ID = "nov2026"                  # store_meta.json 'repairs' marker of the price repair
CALLS_ID = "nov2026-calls"             # marker of the optional deletion of the 2-Nov calls
REJUDGE_ID = "nov2026-rejudge"         # marker of the optional re-judging of the completed calls the repair changes
TS = pd.Timestamp
D3010, D0211, D0311, D0611, D0811, D0911 = (TS("2026-10-30"), TS("2026-11-02"), TS("2026-11-03"), TS("2026-11-06"),
                                            TS("2026-11-08"), TS("2026-11-09"))
NSE_DAYS = [D3010, D0211, D0311, D0611, D0811, D0911]     # bhavcopies the repair reads
MISSING = [D0211, D0811]                                  # sessions the store never downloaded
SUSPECT_EX = [D0311, D0911]                               # ex-dates of the false 'auto' rows (first session after a gap)
CA_DAYS = [D0211, D0311, D0811, D0911]                    # days checked for a real corporate action
UNIT_DAYS = [D3010, D0311, D0611, D0911]                  # existing bars checked against NSE before anything is inserted
NSE_BHAV_URL = "https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{}.csv"
NSE_INDEX_URL = "https://nsearchives.nseindia.com/content/indices/ind_close_all_{}.csv"
SPOT_SYMBOLS = ["RELIANCE", "TCS", "HDFCBANK", "ICICILIFE", "3MINDIA"]
SPOT_DATES = [D3010, D0211, D0611, D0811, D0911, TS("2026-11-27")]
SPOT_RANDOM, SPOT_SEED = 5, 20261102
BOGUS_CALL_DATE = "2026-11-02"
BOGUS_MAX_SYMBOLS = 10                 # more stocks than this on 2-Nov = a real catch-up run: never delete those
PX, QTY = ["open", "high", "low", "close"], ["volume", "deliv_qty"]
CHECK_TOL = 1e-7                       # relative: "the store holds exactly this factor / this NSE close"
EVAL_KEYS = ["status", "outcome", "entry_date", "entry_price", "exit_date", "exit_price", "result_pct", "days_held",
             "last_date", "last_price", "stock_ret_pct", "mkt_ret_pct", "excess_pct"]
CORE_KEYS = ["status", "outcome", "entry_date", "entry_price", "exit_date", "exit_price", "result_pct", "excess_pct"]
FINAL_STATES = tuple(tk.CLOSED_STATES) + ("Not triggered",)


def log(msg: str):
    print(f"{time.strftime('%H:%M:%S')}  {msg}", flush=True)


def bname(d: pd.Timestamp) -> str:
    return f"sec_bhavdata_full_{d:%d%m%Y}.csv"


def iname(d: pd.Timestamp) -> str:
    return f"ind_close_all_{d:%d%m%Y}.csv"


class DataLock:
    """The lock file of nifty500_daily.py (data/.run.lock): the repair never runs while the daily job writes."""

    def __init__(self, path: Path):
        self.path, self.fh = path, None

    def __enter__(self):
        self.fh = open(self.path, "a+")
        try:
            if os.name == "nt":
                import msvcrt
                self.fh.seek(0)
                msvcrt.locking(self.fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.fh.close()
            raise SystemExit(2)
        return self

    def __exit__(self, *exc):
        try:
            if os.name == "nt":
                import msvcrt
                self.fh.seek(0)
                msvcrt.locking(self.fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.fh, fcntl.LOCK_UN)
        finally:
            self.fh.close()


# ------------------------------------------------------------------------------------------------------------------
# NSE files
# ------------------------------------------------------------------------------------------------------------------
def validate_index_for(d: pd.Timestamp):
    def _v(raw: bytes):
        if "NIFTY50" not in du.read_ind_close(raw):
            raise ValueError("Nifty 50 not in the file")
        x = pd.read_csv(io.BytesIO(raw), dtype=str)
        col = [c for c in x.columns if "date" in c.lower()]
        if col:
            dd = pd.to_datetime(x[col[0]].str.strip(), format="%d-%m-%Y", errors="coerce").dropna()
            if len(dd) and dd.mode().iloc[0] != d:
                raise ValueError(f"file is for {dd.mode().iloc[0].date()}, not {d.date()}")
    return _v


def nse_file(store: du.PriceStore, fetcher, fname: str, url: str, validate) -> tuple[bytes, str]:
    """data/incoming or data/bhav first, then NSE (saved to data/incoming under its NSE name). Stops if unusable."""
    raw, src = store._cached(fname), "local"
    if raw is None:
        if fetcher is None:
            raise SystemExit(f"STOP: {fname} is not in {store.incoming} and --offline was given - nothing written")
        st, raw = fetcher.get(url)
        if st != "ok":
            raise SystemExit(f"STOP: {fname} could not be downloaded from NSE ({st}); put the NSE file into "
                             f"{store.incoming} and run again - nothing written")
        src = "downloaded"
    try:
        validate(raw)
    except Exception as e:
        raise SystemExit(f"STOP: {fname} ({src}) is not usable: {e} - nothing written")
    if src == "downloaded":
        (store.incoming / fname).write_bytes(raw)
    return raw, src


def extra_bhav(store: du.PriceStore, extra: Path | None, d: pd.Timestamp) -> pd.DataFrame | None:
    """A bhavcopy for the spot checks only (local files, never downloaded)."""
    raw = store._cached(bname(d))
    if raw is None and extra is not None:
        for p in (extra / bname(d), extra / (bname(d) + ".gz")):
            if p.exists():
                raw = gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
                break
    if raw is None:
        return None
    try:
        du.validate_bhav_for(d)(raw)
        return du.read_bhav(raw)
    except Exception:
        return None


# ------------------------------------------------------------------------------------------------------------------
# price repair
# ------------------------------------------------------------------------------------------------------------------
def exact_factor(r) -> float:
    """The factor really applied: apply_bhav multiplies by nse_prev_close / last_close_before and logs round(f, 8)."""
    try:
        p, lc = float(r["nse_prev_close"]), float(r["last_close_before"])
        if np.isfinite(p) and np.isfinite(lc) and p > 0 and lc > 0:
            return p / lc
    except (TypeError, ValueError, KeyError):
        pass
    return float(r["factor"])


def scale_after(rows: list[tuple[pd.Timestamp, float]], d: pd.Timestamp) -> float:
    """Product of the factors (ex, f) with ex-date after d = how the store scales a bar of day d."""
    return float(np.prod([f for ex, f in rows if ex > d])) if rows else 1.0


def multiply(df: pd.DataFrame, mask, f: float):
    """apply_factor on the rows in mask (prices x f, volume and delivery quantity / f)."""
    df.loc[mask, PX] = df.loc[mask, PX] * f
    df.loc[mask, QTY] = df.loc[mask, QTY] / f


def divide(df: pd.DataFrame, mask, f: float):
    """Exact inverse of multiply()."""
    df.loc[mask, PX] = df.loc[mask, PX] / f
    df.loc[mask, QTY] = df.loc[mask, QTY] * f


def one_bar(r: pd.Series, d: pd.Timestamp, like: pd.DatetimeIndex) -> pd.DataFrame:
    idx = pd.DatetimeIndex([d], name=like.name)
    if getattr(like, "unit", None):
        idx = idx.as_unit(like.unit)
    return pd.DataFrame([du.bhav_row(r)], columns=du.PRICE_COLS, index=idx)


def nse_close(nse: dict, d: pd.Timestamp, sym: str, col: str = "CLOSE_PRICE") -> float:
    b = nse.get(d)
    if b is None or sym not in b.index:
        return float("nan")
    v = float(b.at[sym, col])
    return v if np.isfinite(v) and v > 0 else float("nan")


def repair_stock(sym: str, df0: pd.DataFrame, sus: pd.DataFrame, other: list, nse: dict) -> dict:
    """sus = this stock's suspect rows (auto, ex 3-Nov / 9-Nov); other = its remaining CA rows as (ex, exact factor).
    Returns {'df': repaired frame or None (left as it is), 'ca': rows to log, 'info': description}."""
    info = {"symbol": sym, "undone": [], "inserted": [], "existing": [], "real": [], "skipped": [], "verify": []}
    df = df0.copy()
    sus_f = [(TS(r["ex_date"]), exact_factor(r)) for _, r in sus.iterrows()]
    # 1. the store must really hold the logged factors (checked on the last bar before each ex-date vs NSE)
    for ex, _f in sus_f:
        before = df.index[df.index < ex]
        if not len(before):
            info["manual"] = f"no bar before {ex.date()}"
            return {"df": None, "ca": [], "info": info}
        q = before.max()
        raw = nse_close(nse, q, sym)
        if not np.isfinite(raw):
            info["manual"] = f"no NSE close for {q.date()} to check the {ex.date()} factor"
            return {"df": None, "ca": [], "info": info}
        expect = scale_after(sus_f, q) * scale_after(other, q)
        got = float(df.at[q, "close"]) / raw
        if abs(got / expect - 1) > CHECK_TOL:
            info["manual"] = (f"store close {q.date()} = NSE x {got:.8f}, expected x {expect:.8f}: the history does "
                              f"not hold the logged factor(s)")
            return {"df": None, "ca": [], "info": info}
    # 2. undo the logged factors exactly
    for ex, f in sus_f:
        divide(df, df.index < ex, f)
        info["undone"].append({"ex_date": str(ex.date()), "factor": f})
    # 2b. units check: every existing bar of an NSE day must now be NSE close x the corporate actions the store keeps.
    #     A history in other units (e.g. adjusted by its source without a row in corporate_actions.csv) is left as it
    #     is for manual review - inserting raw NSE bars into it would mix units.
    for q in UNIT_DAYS:
        raw = nse_close(nse, q, sym)
        if q in df.index and np.isfinite(raw):
            got, expect = float(df.at[q, "close"]) / raw, scale_after(other, q)
            if abs(got / expect - 1) > CHECK_TOL:
                info["manual"] = (f"store close {q.date()} = NSE x {got:.8f} after the undo, expected x {expect:.8f}: "
                                  f"history not in NSE units x logged factors")
                return {"df": None, "ca": [], "info": info}
    # 3. missing sessions (bhav_row, scaled like the neighbouring bars by the corporate actions kept in the store)
    for d in MISSING:
        b = nse[d]
        span = f"store history {df.index.min().date()}..{df.index.max().date()}"
        if sym not in b.index or not (np.isfinite(b.at[sym, "CLOSE_PRICE"]) and b.at[sym, "CLOSE_PRICE"] > 0):
            info["skipped"].append({"date": str(d.date()), "why": f"not in the NSE bhavcopy ({span})"})
            continue
        if not (df.index.min() < d < df.index.max()):         # only fill gaps; never extend a history
            info["skipped"].append({"date": str(d.date()), "why": f"outside the stock's history ({span})"})
            continue
        new = one_bar(b.loc[sym], d, df.index)
        g = scale_after(other, d)
        if g != 1.0:
            multiply(new, np.ones(1, dtype=bool), g)
        if d in df.index:                                   # ICICILIFE 2-Nov (re-added from the tracker history)
            old = df.loc[[d]]
            num = ["open", "high", "low", "close", "volume", "deliv_qty", "trades", "deliv_per", "turnover_cr"]
            a, n = old[num].to_numpy(float)[0], new[num].to_numpy(float)[0]
            same = bool(np.all(np.isclose(a, n, rtol=1e-9, atol=1e-9, equal_nan=True))
                        and str(old["series"].iloc[0]) == str(new["series"].iloc[0]))
            rec = {"date": str(d.date()), "matches_nse": same,
                   "store": dict(zip(num, map(float, a))), "nse": dict(zip(num, map(float, n)))}
            if not same:
                df = pd.concat([df.drop(index=d), new]).sort_index()
                rec["action"] = "replaced by the NSE bar"
            else:
                rec["action"] = "kept (equal to NSE)"
            info["existing"].append(rec)
            continue
        df = pd.concat([df, new]).sort_index()
        info["inserted"].append(str(d.date()))
    # 4. real corporate actions on 2-, 3-, 8-, 9-Nov (NSE PREV_CLOSE vs NSE close of the previous traded session)
    real = []
    for e in CA_DAYS:
        p = nse_close(nse, e, sym, "PREV_CLOSE")
        if not np.isfinite(p) or e not in df.index:
            continue
        prev = df.index[df.index < e]
        if not len(prev):
            continue
        q = prev.max()
        c = nse_close(nse, q, sym)
        src = f"NSE close {q.date()}"
        if not np.isfinite(c):                            # previous session has no NSE file here: use the store bar
            c = float(df.at[q, "close"]) / scale_after(other, q)
            src = f"store close {q.date()} / later factors"
        if c > 0 and abs(p / c - 1) > du.CA_TOL:
            real.append((e, p / c, p, c, src))
    ca_rows = []
    for e, f, p, c, src in real:
        multiply(df, df.index < e, f)
        ca_rows.append({"symbol": sym, "ex_date": str(e.date()), "factor": round(f, 8), "last_close_before": c,
                        "nse_prev_close": p, "source": "auto-repair"})
        info["real"].append({"ex_date": str(e.date()), "factor": f, "nse_prev_close": p, "prev_close": c,
                             "prev_close_from": src})
    # 5. every repaired close of the NSE days must equal NSE close x later factors
    final = other + [(e, f) for e, f, *_ in real]
    for d in NSE_DAYS:
        c = nse_close(nse, d, sym)
        if d in df.index and np.isfinite(c):
            info["verify"].append(float(df.at[d, "close"]) / (c * scale_after(final, d)) - 1)
    if not (df.index.is_monotonic_increasing and df.index.is_unique):
        raise RuntimeError(f"{sym}: index not sorted / unique after the repair")
    return {"df": df, "ca": ca_rows, "info": info}


# ------------------------------------------------------------------------------------------------------------------
# calls (read-only analysis + optional deletion of the 2-Nov calls)
# ------------------------------------------------------------------------------------------------------------------
def eval_all(recs: pd.DataFrame, prices: dict, universe: pd.DataFrame, ca: pd.DataFrame | None) -> dict:
    """Tracker.evaluate() for EVERY call (also completed ones), same code path; nothing is written."""
    ca = ca if ca is not None and len(ca) else pd.DataFrame(columns=["symbol", "ex_date", "factor"])
    if len(ca):
        ca = ca.assign(ex_date=pd.to_datetime(ca["ex_date"]))
    closes = None
    if (recs["kind"] == "AVOID").any():
        ok = set(universe["symbol"])
        closes = pd.DataFrame({s: d["close"] for s, d in prices.items() if s in ok and len(d)}).sort_index()
    out = {}
    for _, r in recs.iterrows():
        df = prices.get(r["symbol"])
        if df is None or df.empty:
            continue
        sd = pd.Timestamp(r["signal_date"])
        cf = float(np.prod(ca.loc[(ca["symbol"] == r["symbol"]) & (ca["ex_date"] > sd), "factor"].astype(float)))
        out[int(r["rec_id"])] = (tk._eval_avoid(r, df, closes, sd, cf) if r["kind"] == "AVOID"
                                 else tk._eval_trade(r, df, sd, cf))
    return out


def _same(a, b) -> bool:
    """Equal for the purpose of a call result. Prices: 1e-6 relative; percentages: 0.0001 points. (The logged factors
    are rounded to 8 decimals, so a call evaluated with a factor differs from the exact history by ~1e-8.)"""
    na = a is None or (isinstance(a, float) and not np.isfinite(a))
    nb = b is None or (isinstance(b, float) and not np.isfinite(b))
    if na or nb:
        return na and nb
    if isinstance(a, (int, float, np.floating, np.integer)) and isinstance(b, (int, float, np.floating, np.integer)):
        return bool(np.isclose(float(a), float(b), rtol=1e-6, atol=1e-4))
    return str(a) == str(b)


def _val(row, k):
    v = row.get(k) if isinstance(row, dict) else row[k]
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return None
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v


def apply_updates(T: pd.DataFrame, upd: dict, ids) -> pd.DataFrame:
    T = T.copy().set_index("rec_id")
    for rid in ids:
        u = upd.get(rid)
        if u:
            for k, v in u.items():
                if k not in T.columns:
                    continue
                if v is None and T[k].dtype != object:
                    v = np.nan
                T.at[rid, k] = v
    return T.reset_index()


COUNT_KEYS = ("calls", "closed", "running", "not_triggered", "mature")
RATE_KEYS = ("success_rate", "success_rate_mature", "target_hit_rate", "avg_result_pct", "avg_excess_pct")


def headline(T: pd.DataFrame) -> dict:
    """tracker.summarize() headline (what nifty500_daily.py --status prints), as plain numbers."""
    hd = tk.summarize(T)["headline"]
    if not hd:
        return {}

    def pick(h):
        return ({k: int(h[k]) for k in COUNT_KEYS if k in h}
                | {k: (float(h[k]) if h.get(k) is not None and np.isfinite(h[k]) else None)
                   for k in RATE_KEYS if k in h})
    return pick(hd) | {kind: pick(hd.get(kind, {})) for kind in ("buy", "avoid", "short")}


def calls_analysis(db: Path, prices_b: dict, ca_b: pd.DataFrame, prices_a: dict, ca_a: pd.DataFrame,
                   universe: pd.DataFrame, sus_rows: pd.DataFrame, drop: bool) -> dict:
    con = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        recs = pd.read_sql_query("SELECT * FROM recommendations", con)
        bog = bogus_calls(con)
    finally:
        con.close()
    out = {"bogus": bog}
    if recs.empty:
        return out
    bogus_ids = set(int(x) for x in bog.get("recommendations_rec_ids", []))
    ub = eval_all(recs, prices_b, universe, ca_b)
    ua = eval_all(recs, prices_a, universe, ca_a)
    rows = {int(r["rec_id"]): r for _, r in recs.iterrows()}
    running = [i for i, r in rows.items() if r["status"] in tk.OPEN_STATES]
    final = [i for i, r in rows.items() if r["status"] in FINAL_STATES]
    # sanity: re-evaluating on the damaged data must give what is stored (buy/short exactly; an avoid call can differ
    # a little because the 'average stock' is taken over today's universe, which changes when stocks join or leave)
    repro = {}
    for i in final + running:
        if ub.get(i):
            ok = all(_same(_val(ub[i], k), _val(rows[i], k)) for k in CORE_KEYS if k in ub[i])
            kk = "avoid" if rows[i]["kind"] == "AVOID" else "trade"
            repro.setdefault(kk, [0, 0])[0 if ok else 1] += 1
    repro_bad = [i for i in final if ub.get(i) and rows[i]["kind"] != "AVOID"
                 and not all(_same(_val(ub[i], k), _val(rows[i], k)) for k in CORE_KEYS if k in ub[i])]
    av_bad = [i for i in final + running if ub.get(i) and rows[i]["kind"] == "AVOID"
              and not all(_same(_val(ub[i], k), _val(rows[i], k)) for k in CORE_KEYS if k in ub[i])]
    av_d = [abs(float(ub[i]["excess_pct"]) - float(rows[i]["excess_pct"])) for i in av_bad
            if ub[i].get("excess_pct") is not None and pd.notna(rows[i]["excess_pct"])]
    av_info = {"n": len(av_bad), "max_abs_delta_excess_pts": max(av_d, default=None),
               "status_flips": sum(1 for i in av_bad if ub[i].get("status", rows[i]["status"]) != rows[i]["status"]),
               "running": sum(1 for i in av_bad if rows[i]["status"] in tk.OPEN_STATES),
               "last_exit_date": max((str(rows[i]["exit_date"]) for i in av_bad if pd.notna(rows[i]["exit_date"])),
                                     default=None)}

    def changed(i):
        a, b = ua.get(i) or {}, ub.get(i) or {}
        return any(not _same(_val(a, k) if k in a else None, _val(b, k) if k in b else None) for k in CORE_KEYS)

    def status_changed(i):
        a, b = ua.get(i) or {}, ub.get(i) or {}
        return a.get("status") != b.get("status") or a.get("outcome") != b.get("outcome")

    def line(i):
        r, a = rows[i], ua.get(i) or {}
        lv = (f" limit {r['entry_limit']:.2f} target {r['target']:.2f} stop {r['stop']:.2f}"
              if r["kind"] != "AVOID" and pd.notna(r["entry_limit"]) else "")
        res = (lambda u, k: "-" if u.get(k) is None or (isinstance(u.get(k), float) and not np.isfinite(u.get(k)))
               else f"{u.get(k):+.2f}%")
        key = "excess_pct" if r["kind"] == "AVOID" else "result_pct"
        return {"rec_id": i, "signal_date": r["signal_date"], "symbol": r["symbol"], "timeframe": r["timeframe"],
                "kind": r["kind"], "call_type": r["call_type"], "levels": lv.strip(),
                "stored_status": r["status"], "stored_result": res(dict(r), key),
                "stored_entry": r["entry_date"], "stored_exit": r["exit_date"],
                "repaired_status": a.get("status", r["status"]), "repaired_result": res(a, key),
                "repaired_entry": a.get("entry_date"), "repaired_exit": a.get("exit_date")}

    run_chg = [i for i in running if i not in bogus_ids and changed(i)]
    fin_chg = [i for i in final if i not in bogus_ids and changed(i)]
    fin_chg.sort(key=lambda i: (not status_changed(i), rows[i]["signal_date"], i))     # status changes first
    # calls that evaluate() checked with a false factor in cf: signal before a false ex-date of the stock and still
    # running on/after that ex-date (completed earlier = their result was fixed before the damage)
    first_ex = {}
    for _, x in sus_rows.iterrows():
        first_ex.setdefault(x["symbol"], []).append(x["ex_date"])
    scaled = {"running": 0, "completed_after_false_ex_date": 0, "completed_before": 0}
    scaled_kind = {"trade": 0, "avoid": 0}
    for i, r in rows.items():
        exs = sorted(e for e in first_ex.get(r["symbol"], []) if e > r["signal_date"])
        if i in bogus_ids or not exs:
            continue
        if r["status"] in tk.OPEN_STATES:
            k = "running"
        else:
            done_on = r["exit_date"] or (r["entry_date"] if r["status"] == "Not triggered" else None) or r["last_date"]
            k = "completed_after_false_ex_date" if done_on and str(done_on) >= exs[0] else "completed_before"
        scaled[k] += 1
        if k != "completed_before":
            scaled_kind["avoid" if r["kind"] == "AVOID" else "trade"] += 1
    T0 = recs.copy()
    keep = T0[~T0["rec_id"].isin(bogus_ids)] if drop else T0
    # B: what the next daily evaluate() does - every Pending/Open call recomputed (on the repaired data)
    scen_b = apply_updates(keep, ua, [i for i in running if i in set(keep["rec_id"])])
    # C: as B, plus the completed calls the repair changes (all others keep their stored result)
    T1 = T0[~T0["rec_id"].isin(bogus_ids)]
    scen_c = apply_updates(T1, ua, [i for i in running if i not in bogus_ids] + fin_chg)
    out.update({
        "n_calls": len(recs), "n_running": len(running), "n_final": len(final),
        "reproduced_from_damaged_data": {k: {"same": v[0], "different": v[1]} for k, v in repro.items()},
        "not_reproduced_trade_calls": [line(i) for i in repro_bad][:50],
        "not_reproduced_avoid": av_info,
        "final_status_changed": sum(1 for i in fin_chg if status_changed(i)),
        "levels_scaled_by_false_factor": scaled | scaled_kind,
        "running_changed": [line(i) for i in run_chg],
        "final_changed": [line(i) for i in fin_chg],
        "headline_stored": headline(T0),
        "headline_after_next_evaluate": headline(scen_b),
        "headline_if_all_reevaluated": headline(scen_c),
        # internal (not in the report): what evaluate() computes on the repaired data for the completed calls the
        # repair changes - written by --rejudge-completed exactly as Tracker.evaluate() writes a running call
        "_rejudge": {i: ua[i] for i in fin_chg if ua.get(i)},
    })
    return out


def rejudge_completed(db: Path, upd: dict) -> dict:
    """Write the repaired-data evaluation of the completed calls the repair changes (Tracker.evaluate's own update).
    Only rows that are still completed are touched; entry limit, target, stop and every logged field stay as they are."""
    if not upd:
        return {"rejudged": 0}
    con = sqlite3.connect(db)
    n, by = 0, {}
    try:
        with con:                                   # one transaction
            for rid, u in upd.items():
                u = {k: (v.item() if isinstance(v, (np.floating, np.integer)) else v) for k, v in u.items()}
                u["updated_at"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
                cols = ", ".join(f"{k} = ?" for k in u)
                c = con.execute(f"UPDATE recommendations SET {cols} WHERE rec_id = ? AND status NOT IN ('Pending', 'Open')",
                                (*u.values(), int(rid)))
                n += c.rowcount
                by[u.get("status")] = by.get(u.get("status"), 0) + c.rowcount
    finally:
        con.close()
    return {"rejudged": n, "new_status": by}


def bogus_calls(con: sqlite3.Connection) -> dict:
    """The 2-Nov calls computed from the single stock that had a 2-Nov bar."""
    dc = pd.read_sql_query("SELECT * FROM daily_calls WHERE call_date = ?", con, params=(BOGUS_CALL_DATE,))
    syms = sorted(dc["symbol"].unique()) if len(dc) else []
    out = {"date": BOGUS_CALL_DATE, "daily_calls": len(dc), "symbols": syms}
    if not len(dc):
        out["state"] = "no calls stored for 2-Nov (already removed)"
        return out
    if len(syms) > BOGUS_MAX_SYMBOLS:
        out["state"] = (f"{len(syms)} stocks have 2-Nov calls - that is a real catch-up run, not the 1-stock run; "
                        "nothing will be deleted")
        out["protected"] = True
        return out
    q = ",".join("?" * len(syms))
    recs = pd.read_sql_query(f"SELECT * FROM recommendations WHERE signal_date = ? AND symbol IN ({q})", con,
                             params=(BOGUS_CALL_DATE, *syms))
    sd = pd.read_sql_query("SELECT * FROM success_daily WHERE as_of_date = ?", con, params=(BOGUS_CALL_DATE,))
    runs = pd.read_sql_query("SELECT run_id, started, data_date, status, message FROM runs WHERE data_date = ?", con,
                             params=(BOGUS_CALL_DATE,))
    folded = []
    for _, r in recs.iterrows():                  # later calls of the same stock / timeframe / kind counted as repeats
        later = pd.read_sql_query("SELECT call_date, call_type FROM daily_calls WHERE symbol = ? AND timeframe = ? "
                                  "AND call_date > ? AND call_date <= ? ORDER BY call_date", con,
                                  params=(r["symbol"], r["timeframe"], BOGUS_CALL_DATE, r["last_seen"] or ""))
        dates = [x["call_date"] for _, x in later.iterrows() if tk.call_kind(x["call_type"]) == r["kind"]]
        folded.append({"rec_id": int(r["rec_id"]), "symbol": r["symbol"], "timeframe": r["timeframe"],
                       "kind": r["kind"], "status": r["status"], "repeat_count": int(r["repeat_count"]),
                       "last_seen": r["last_seen"], "repeat_dates_seen": dates})
    out.update({"state": "present", "recommendations": len(recs),
                "recommendations_rec_ids": [int(x) for x in recs["rec_id"]],
                "success_daily": len(sd), "runs": runs.to_dict("records"), "folded_repeats": folded,
                "rows": {"daily_calls": dc.to_dict("records"), "recommendations": recs.to_dict("records"),
                         "success_daily": sd.to_dict("records")}})
    return out


def delete_bogus_calls(db: Path, bog: dict) -> dict:
    if bog.get("state") != "present" or bog.get("protected"):
        return {"deleted": False, "why": bog.get("state")}
    con = sqlite3.connect(db)
    try:
        with con:                                   # one transaction
            syms = bog["symbols"]
            q = ",".join("?" * len(syms))
            n1 = con.execute(f"DELETE FROM daily_calls WHERE call_date = ? AND symbol IN ({q})",
                             (BOGUS_CALL_DATE, *syms)).rowcount
            ids = bog["recommendations_rec_ids"]
            n2 = con.execute(f"DELETE FROM recommendations WHERE rec_id IN ({','.join('?' * len(ids))})",
                             ids).rowcount if ids else 0
            n3 = con.execute("DELETE FROM success_daily WHERE as_of_date = ?", (BOGUS_CALL_DATE,)).rowcount
    finally:
        con.close()
    return {"deleted": True, "daily_calls": n1, "recommendations": n2, "success_daily": n3,
            "runs": "kept (audit log of what ran)"}


# ------------------------------------------------------------------------------------------------------------------
# report
# ------------------------------------------------------------------------------------------------------------------
def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if np.isfinite(f) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o.date()) if o == o.normalize() else str(o)
    if o is pd.NA or o is pd.NaT:
        return None
    return o


def pct(v):
    return "-" if v is None else f"{100 * v:.1f}%"


def hd_line(h: dict) -> str:
    if not h:
        return "no calls"
    b, a = h.get("buy", {}), h.get("avoid", {})
    avg = b.get("avg_result_pct")
    return (f"calls {h['calls']} | completed {h['closed']} | running {h['running']} | not triggered "
            f"{h['not_triggered']} | SUCCESS {pct(h['success_rate'])} (finished groups {pct(h['success_rate_mature'])}"
            f" of {h['mature']}) | buy: made money {pct(b.get('success_rate'))}, target hit "
            f"{pct(b.get('target_hit_rate'))}, avg {'-' if avg is None else f'{avg:+.2f}%'} ({b.get('closed')}) | "
            f"avoid: correct {pct(a.get('success_rate'))} of {a.get('closed')}")


def write_report(path: Path, rep: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    rep = _clean(rep)
    json.dump(rep, open(path.with_suffix(".json"), "w", encoding="utf-8"), indent=1, default=str)
    L = []
    w = L.append
    mode = rep["mode"]
    w(f"NIFTY 500 AI - REPAIR OF NOVEMBER 2026 DATA ({REPAIR_ID})   {mode}")
    w(f"run {rep['run_utc']} UTC | data folder {rep['data_dir']} | script ci/repair_2026_11.py")
    if rep.get("calls_only"):
        w("price repair was applied earlier (" + str(rep.get("applied_before")) + "); this run only handled the 2-Nov calls")
    w("")
    if "nse_files" in rep:
        w("NSE FILES USED")
        for f in rep["nse_files"]:
            w(f"  {f['file']:<34} {f['source']:<10} {f['info']}")
        w("")
    if "ca" in rep:
        c = rep["ca"]
        w("1. CORPORATE-ACTION ROWS (corporate_actions.csv)")
        w(f"  before: {c['rows_before']} rows - suspect 'auto' rows: ex 2026-11-03 {c['suspect_0311']}, ex 2026-11-09 "
          f"{c['suspect_0911']}; other rows {c['other_rows']}")
        ft = rep.get("ca_false_test") or {}
        if ft:
            mx = ft.get("max_abs_dev")
            w(f"  test per row: |NSE PREV_CLOSE(ex) / NSE close of the missing session (2-Nov for ex 3-Nov, 8-Nov for ex "
              f"9-Nov) - 1|: max {'-' if mx is None else f'{mx:.2e}'} over {ft['with_nse_values']} of {ft['rows']} rows; "
              f"beyond CA_TOL: {len(ft['beyond_tol'])}; no NSE values: {len(ft['no_nse_values'])}")
        w(f"  removed as FALSE (PREV_CLOSE(ex) = NSE close of the missing session within CA_TOL {du.CA_TOL}): "
          f"{c['removed_0311']} (ex 3-Nov) + {c['removed_0911']} (ex 9-Nov) = {c['removed']}")
        w(f"  kept as REAL corporate action (true factor re-applied and logged, source auto-repair): {c['kept_real']}")
        w(f"  real corporate actions ON the missing session (2-Nov / 8-Nov) that were hidden in the false row of the next "
          f"session: {c.get('moved_real', 0)} (false row removed, real factor logged on its true ex-date)")
        w(f"  real corporate actions on 2-/3-/8-/9-Nov that had no row at all: {c['added_real']}")
        w(f"  left untouched for manual review (history does not hold the logged factor / NSE data missing): "
          f"{c['manual']}")
        w(f"  after: {c['rows_after']} rows")
        for x in c["real_list"]:
            if x.get("false_factor"):
                miss = {"2026-11-03": "2026-11-02", "2026-11-09": "2026-11-08"}.get(x["ex_date"], "?")
                tail = (f" - replaces the logged factor {x['false_factor']:.6f} (its false part "
                        f"{x['false_factor'] / x['factor']:.6f} = the move of the missed {miss} session is removed)")
            elif x.get("hidden_in"):
                h = x["hidden_in"]
                tail = (f" - was hidden in the false row ex {h['ex_date']} (factor {h['factor']:.6f}), which is removed;"
                        f" now logged on its true ex-date")
            else:
                tail = " - there was no row (the daily job's test did not see it)"
            w(f"    REAL {x['symbol']} ex {x['ex_date']} factor {x['factor']:.6f} (NSE prev close {x['nse_prev_close']}"
              f" vs {x['prev_close']} = {x['prev_close_from']}){tail}")
        for x in c["manual_list"]:
            w(f"    MANUAL {x['symbol']}: {x['why']}")
        w(f"  undo check: on the last bar before each ex-date the store held NSE close x logged factor(s) for every "
          f"repaired stock (max deviation {c['undo_check_max']:.2e})")
        w("")
    if "sessions" in rep:
        s = rep["sessions"]
        w("2. MISSING SESSIONS INSERTED (prices.pkl)")
        for d in ("2026-11-02", "2026-11-08"):
            x = s[d]
            w(f"  {d}: inserted for {x['inserted']} stocks | already present {x['existing']} | not inserted "
              f"{x['not_inserted']} | series {x['series']}")
            for e in x["existing_list"]:
                w(f"    {e['symbol']} existing bar {e['action']}: store close {e['store']['close']} vs NSE "
                  f"{e['nse']['close']}, volume {e['store']['volume']:.0f} vs {e['nse']['volume']:.0f}")
            if x["not_inserted_list"]:
                w("    not inserted: " + "; ".join(f"{k} ({v})" for k, v in x["not_inserted_list"].items()))
        if s.get("weekend_sessions_before"):
            w("  the history already holds Saturday/Sunday sessions (stocks): " + ", ".join(
                f"{d} ({n})" for d, n in s["weekend_sessions_before"].items()) + " - so the Sunday 8-Nov Muhurat bar "
              "is stored like those")
        w(f"  stocks repaired {s['stocks_changed']} of {s['stocks_in_store']} in the store; "
          f"bars before {s['bars_before']} -> after {s['bars_after']}")
        w(f"  turnover_cr = close x volume / 1e7 and deliv_per = 100 x deliv_qty / volume (rtol 1e-6): mismatching "
          f"bars before {s['derived_bad_before']} -> after {s['derived_bad_after']}")
        w("")
    if "bench" in rep:
        w("3. INDEX ROWS ADDED (bench.pkl, format of update_indices: open, high, low, close, volume)")
        for b in rep["bench"]["rows"]:
            w(f"  {b['date']} {b['key']:<12} {b['open']:>10.2f} {b['high']:>10.2f} {b['low']:>10.2f} "
              f"{b['close']:>10.2f} {b['volume']:>14.0f}  {b['action']}")
        w(f"  rows written: {rep['bench']['written']}")
        w("")
    if "verify" in rep:
        v = rep["verify"]
        w("4. CHECK OF EVERY REPAIRED CLOSE AGAINST NSE (30-Oct, 2-, 3-, 6-, 8-, 9-Nov; store close = NSE close x "
          "later corporate actions)")
        w(f"  {v['checks']} closes checked, max relative deviation {v['max_rel']:.2e}, above {CHECK_TOL:g}: "
          f"{v['bad']}")
        w("")
    if "spot" in rep:
        w("5. SPOT CHECKS (store close before / after the repair vs the raw NSE close)")
        w(f"  {'symbol':<12}{'date':<12}{'before':>12}{'after':>12}{'NSE close':>12}{'x later CA':>11}  result")
        for r in rep["spot"]:
            f = (lambda v: "-" if v is None else f"{v:.2f}")
            w(f"  {r['symbol']:<12}{r['date']:<12}{f(r['before']):>12}{f(r['after']):>12}{f(r['nse']):>12}"
              f"{r['later_factor']:>11.4f}  {r['result']}")
        w(f"  random stocks (seed {SPOT_SEED}): {', '.join(rep['spot_random'])}")
        if rep.get("spot_note"):
            w("  " + rep["spot_note"])
        w("")
    if "calls" in rep:
        c = rep["calls"]
        w("6. CALLS (recommendations.db)")
        w("  How the tracker uses corporate_actions.csv: evaluate() reads symbol / ex_date / factor and multiplies a "
          "call's stored entry")
        w("  limit, target and stop (BUY/SHORT) or signal close (AVOID) by the product of the factors with ex_date AFTER"
          " the signal")
        w("  date, then replays the bars after the signal date from scratch; entry/exit prices are stored divided by "
          "that factor.")
        w("  It only re-checks calls with status Pending or Open: completed calls (Target hit, Stop hit, Time exit, "
          "Correct, Wrong)")
        w("  and Not triggered are never evaluated again. The stored levels are never changed (also not by this "
          "script).")
        lv = c.get("levels_scaled_by_false_factor", {})
        if lv:
            w(f"  Calls evaluated with a false factor in their levels (signal before a false ex-date of the stock, still "
              f"running on that date): {lv['trade'] + lv['avoid']}")
            w(f"  ({lv['trade']} buy/short, {lv['avoid']} avoid): {lv['running']} still running, "
              f"{lv['completed_after_false_ex_date']} completed afterwards; {lv['completed_before']} other calls of "
              f"those stocks had completed before the damage.")
        rp = c.get("reproduced_from_damaged_data") or {}
        if rp:
            tr, av = rp.get("trade", {}), rp.get("avoid", {})
            w(f"  Check of this analysis: re-evaluating the stored calls on the damaged data gives the stored result for "
              f"{tr.get('same', 0)} of {tr.get('same', 0) + tr.get('different', 0)} buy/short calls and "
              f"{av.get('same', 0)} of {av.get('same', 0) + av.get('different', 0)} avoid calls")
            na = c.get("not_reproduced_avoid") or {}
            if na.get("n"):
                mx = na.get("max_abs_delta_excess_pts")
                w(f"  The {na['n']} other avoid calls ({na['running']} running) were completed by {na['last_exit_date']}, "
                  f"before the damage; their excess return differs by at most {'-' if mx is None else f'{mx:.3f}'} "
                  f"points and")
                w(f"  status flips: {na['status_flips']} - the set of stocks behind the 'average stock' has changed a "
                  "little since then; not related to this repair.")
            w("  The comparisons below are damaged vs repaired data, both evaluated now in the same way, so they show "
              "only the effect of the repair.")
        b = c["bogus"]
        w("")
        w(f"  a) 1-stock calls of 2-Nov: {b.get('state')}")
        if b.get("state") == "present":
            w(f"     daily_calls {b['daily_calls']} rows ({', '.join(b['symbols'])}), recommendations "
              f"{b['recommendations']} (rec_id {b['recommendations_rec_ids']}), success_daily {b['success_daily']} row,"
              f" runs {len(b['runs'])} rows (run_id {[r['run_id'] for r in b['runs']]})")
            for f in b["folded_repeats"]:
                w(f"     rec {f['rec_id']} {f['symbol']} {f['timeframe']} {f['kind']} status {f['status']}: later "
                  f"calls counted as its repeats: {f['repeat_count']} (seen {', '.join(f['repeat_dates_seen']) or '-'})")
        d = rep.get("calls_deleted") or {}
        if d.get("deleted"):
            act = "DELETED " + json.dumps({k: v for k, v in d.items() if k != "deleted"})
        elif d:
            act = "nothing deleted: " + str(d.get("why"))
        else:
            act = "none (run with --drop-2nov-calls to delete them)"
        w("     action in this run: " + act)
        if "running_changed" in c:
            w("")
            w(f"  b) Running calls (Pending/Open) whose result changes with the repaired data: {len(c['running_changed'])}"
              " - corrected automatically by the next daily run")
            w("     (evaluate() re-computes them from scratch; the false rows are gone, so the factor is 1 again).")
            for x in c["running_changed"][:25]:
                w(f"     {x['rec_id']:>5} {x['signal_date']} {x['symbol']:<12}{x['timeframe']} {x['kind']:<6}"
                  f"{x['stored_status']:<14}{x['stored_result']:>9} -> {x['repaired_status']:<14}"
                  f"{x['repaired_result']:>9}")
            if len(c["running_changed"]) > 25:
                w(f"     ... {len(c['running_changed']) - 25} more in the JSON report")
            w("")
            w(f"  c) Completed calls whose result changes with the repaired data: {len(c['final_changed'])} (status or "
              f"outcome changes: {c.get('final_status_changed')}) - NOT re-evaluated by the tracker")
            for x in c["final_changed"][:60]:
                w(f"     {x['rec_id']:>5} {x['signal_date']} {x['symbol']:<12}{x['timeframe']} {x['kind']:<6}"
                  f"{x['stored_status']:<14}{x['stored_result']:>9} entry {x['stored_entry'] or '-'} -> "
                  f"{x['repaired_status']:<14}{x['repaired_result']:>9} entry {x['repaired_entry'] or '-'}")
            if len(c["final_changed"]) > 60:
                w(f"     ... {len(c['final_changed']) - 60} more in the JSON report")
            w("")
            w("  d) Success rate (all calls, as nifty500_daily.py --status counts them)")
            w("     A stored now                       : " + hd_line(c["headline_stored"]))
            w("     B after the next daily evaluate()  : " + hd_line(c["headline_after_next_evaluate"]))
            w("     C B + the completed calls of c)    : " + hd_line(c["headline_if_all_reevaluated"]))
            w("       B = running calls recomputed on the repaired data" + (", 2-Nov 1-stock calls deleted"
                                                                             if rep.get("drop_flag") else
                                                                             ", 2-Nov 1-stock calls still in"))
            w("       C = without the 2-Nov 1-stock calls; calls for 2-Nov / 8-Nov themselves were never computed")
        w("")
        w("  What to do")
        for t in rep.get("advice", []):
            w("   - " + t)
        w("")
    if "files" in rep:
        w("7. FILES")
        for k, v in rep["files"].items():
            w(f"  {k}: {v}")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


ADVICE = [
    "Running calls: nothing to do - the next daily run re-evaluates every Pending/Open call with the repaired prices "
    "and the cleaned corporate_actions.csv (the stored entry/target/stop stay as they were logged).",
    "1-stock calls of 2-Nov (computed when only ICICILIFE had a 2-Nov bar: percentile ranks 1.0, market average = the "
    "stock itself, so the 2-week AVOID became 'Wrong' with an excess of exactly 0): delete them with "
    "--drop-2nov-calls (daily_calls, recommendations, success_daily of 2-Nov; the runs rows stay as audit log). Side "
    "effect: later ICICILIFE avoid calls that were counted as repeats of these 3 rows disappear with them (listed "
    "above); the next time ICICILIFE is flagged a new call starts.",
    "Completed calls computed on damaged data (list c): the tracker never re-checks them. Leave them and add a note, "
    "or - as a separate, deliberate step - set exactly these rec_ids back to status 'Pending' and clear only the "
    "evaluation fields (outcome, note, entry/exit date+price, result_pct, days_held, last_date/price, stock/mkt/excess"
    "_pct) so the next run recomputes them; entry_limit/target/stop must not be touched. Line d) shows the effect. "
    "Caveat: a call that becomes Open again can overlap a newer call of the same stock / timeframe / kind that was "
    "logged as a new recommendation after the first one had closed.",
    "success_daily rows of 3-Nov..27-Nov are snapshots made with the damaged data: keep them as history; the next run "
    "adds a correct row. The 2-Nov Excel / APEX files were published at the time and are not changed by this script.",
    "Calls for 2-Nov and 8-Nov themselves were never published. They could be added with "
    "'nifty500_daily.py --no-download --asof 2026-11-02 --no-report' (and 2026-11-08), but they would be "
    "after-the-fact calls and repeats would fold into later calls - not recommended.",
    "Code follow-up (not part of this repair): update_prices only walks Monday-Friday, so the next Sunday/Saturday "
    "session (Muhurat, budget day) is missed the same way; and a day on which hundreds of stocks show a "
    "'corporate action' at once should stop the run as a data gap instead of adjusting the history.",
    "Live data: the GitHub job restores data/ from the newest state_*.tar.gz of the release 'state' and saves a new "
    "one only when a run publishes (changed=yes). Repair that data once, while no daily run is active: restore it, "
    "run this script (with --drop-2nov-calls if wanted), then save it as a new, newer state asset (ci/state.py save) "
    "- or put the script as a one-off step between 'Restore the saved data' and 'Daily run' and make sure the save "
    "step runs. The marker in store_meta.json makes a second run harmless. data/incoming/, data/repair_nov2026_backup_*"
    "/ and repair_report.* are not covered by .gitignore - do not commit them (the NSE files may stay in data/incoming;"
    " the daily job only reads dates it still needs).",
]


# ------------------------------------------------------------------------------------------------------------------
def resolve(p: str) -> Path:
    x = Path(p).expanduser()
    return x if x.is_absolute() else ROOT / x


def derived_bad(prices: dict, syms) -> int:
    n = 0
    for s in syms:
        x = prices.get(s)
        if x is None or not len(x):
            continue
        t = (x["close"] * x["volume"] / 1e7).astype(float)
        tc = pd.to_numeric(x["turnover_cr"], errors="coerce").astype(float)
        dp = (100 * x["deliv_qty"] / x["volume"].replace(0, np.nan)).astype(float)
        dc = pd.to_numeric(x["deliv_per"], errors="coerce").astype(float)
        n += int((~np.isclose(t, tc, rtol=1e-6, equal_nan=True)).sum())
        n += int((~np.isclose(dp, dc, rtol=1e-6, equal_nan=True)).sum())
    return n


def backup_files(data: Path, names: list[str]) -> Path:
    bdir = data / f"repair_{REPAIR_ID}_backup_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}"
    bdir.mkdir(parents=True)
    for n in names:
        if (data / n).exists():
            shutil.copy2(data / n, bdir / n)
    return bdir


def restore_files(data: Path, bdir: Path, names: list[str]):
    for n in names:
        if (bdir / n).exists():
            shutil.copy2(bdir / n, data / n)
        elif (data / n).exists() and n == "corporate_actions.csv":
            (data / n).unlink()


def calls_only(args, data: Path, store: du.PriceStore, rep: dict) -> int:
    """The price repair ran earlier without --drop-2nov-calls: delete the 1-stock calls of 2-Nov now."""
    db = data / "recommendations.db"
    con = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        bog = bogus_calls(con)
    finally:
        con.close()
    rep.update(calls_only=True, applied_before=store.meta.get(f"repair_{REPAIR_ID}", {}).get("applied_utc"),
               calls={"bogus": bog}, advice=ADVICE[1:2])
    if args.dry_run:
        rep["calls_deleted"] = {}
        write_report(Path(args.report), rep)
        log(f"DRY RUN - nothing written; report {args.report}")
        return 0
    bdir = backup_files(data, ["recommendations.db", "store_meta.json"])
    try:
        rep["calls_deleted"] = delete_bogus_calls(db, bog)
        store.meta["repairs"] = list(store.meta.get("repairs", [])) + [CALLS_ID]
        json.dump(store.meta, open(store.p_meta, "w"), indent=1, default=str)
    except BaseException:
        restore_files(data, bdir, ["recommendations.db", "store_meta.json"])
        raise
    rep["files"] = {"backup": str(bdir)}
    write_report(Path(args.report), rep)
    log(f"2-Nov calls: {rep['calls_deleted']}; report {args.report}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data", help="data folder (relative paths are relative to the repository)")
    ap.add_argument("--dry-run", action="store_true", help="do everything except writing the data")
    ap.add_argument("--drop-2nov-calls", action="store_true", help="delete the 1-stock calls of 2-Nov-2026")
    ap.add_argument("--rejudge-completed", action="store_true",
                    help="write the repaired-data result of the completed calls whose result the repair changes")
    ap.add_argument("--offline", action="store_true", help="never download; the NSE files must be in data/incoming")
    ap.add_argument("--extra-nse-dir", help="read-only folder with more NSE bhavcopies, used only for the spot checks")
    ap.add_argument("--report", default=str(ROOT / "repair_report.txt"))
    args = ap.parse_args()
    data = resolve(args.data_dir)
    if not (data / "prices.pkl").exists():
        log(f"STOP: {data / 'prices.pkl'} not found")
        return 1
    sentinel = data / f"repair_{REPAIR_ID}.inprogress"
    if sentinel.exists():
        log(f"STOP: an earlier repair run did not finish ({sentinel.read_text().strip()}). Restore the files from that "
            f"backup folder, delete {sentinel.name} and run again.")
        return 1
    try:
        lock = DataLock(data / ".run.lock").__enter__()
    except SystemExit:
        log("STOP: the daily job is running (data/.run.lock) - run the repair when it has finished")
        return 2
    try:
        return run(args, data, sentinel)
    except SystemExit as e:
        if isinstance(e.code, str):
            log(e.code)
            return 1
        raise
    finally:
        lock.__exit__(None, None, None)


def run(args, data: Path, sentinel: Path) -> int:
    t0 = time.time()
    store = du.PriceStore(data).load()
    done = list(store.meta.get("repairs", []))
    rep = {"mode": "DRY RUN (nothing written)" if args.dry_run else "APPLIED",
           "run_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "data_dir": str(data),
           "drop_flag": bool(args.drop_2nov_calls)}
    if REPAIR_ID in done:
        if args.drop_2nov_calls and CALLS_ID not in done:
            return calls_only(args, data, store, rep)
        log(f"nothing to do: store_meta.json 'repairs' already contains '{REPAIR_ID}' "
            f"(applied {store.meta.get(f'repair_{REPAIR_ID}', {}).get('applied_utc')}); no file changed")
        return 0
    # ---- NSE files ----------------------------------------------------------------------------------------------
    fetcher = None if args.offline else du.Fetcher(timeout=30, retries=3)
    nse, raw_idx, files = {}, {}, []
    for d in NSE_DAYS:
        raw, src = nse_file(store, fetcher, bname(d), NSE_BHAV_URL.format(f"{d:%d%m%Y}"), du.validate_bhav_for(d))
        nse[d] = du.read_bhav(raw)
        files.append({"file": bname(d), "source": src, "info": f"{len(nse[d])} EQ/BE/BZ rows, session {d.date()}"})
    for d in MISSING:
        raw, src = nse_file(store, fetcher, iname(d), NSE_INDEX_URL.format(f"{d:%d%m%Y}"), validate_index_for(d))
        raw_idx[d] = du.read_ind_close(raw)
        files.append({"file": iname(d), "source": src, "info": f"indices {sorted(raw_idx[d])}"})
    rep["nse_files"] = files
    log("NSE files ready: " + ", ".join(f"{f['file']} ({f['source']})" for f in files))
    # ---- corporate-action rows ----------------------------------------------------------------------------------
    ca_cols = ["symbol", "ex_date", "factor", "last_close_before", "nse_prev_close", "source"]
    ca = pd.read_csv(store.p_ca) if store.p_ca.exists() else pd.DataFrame(columns=ca_cols)
    for c in ca_cols:
        if c not in ca.columns:
            ca[c] = np.nan
    ca["ex_date"] = ca["ex_date"].astype(str).str.strip().str[:10]
    is_sus = (ca["source"].astype(str).str.strip() == "auto") & ca["ex_date"].isin([str(x.date()) for x in SUSPECT_EX])
    sus_all, oth_all = ca[is_sus], ca[~is_sus]
    log(f"corporate_actions.csv: {len(ca)} rows, suspect: {int(is_sus.sum())}")
    # ---- per stock ----------------------------------------------------------------------------------------------
    before = dict(store.prices)                 # the old frames are never modified (repair_stock works on copies)
    new_ca, infos, manual, remove_idx = [], {}, [], []
    for sym in sorted(store.prices):
        df0 = store.prices[sym]
        sus = sus_all[sus_all["symbol"] == sym]
        oth = [(TS(r["ex_date"]), exact_factor(r)) for _, r in oth_all[oth_all["symbol"] == sym].iterrows()]
        if df0 is None or not len(df0):
            continue
        res = repair_stock(sym, df0, sus, oth, nse)
        infos[sym] = res["info"]
        if res["df"] is None:
            manual.append({"symbol": sym, "why": res["info"].get("manual")})
            continue
        changed = bool(len(sus) or res["info"]["inserted"] or res["ca"]
                       or any(e["action"].startswith("replaced") for e in res["info"]["existing"]))
        if changed:
            store.prices[sym] = res["df"]
        remove_idx += list(sus.index)
        new_ca += res["ca"]
    # suspect rows of symbols without price history: removed only if NSE says the factor was false
    for i, r in sus_all[~sus_all["symbol"].isin(list(infos))].iterrows():
        sym, ex = r["symbol"], TS(r["ex_date"])
        p, c = nse_close(nse, ex, sym, "PREV_CLOSE"), nse_close(nse, D0211 if ex == D0311 else D0811, sym)
        if np.isfinite(p) and np.isfinite(c) and abs(p / c - 1) <= du.CA_TOL:
            remove_idx.append(i)
        else:
            manual.append({"symbol": sym, "why": f"row ex {ex.date()} for a stock without price history - kept"})
    kept_rows = ca.drop(index=remove_idx)
    ca_after = (pd.concat([kept_rows, pd.DataFrame(new_ca, columns=ca_cols)], ignore_index=True) if new_ca
                else kept_rows.reset_index(drop=True))
    removed = sus_all.loc[remove_idx]
    real_list = []
    nxt = {"2026-11-02": "2026-11-03", "2026-11-08": "2026-11-09"}   # missing session -> first session after it
    for x in new_ca:
        fr = sus_all[(sus_all["symbol"] == x["symbol"]) & (sus_all["ex_date"] == x["ex_date"])]
        hid = sus_all[(sus_all["symbol"] == x["symbol"]) & (sus_all["ex_date"] == nxt.get(x["ex_date"], ""))]
        inf = next(r for r in infos[x["symbol"]]["real"] if r["ex_date"] == x["ex_date"])
        real_list.append({**inf, "symbol": x["symbol"], "false_factor": float(fr["factor"].iloc[0]) if len(fr) else None,
                          "hidden_in": ({"ex_date": nxt[x["ex_date"]], "factor": float(hid["factor"].iloc[0])}
                                        if len(hid) else None)})
    kept = {(x["symbol"], x["ex_date"]) for x in real_list if x["false_factor"]}
    false_rows = removed[np.array([(s, e) not in kept for s, e in zip(removed["symbol"], removed["ex_date"])],
                                  dtype=bool)]
    verify = [v for i in infos.values() for v in i["verify"]]
    # the test of the task, row by row: false = NSE PREV_CLOSE(ex) equals the NSE close of the missing session
    ftest = []
    for _, r in sus_all.iterrows():
        ex = TS(r["ex_date"])
        miss = D0211 if ex == D0311 else D0811
        p, c = nse_close(nse, ex, r["symbol"], "PREV_CLOSE"), nse_close(nse, miss, r["symbol"])
        ftest.append({"symbol": r["symbol"], "ex_date": r["ex_date"], "nse_prev_close_ex": p,
                      "nse_close_missing": c, "dev": (p / c - 1) if np.isfinite(p) and np.isfinite(c) else None})
    fdev = [abs(x["dev"]) for x in ftest if x["dev"] is not None]
    rep["ca_false_test"] = {"rows": len(ftest), "with_nse_values": len(fdev), "max_abs_dev": max(fdev, default=None),
                            "beyond_tol": [x for x in ftest if x["dev"] is not None and abs(x["dev"]) > du.CA_TOL],
                            "no_nse_values": [x for x in ftest if x["dev"] is None]}
    rep["ca"] = {"rows_before": len(ca), "suspect_0311": int((sus_all["ex_date"] == "2026-11-03").sum()),
                 "suspect_0911": int((sus_all["ex_date"] == "2026-11-09").sum()), "other_rows": len(oth_all),
                 "removed": len(false_rows), "removed_0311": int((false_rows["ex_date"] == "2026-11-03").sum()),
                 "removed_0911": int((false_rows["ex_date"] == "2026-11-09").sum()),
                 "kept_real": len(kept), "moved_real": sum(1 for x in real_list if x["hidden_in"]),
                 "added_real": sum(1 for x in real_list if not x["false_factor"] and not x["hidden_in"]),
                 "manual": len(manual),
                 "rows_after": len(ca_after), "real_list": real_list, "manual_list": manual,
                 "removed_rows": false_rows.to_dict("records")}
    # ---- index rows -------------------------------------------------------------------------------------------------
    bench_rows = []
    for d in MISSING:
        vals = raw_idx[d]
        for key in INDEX_NAMES:
            b = store.bench.get(key)
            if b is None or key not in vals:
                bench_rows.append({"date": str(d.date()), "key": key, "open": np.nan, "high": np.nan, "low": np.nan,
                                   "close": np.nan, "volume": np.nan,
                                   "action": "SKIPPED: " + ("index not in bench.pkl" if b is None else "not in file")})
                continue
            had = d in b.index
            idx = pd.DatetimeIndex([d], name=b.index.name)
            if getattr(b.index, "unit", None):
                idx = idx.as_unit(b.index.unit)
            row = pd.DataFrame([[float(v) for v in vals[key]]], columns=["open", "high", "low", "close", "volume"],
                               index=idx)[list(b.columns)]
            store.bench[key] = pd.concat([b.drop(index=d) if had else b, row]).sort_index()
            o, h, lo, c, v = vals[key]
            bench_rows.append({"date": str(d.date()), "key": key, "open": o, "high": h, "low": lo, "close": c,
                               "volume": v, "action": "replaced" if had else "added"})
    rep["bench"] = {"rows": bench_rows, "written": sum(1 for b in bench_rows if not b["action"].startswith("SKIP"))}
    # ---- checks -------------------------------------------------------------------------------------------------
    bad = [v for v in verify if abs(v) > CHECK_TOL]
    rep["verify"] = {"checks": len(verify), "max_rel": max((abs(v) for v in verify), default=0.0), "bad": len(bad)}
    changed_syms = [s for s in infos if store.prices[s] is not before[s]]
    sess = {}
    for d in MISSING:
        k = str(d.date())
        ins = [s for s, i in infos.items() if k in i["inserted"]]
        ex = [dict(e, symbol=s) for s, i in infos.items() for e in i["existing"] if e["date"] == k]
        noti = {s: x["why"] for s, i in infos.items() for x in i["skipped"] if x["date"] == k}
        for s in store.prices:
            if s not in infos:
                noti[s] = "no price history in the store"
        noti.update({m["symbol"]: "manual review: " + str(m["why"]) for m in manual})
        ser = pd.Series([str(store.prices[s].at[d, "series"]) for s in ins + [e["symbol"] for e in ex]]).value_counts()
        sess[k] = {"inserted": len(ins), "existing": len(ex), "existing_list": ex, "not_inserted": len(noti),
                   "not_inserted_list": noti, "series": ser.to_dict()}
    wk: dict = {}                               # Saturday/Sunday sessions the history already holds (Muhurat, budget)
    for x in before.values():
        for d in x.index[x.index.dayofweek >= 5]:
            wk[str(d.date())] = wk.get(str(d.date()), 0) + 1
    sess["weekend_sessions_before"] = {d: n for d, n in sorted(wk.items()) if n >= 0.05 * len(before)}
    sess.update(stocks_changed=len(changed_syms), stocks_in_store=len(store.prices),
                bars_before=sum(len(x) for x in before.values()), bars_after=sum(len(x) for x in store.prices.values()),
                derived_bad_before=derived_bad(before, changed_syms),
                derived_bad_after=derived_bad(store.prices, changed_syms))
    rep["sessions"] = sess
    # undo check: before the undo, close(q) / NSE close(q) equalled the logged factors (checked inside repair_stock)
    rep["ca"]["undo_check_max"] = undo_check(before, infos, sus_all, oth_all, nse)
    du.refresh_universe_stats(store)
    # ---- spot checks --------------------------------------------------------------------------------------------
    extra = resolve(args.extra_nse_dir) if args.extra_nse_dir else None
    rep["spot"], rep["spot_random"], rep["spot_note"] = spot_checks(store, before, nse, extra, ca_after)
    # ---- calls --------------------------------------------------------------------------------------------------
    db = data / "recommendations.db"
    if db.exists():
        log("re-evaluating all calls in memory (damaged vs repaired data) ...")
        rep["calls"] = calls_analysis(db, before, ca, store.prices, ca_after, store.universe, sus_all,
                                      args.drop_2nov_calls)
    rep["advice"] = ADVICE
    rep["seconds"] = round(time.time() - t0, 1)
    if bad:
        rep["mode"] = "STOPPED - repaired closes do not match NSE (nothing written)"
        write_report(Path(args.report), rep)
        log(f"STOP: {len(bad)} repaired closes differ from NSE by more than {CHECK_TOL:g}; nothing written; "
            f"see {args.report}")
        return 1
    if args.dry_run:
        rep["calls_deleted"] = {}
        rep["files"] = {"written": "none (dry run)"}
        write_report(Path(args.report), rep)
        log(f"DRY RUN - nothing written; report {args.report}")
        return 0
    # ---- write (backup first; any error restores the backup) --------------------------------------------------
    names = ["prices.pkl", "bench.pkl", "universe.csv", "store_meta.json", "corporate_actions.csv"]
    if (args.drop_2nov_calls or args.rejudge_completed) and db.exists():
        names.append("recommendations.db")
    rejudge = rep.get("calls", {}).pop("_rejudge", {})
    bdir = backup_files(data, names)
    sentinel.write_text(f"started {rep['run_utc']} UTC, backup {bdir}\n")
    try:
        tmp = store.p_ca.with_suffix(".csv.tmp")
        ca_after[list(ca.columns)].to_csv(tmp, index=False)
        os.replace(tmp, store.p_ca)
        rep["calls_deleted"] = {}
        marks = [REPAIR_ID]
        if args.drop_2nov_calls and db.exists():
            rep["calls_deleted"] = delete_bogus_calls(db, rep["calls"]["bogus"])
            if rep["calls_deleted"].get("deleted") or rep["calls"]["bogus"].get("daily_calls") == 0:
                marks.append(CALLS_ID)
        rep["calls_rejudged"] = {}
        if args.rejudge_completed and db.exists():
            rep["calls_rejudged"] = rejudge_completed(db, rejudge)
            marks.append(REJUDGE_ID)
            log(f"completed calls re-judged on the repaired data: {rep['calls_rejudged']}")
        store.meta["repairs"] = done + marks
        store.meta[f"repair_{REPAIR_ID}"] = {
            "applied_utc": rep["run_utc"], "ca_rows_removed": rep["ca"]["removed"], "ca_real": len(real_list),
            "bars_inserted": {k: sess[k]["inserted"] for k in ("2026-11-02", "2026-11-08")},
            "bench_rows": rep["bench"]["written"], "calls_deleted": rep["calls_deleted"], "backup": bdir.name}
        store.save(full=True)
    except BaseException:
        restore_files(data, bdir, names)
        sentinel.unlink(missing_ok=True)
        log(f"ERROR while writing - all files restored from {bdir}")
        raise
    sentinel.unlink(missing_ok=True)
    rep["files"] = {"written": ", ".join(names), "backup of the previous files": str(bdir),
                    "also kept by PriceStore.save": "prices.pkl.bak, bench.pkl.bak",
                    "marker": f"store_meta.json repairs = {store.meta['repairs']}"}
    write_report(Path(args.report), rep)
    log(f"DONE in {time.time() - t0:.0f}s - report {args.report}")
    return 0


def undo_check(before: dict, infos: dict, sus_all: pd.DataFrame, oth_all: pd.DataFrame, nse: dict) -> float:
    """Max |store close / (NSE close x logged factors) - 1| on the last bar before each false ex-date, before the undo."""
    worst = 0.0
    for sym, inf in infos.items():
        if not inf["undone"]:
            continue
        sus = sus_all[sus_all["symbol"] == sym]
        sus_f = [(TS(r["ex_date"]), exact_factor(r)) for _, r in sus.iterrows()]
        oth = [(TS(r["ex_date"]), exact_factor(r)) for _, r in oth_all[oth_all["symbol"] == sym].iterrows()]
        df = before[sym]
        for ex, _f in sus_f:
            q = df.index[df.index < ex].max()
            raw = nse_close(nse, q, sym)
            worst = max(worst, abs(float(df.at[q, "close"]) / (raw * scale_after(sus_f, q) * scale_after(oth, q)) - 1))
    return worst


def spot_checks(store, before: dict, nse: dict, extra: Path | None, ca_after: pd.DataFrame):
    """Store close before / after vs the raw NSE close (x later corporate actions) for the named + 5 random stocks."""
    ref = dict(nse)
    notes = []
    for d in SPOT_DATES:
        if d not in ref:
            b = extra_bhav(store, extra, d)
            if b is not None:
                ref[d] = ("close", b)
                continue
            for k in range(1, 8):                       # PREV_CLOSE of the next session = close of d (if no CA then)
                nb = extra_bhav(store, extra, d + pd.Timedelta(days=k))
                if nb is not None:
                    ref[d] = ("prev", nb, d + pd.Timedelta(days=k))
                    notes.append(f"NSE close of {d.date()} = PREV_CLOSE of the {(d + pd.Timedelta(days=k)).date()} "
                                 f"bhavcopy (local file; no {d.date()} file was downloaded)")
                    break
            else:
                notes.append(f"no NSE file for {d.date()}: only before/after shown")
    full = [s for s, x in store.prices.items() if len(x) and all(d in x.index for d in SPOT_DATES)]
    rnd = random.Random(SPOT_SEED).sample(sorted(set(full) - set(SPOT_SYMBOLS)), SPOT_RANDOM)
    ca = ca_after.assign(ex=pd.to_datetime(ca_after["ex_date"])) if len(ca_after) else None
    out = []
    for sym in [s for s in SPOT_SYMBOLS if s in store.prices] + rnd:
        fac = ([(r["ex"], exact_factor(r)) for _, r in ca[ca["symbol"] == sym].iterrows()] if ca is not None else [])
        for d in SPOT_DATES:
            b0, a0 = before.get(sym), store.prices.get(sym)
            bv = float(b0.at[d, "close"]) if b0 is not None and d in b0.index else None
            av = float(a0.at[d, "close"]) if a0 is not None and d in a0.index else None
            r = ref.get(d)
            nv = None
            if isinstance(r, pd.DataFrame):
                nv = nse_close(nse, d, sym)
            elif isinstance(r, tuple) and sym in r[1].index:
                nv = float(r[1].at[sym, "CLOSE_PRICE" if r[0] == "close" else "PREV_CLOSE"])
            nv = None if nv is None or not np.isfinite(nv) else nv
            g = scale_after(fac, d)
            if av is None:
                res = "no bar"
            elif nv is None:
                res = "no NSE value" + (" (unchanged)" if bv is not None and abs(av / bv - 1) < 1e-12 else "")
            else:
                dev = av / (nv * g) - 1
                res = ("= NSE" if g == 1 else "= NSE x later CA") if abs(dev) <= CHECK_TOL else f"DIFF {dev:+.2e}"
            out.append({"symbol": sym, "date": str(d.date()), "before": bv, "after": av, "nse": nv,
                        "later_factor": g, "result": res})
    return out, rnd, "; ".join(notes)


if __name__ == "__main__":
    sys.exit(main())
