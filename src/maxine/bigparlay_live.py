"""Big Parlay, live: today's NHL legs -> legs table -> calibration -> Safest / Mixed parlays -> paper record.

Paper only. Uses the lines the Ladder already pulled (ladder_state: no extra odds credits).
Calibration table: kv "calibration_nhl" if a newer one was stored, else reports/calibration_nhl.csv.
Paper record (big_parlays): the recommended parlay of each style with DEFAULTS, recorded by the first build of
the day (the 2 PM run); later builds and custom settings never change it. Graded with the nightly results.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

import pandas as pd

from maxine import bigparlay, calibration, legs_table, nba_legs

DEFAULTS = {"books": ["draftkings"], "min_payout": 600}


def calibration_table() -> pd.DataFrame:
    t = calibration.load_all()
    if t is None:
        raise RuntimeError("calibration tables missing (maxine/calibration_data/*.csv)")
    return t


def refresh_nba() -> dict:
    """Pull NBA odds (about 2 + 1 per game credits) and store today's NBA legs in the legs table."""
    from maxine.web.appdb import db
    snap = nba_legs.pull()
    lg = nba_legs.legs(json.loads(Path(snap["path"]).read_text()))
    if len(lg):
        with db() as conn:
            legs_table.write(conn, legs_table.from_ladder(lg, "NBA"))
    return {"games": snap["games"], "legs": int(len(lg)), "credits_remaining": snap["credits_remaining"]}


def nba_today() -> pd.DataFrame:
    """Stored NBA legs for games not started yet."""
    from maxine.web.appdb import db
    with db() as conn:
        lg = legs_table.read(conn, ("NBA",))
    if lg.empty:
        return lg
    lg = lg[pd.to_datetime(lg["start_utc"], utc=True) > pd.Timestamp.now(tz="UTC")]
    if len(lg):
        lg.attrs["priced_at"] = lg["as_of"].max()
    return lg.reset_index(drop=True)


def todays_legs(state: dict) -> pd.DataFrame:
    """Every NHL leg at every book for games not started yet, from the Ladder's last pull."""
    from maxine import picks
    path = state.get("alt_path")
    if not path or not Path(path).exists():
        return pd.DataFrame()
    payload = json.loads(Path(path).read_text())
    fx = pd.DataFrame(state["games"])
    if fx.empty:
        return pd.DataFrame()
    fx["start_utc"] = pd.to_datetime(fx["start_utc"], utc=True)
    fx = fx[fx["start_utc"] > pd.Timestamp.now(tz="UTC")]
    if fx.empty:
        return pd.DataFrame()
    lg = picks._ladder_legs(state, payload, fx)
    if lg.empty:
        return lg
    lg["sport"] = "NHL"
    lg.attrs["priced_at"] = payload.get("taken_at")
    return lg


def build(state: dict, books=None, min_payout=None, exclude=None, locks=None, write_legs: bool = False,
          sports=("NHL", "NBA")) -> dict:
    books = tuple(books or DEFAULTS["books"])
    min_payout = int(min_payout or DEFAULTS["min_payout"])
    nhl = todays_legs(state or {})
    priced_at = nhl.attrs.get("priced_at") if len(nhl) else None
    if write_legs and len(nhl):
        from maxine.web.appdb import db
        with db() as conn:
            legs_table.write(conn, legs_table.from_ladder(nhl, "NHL"))
    try:
        nba = nba_today()
    except Exception:  # noqa: BLE001 — no NBA legs is never fatal
        nba = pd.DataFrame()
    nba_at = nba.attrs.get("priced_at") if len(nba) else None
    wanted = set(sports or ("NHL", "NBA"))
    frames = [f for s, f in (("NHL", nhl), ("NBA", nba)) if len(f) and s in wanted]
    sports = [s for s, f in (("NHL", nhl), ("NBA", nba)) if len(f) and s in wanted]
    if not frames:
        return {"styles": {}, "books": list(books), "min_payout": min_payout, "priced_at": priced_at,
                "sports": [], "reason": f"No {' or '.join(sorted(wanted))} games left to price. Built with the 2:00 PM run."}
    lg = pd.concat(frames, ignore_index=True)
    lg = calibration.apply(calibration_table(), lg, bin_col="p_model")
    styles = bigparlay.build_styles(lg, books=books, min_payout=min_payout,
                                    exclude={tuple(x) for x in (exclude or [])},
                                    locks={tuple(x) for x in (locks or [])})
    return {"styles": styles, "books": list(books), "min_payout": min_payout, "priced_at": priced_at,
            "nba_priced_at": nba_at, "sports": sports, "reason": ""}


def record_daily(result: dict) -> int:
    """Store each style's recommended parlay once per day (first build wins)."""
    from maxine.web.appdb import db, utcnow
    day = datetime.now(timezone.utc).astimezone().date().isoformat()
    n = 0
    with db() as conn:
        for style, out in result.get("styles", {}).items():
            rec = next((p for p in out.get("parlays", []) if p.get("recommended")), None)
            if rec is None:
                continue
            cur = conn.execute(
                "INSERT OR IGNORE INTO big_parlays (day, style, size, min_payout, books, p_hit, prices, legs, built_at)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (day, style, rec["size"], result["min_payout"], json.dumps(result["books"]), rec["p_hit"],
                 json.dumps(rec["prices"]), json.dumps(rec["legs"]), utcnow()))
            n += cur.rowcount
    return n


def _team_line(leg: dict) -> tuple[str, float]:
    """'MTL +2.5' / 'Los Angeles Lakers -3.5' / 'BOS to win' -> (team, line)."""
    sel = leg["selection"]
    if sel.endswith(" to win"):
        return sel[: -len(" to win")], 0.0
    team, line = sel.rsplit(" ", 1)
    return team, float(line)


def leg_won(leg: dict, home_score: int, away_score: int) -> bool:
    team, line = _team_line(leg)
    margin = (home_score - away_score) if team == leg["home"] else (away_score - home_score)
    if leg["kind"] == "moneyline":
        return margin > 0
    return margin + line > 0


def grade(con) -> int:
    """Settle recorded parlays whose games are all final in the warehouse (DuckDB connection)."""
    from maxine.web.appdb import db, query, utcnow
    open_ = [dict(r) for r in query("SELECT * FROM big_parlays WHERE result IS NULL")]
    graded = 0
    nba_scores = None
    for row in open_:
        legs = json.loads(row["legs"])
        nhl_ids = sorted({int(l["game_id"]) for l in legs if l.get("sport", "NHL") == "NHL"})
        finals = {}
        if nhl_ids:
            ph = ",".join("?" * len(nhl_ids))
            finals = {("NHL", str(r[0])): (r[1], r[2]) for r in con.execute(
                f"SELECT game_id, home_score, away_score FROM games WHERE game_id IN ({ph}) "
                f"AND home_score IS NOT NULL AND away_score IS NOT NULL", nhl_ids).fetchall()}
        if any(l.get("sport") == "NBA" for l in legs):
            if nba_scores is None:
                nba_scores = nba_legs.scores()
            finals |= {("NBA", k): v for k, v in nba_scores.items()}
        keys = [(l.get("sport", "NHL"), str(l["game_id"])) for l in legs]
        if any(k not in finals for k in keys):
            continue
        res = [leg_won(l, *finals[k]) for l, k in zip(legs, keys)]
        with db() as conn:
            conn.execute("UPDATE big_parlays SET result=?, leg_results=?, graded_at=? WHERE day=? AND style=?",
                         ("W" if all(res) else "L", json.dumps(res), utcnow(), row["day"], row["style"]))
        graded += 1
    return graded


def summary() -> dict:
    from maxine.web.appdb import query
    rows = [dict(r) for r in query("SELECT * FROM big_parlays ORDER BY day DESC, style")]
    for r in rows:
        r["legs"] = json.loads(r["legs"] or "[]")
        r["prices"] = json.loads(r["prices"] or "{}")
        r["leg_results"] = json.loads(r["leg_results"]) if r["leg_results"] else None
    rec = {}
    for style in sorted({r["style"] for r in rows}):
        done = [r for r in rows if r["style"] == style and r["result"]]
        units = 0.0
        for r in done:
            price = bigparlay.american_to_decimal(next(iter(r["prices"].values())))
            units += (price - 1) if r["result"] == "W" else -1
        rec[style] = {"parlays": len(done), "won": sum(r["result"] == "W" for r in done),
                      "expected_won": round(sum(r["p_hit"] for r in done), 2), "units": round(units, 2),
                      "open": sum(1 for r in rows if r["style"] == style and not r["result"])}
    return {"record": rec, "parlays": rows}
