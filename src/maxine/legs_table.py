"""The legs table: every potential leg per game from every sport, in one shape.

Writers: the NHL run (from ladder.legs), the NBA run (nba-model), the price refresh (prices + as_of only).
A model run replaces that sport's rows for the games it priced; replaced rows move to legs_history.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

import pandas as pd

COLUMNS = ["sport", "game_id", "home", "away", "start_utc", "kind", "selection", "side", "line", "book",
           "price", "p_model", "p_market", "p_use", "model_version", "as_of"]

DDL = """
CREATE TABLE IF NOT EXISTS legs (
  sport TEXT NOT NULL, game_id TEXT NOT NULL, home TEXT, away TEXT, start_utc TEXT,
  kind TEXT NOT NULL, selection TEXT NOT NULL, side TEXT, line REAL, book TEXT NOT NULL,
  price REAL, p_model REAL, p_market REAL, p_use REAL, model_version TEXT, as_of TEXT,
  PRIMARY KEY (sport, game_id, selection, book)
);
CREATE TABLE IF NOT EXISTS legs_history AS SELECT *, '' AS replaced_at FROM legs WHERE 0;
"""


def ensure(con: sqlite3.Connection) -> None:
    con.executescript(DDL)


def from_ladder(df: pd.DataFrame, sport: str = "NHL", model_version: str = "") -> pd.DataFrame:
    """Maxine's ladder.legs() output -> legs-table rows."""
    if df is None or df.empty:
        return pd.DataFrame(columns=COLUMNS)
    out = df.copy()
    out["sport"] = sport
    out["game_id"] = out["game_id"].astype(str)
    out["start_utc"] = out["start_utc"].astype(str)
    out["model_version"] = model_version
    out["as_of"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for c in COLUMNS:
        if c not in out:
            out[c] = None
    return out[COLUMNS]


def write(con: sqlite3.Connection, rows: pd.DataFrame) -> int:
    """Replace this sport's rows for the games in `rows`; archive what is replaced."""
    ensure(con)
    if rows.empty:
        return 0
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    keys = list({(s, g) for s, g in zip(rows["sport"], rows["game_id"])})
    with con:
        for s, g in keys:
            con.execute("INSERT INTO legs_history SELECT *, ? FROM legs WHERE sport=? AND game_id=?", (now, s, g))
            con.execute("DELETE FROM legs WHERE sport=? AND game_id=?", (s, g))
        rows[COLUMNS].to_sql("legs", con, if_exists="append", index=False)
    return len(rows)


def update_prices(con: sqlite3.Connection, prices: pd.DataFrame) -> int:
    """prices: sport, game_id, selection, book, price. Touches only price and as_of."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with con:
        cur = con.executemany("UPDATE legs SET price=?, as_of=? WHERE sport=? AND game_id=? AND selection=? AND book=?",
                              [(float(r.price), now, r.sport, str(r.game_id), r.selection, r.book)
                               for r in prices.itertuples()])
    return cur.rowcount


def read(con: sqlite3.Connection, sports=("NHL", "NBA")) -> pd.DataFrame:
    ensure(con)
    q = f"SELECT * FROM legs WHERE sport IN ({','.join('?' * len(sports))})"
    return pd.read_sql(q, con, params=list(sports))
