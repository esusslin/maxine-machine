"""Calibration buckets: does a stated chance come true that often, on graded walk-forward history?

Input: one row per graded leg with sport, market, line, p (the probability we WOULD have used, walk-forward
only), won (1/0). Bucket = sport x market x line x probability range (BIN_WIDTH wide).
Trusted if: n >= MIN_N and MIN_GAP <= hit - mean_p <= MAX_GAP.
  Asymmetric on purpose: overconfidence (hit below stated) compounds across parlay legs, so at most 2 points;
  underconfidence costs only missed value, so up to 4. A standard-error test is NOT used for trust: with
  thousands of legs it flags gaps under a point. se is still reported so small buckets can be read honestly.
Untrusted buckets fall back to the market's fair chance (apply()).
"""
from __future__ import annotations

import math

import pandas as pd

BIN_WIDTH = 0.05
MIN_N = 200
MIN_GAP = -0.02
MAX_GAP = 0.04


def table_path(name: str):
    """A calibration CSV: shipped inside the package (calibration_data/, what Railway's installed copy sees),
    else the repo's reports/ (local runs)."""
    from pathlib import Path
    here = Path(__file__).resolve().parent
    for d in (here / "calibration_data", Path.cwd() / "reports", here.parents[1] / "reports"):
        if (d / name).exists():
            return d / name
    return None


def load_nhl() -> pd.DataFrame | None:
    """The NHL bucket table: a newer one stored in the app (kv "calibration_nhl") or reports/calibration_nhl.csv."""
    try:
        from io import StringIO
        from maxine.web.appdb import get_kv
        row = get_kv("calibration_nhl")
        if row:
            return pd.read_json(StringIO(row["value"]))
    except Exception:  # noqa: BLE001 — no app DB (CLI, tests): fall back to the file
        pass
    f = table_path("calibration_nhl.csv")
    return pd.read_csv(f) if f else None


def load_all() -> pd.DataFrame | None:
    """NHL table (as load_nhl) + reports/calibration_nba.csv (market-only NBA legs; lines pooled as line 0)."""
    parts = [t for t in (load_nhl(),) if t is not None]
    f = table_path("calibration_nba.csv")
    if f:
        parts.append(pd.read_csv(f))
    return pd.concat(parts, ignore_index=True) if parts else None


POOLED_LINE_SPORTS = ("NBA",)    # buckets by chance only, all lines together


def trusted(table: pd.DataFrame | None, sport: str, market: str, line: float, p: float) -> bool:
    """Is this leg's bucket proven? No table at all = no filter (True)."""
    if table is None:
        return True
    b = lookup(table, sport, market, line, p)
    return bool(b and b["trusted"])


def _bin(p: pd.Series) -> pd.Series:
    lo = (p // BIN_WIDTH) * BIN_WIDTH
    return lo.round(2)


def buckets(graded: pd.DataFrame) -> pd.DataFrame:
    df = graded.dropna(subset=["p", "won"]).copy()
    df["p_lo"] = _bin(df["p"])
    g = df.groupby(["sport", "market", "line", "p_lo"])
    out = g.agg(n=("won", "size"), mean_p=("p", "mean"), hit=("won", "mean")).reset_index()
    out["p_hi"] = (out["p_lo"] + BIN_WIDTH).round(2)
    out["gap"] = out["hit"] - out["mean_p"]
    out["se"] = [math.sqrt(max(m * (1 - m), 1e-9) / n) for m, n in zip(out["mean_p"], out["n"])]
    out["trusted"] = (out["n"] >= MIN_N) & (out["gap"] >= MIN_GAP) & (out["gap"] <= MAX_GAP)
    return out[["sport", "market", "line", "p_lo", "p_hi", "n", "mean_p", "hit", "gap", "se", "trusted"]]


def lookup(table: pd.DataFrame, sport: str, market: str, line: float, p: float) -> dict | None:
    lo = round((p // BIN_WIDTH) * BIN_WIDTH, 2)
    m = table[(table.sport == sport) & (table.market == market) & (table.line == line) & (table.p_lo == lo)]
    return None if m.empty else m.iloc[0].to_dict()


def apply(table: pd.DataFrame, legs: pd.DataFrame, market_col: str = "kind", fair_col: str = "p_market",
          bin_col: str = "p_use") -> pd.DataFrame:
    """Adds bucket stats and `trusted`; untrusted or unknown buckets use the market's fair chance as p_use.
    bin_col: which chance picks the bucket. Use the model's calibrated chance (p_model) when the table was
    built from model chances (the NHL replay)."""
    legs = legs.copy()
    legs["p_lo"] = _bin(legs[bin_col])
    real_line = legs["line"].copy()
    if "sport" in legs:
        legs.loc[legs["sport"].isin(POOLED_LINE_SPORTS), "line"] = 0.0
    t = table.rename(columns={"market": market_col})
    legs = legs.merge(t[["sport", market_col, "line", "p_lo", "n", "hit", "trusted"]],
                      on=["sport", market_col, "line", "p_lo"], how="left")
    legs["trusted"] = legs["trusted"].fillna(False).astype(bool)
    fair = legs[fair_col] if fair_col in legs else legs["p_use"]
    legs.loc[~legs["trusted"], "p_use"] = fair[~legs["trusted"]]
    legs["line"] = real_line.values
    return legs.rename(columns={"n": "bucket_n", "hit": "bucket_hit"})
