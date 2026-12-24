"""Calibration buckets: does a stated chance come true that often, on graded walk-forward history?

Input: one row per graded leg with sport, market, line, p (the probability we WOULD have used, walk-forward
only), won (1/0). Bucket = sport x market x line x probability range (BIN_WIDTH wide).
Trusted if: n >= MIN_N, |hit - mean_p| <= MAX_GAP, and within Z standard errors (sqrt(p(1-p)/n)).
Untrusted buckets fall back to the market's fair chance (apply()).
"""
from __future__ import annotations

import math

import pandas as pd

BIN_WIDTH = 0.05
MIN_N = 200
MAX_GAP = 0.03
Z = 2.0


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
    out["trusted"] = (out["n"] >= MIN_N) & (out["gap"].abs() <= MAX_GAP) & (out["gap"].abs() <= Z * out["se"])
    return out[["sport", "market", "line", "p_lo", "p_hi", "n", "mean_p", "hit", "gap", "se", "trusted"]]


def lookup(table: pd.DataFrame, sport: str, market: str, line: float, p: float) -> dict | None:
    lo = round((p // BIN_WIDTH) * BIN_WIDTH, 2)
    m = table[(table.sport == sport) & (table.market == market) & (table.line == line) & (table.p_lo == lo)]
    return None if m.empty else m.iloc[0].to_dict()


def apply(table: pd.DataFrame, legs: pd.DataFrame, market_col: str = "kind", fair_col: str = "p_market") -> pd.DataFrame:
    """Adds bucket stats and `trusted`; untrusted or unknown buckets use the market's fair chance as p_use."""
    legs = legs.copy()
    legs["p_lo"] = _bin(legs["p_use"])
    t = table.rename(columns={"market": market_col})
    legs = legs.merge(t[["sport", market_col, "line", "p_lo", "n", "hit", "trusted"]],
                      on=["sport", market_col, "line", "p_lo"], how="left")
    legs["trusted"] = legs["trusted"].fillna(False).astype(bool)
    fair = legs[fair_col] if fair_col in legs else legs["p_use"]
    legs.loc[~legs["trusted"], "p_use"] = fair[~legs["trusted"]]
    return legs.rename(columns={"n": "bucket_n", "hit": "bucket_hit"})
