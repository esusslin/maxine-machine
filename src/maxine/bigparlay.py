"""Big Parlay: the most likely 5- to 12-leg parlay across NHL and NBA that reaches a minimum payout.

Input: candidate legs from any sport (one row per book per line), with
  sport, game_id, home, away, start_utc, kind, selection, line, book, price (decimal), p_use
  and optionally p_market, p_model, trusted (calibration bucket proven on graded history).
Rules (docs: nba-model/docs/BIG_PARLAY_PLAN.md):
  1. Markets: moneyline and spread / puck line, including alternate lines (setting KINDS).
  2. A leg qualifies if: its bucket is trusted, p_use >= the minimum for its market (MIN_P, per market),
     it is priced at every chosen book, and (NHL, like the Parlays tab) Maxine's model rates it at least as
     likely as the market does. No price gate by default (VALUE_TOL): every game takes part, like the Parlays
     tab and the Ladder; each parlay reports its value (cost vs. a fair bet) instead.
     value = p_use x price - 1 at the best-paying chosen book.
  3. At most one leg per game (a team's moneyline and alternate spread move together).
  4. For each size 5..12: the parlay with the highest chance to hit (product of p_use) whose price
     reaches MIN_PAYOUT at EVERY chosen book. Exact dynamic programme over games, prices bucketed in log space.
  5. Recommended = the smallest size that reaches the payout (fewest legs = highest chance to hit).
  6. Two styles side by side (build_styles): "safest" (every market at 75%+: in the NHL that is mostly
     padded puck lines) and "mixed" (moneylines from 60%+, spreads 75%+).
  Users can exclude legs or games and lock legs; locked legs are always included.
"""
from __future__ import annotations

import math

import pandas as pd

KINDS = ("moneyline", "puck line", "spread")
BOOKS = ("draftkings",)
MIN_P = 0.75                                   # one number, or {kind: minimum}
STYLES = {
    "safest": {"moneyline": 0.75, "puck line": 0.75, "spread": 0.75},
    "mixed": {"moneyline": 0.60, "puck line": 0.75, "spread": 0.75},
}
VALUE_TOL = {"NHL": None, "NBA": None}  # optional price gate per sport (None = none; 0.0 = must beat fair)
MODEL_GATE = ("NHL",)                    # like the Parlays tab: the model must rate the leg >= the market
MIN_PAYOUT = 600          # American odds, e.g. +600
SIZES = range(5, 13)
STEP = 0.001              # log-price bucket width (~0.1% of payout)


def american_to_decimal(a: float) -> float:
    return 1 + (100 / -a if a < 0 else a / 100)


def decimal_to_american(d: float) -> int:
    return round((d - 1) * 100) if d >= 2 else round(-100 / (d - 1))


def _tol_for(value_tol, sport: str):
    """None = no price gate for this sport."""
    t = value_tol.get(sport) if isinstance(value_tol, dict) else value_tol
    return None if t is None else float(t)


def _min_for(min_p, kind: str) -> float:
    return float(min_p.get(kind, 1.01)) if isinstance(min_p, dict) else float(min_p)


def qualifying(legs: pd.DataFrame, books=BOOKS, kinds=KINDS, min_p: float | dict = MIN_P,
               value_tol: float | dict = VALUE_TOL, exclude: set | None = None, locks: set | None = None) -> pd.DataFrame:
    """One row per (game, selection) priced at every chosen book, with per-book prices, that passes the rules."""
    if legs is None or legs.empty:
        return pd.DataFrame()
    books = tuple(books)
    df = legs[legs["kind"].isin(kinds) & legs["book"].isin(books)].copy()
    if "trusted" in df:
        lk = set(locks or ())
        locked = pd.Series([(a, b, c) in lk for a, b, c in zip(df["sport"], df["game_id"], df["selection"])],
                           index=df.index, dtype=bool)
        keep = df["trusted"].fillna(False).astype(bool) | locked
        df = df[keep]
    exclude, locks = exclude or set(), locks or set()
    rows = []
    for (sport, gid, sel), g in df.groupby(["sport", "game_id", "selection"]):
        if (sport, gid, sel) in exclude or (sport, gid) in exclude:
            continue
        by_book = {r.book: r for r in g.itertuples()}
        if not all(b in by_book for b in books):
            continue
        r0 = by_book[books[0]]
        prices = tuple(float(by_book[b].price) for b in books)
        p = float(r0.p_use)
        value = p * max(prices) - 1
        tol = _tol_for(value_tol, sport)
        pm, pk = getattr(r0, "p_model", None), getattr(r0, "p_market", None)
        model_ok = (sport not in MODEL_GATE or pm is None or pk is None or pm != pm or pk != pk or pm >= pk)
        if (sport, gid, sel) not in locks and (p < _min_for(min_p, r0.kind) or not model_ok
                                               or (tol is not None and value < -tol)):
            continue                                   # a locked leg is kept whatever its chance or value
        rows.append({"sport": sport, "game_id": gid, "selection": sel, "home": r0.home, "away": r0.away,
                     "start_utc": r0.start_utc, "kind": r0.kind, "line": float(r0.line), "p_use": p,
                     "p_market": float(getattr(r0, "p_market", float("nan"))), "prices": prices, "value": value,
                     "bucket_n": getattr(r0, "bucket_n", None), "bucket_hit": getattr(r0, "bucket_hit", None)})
    return pd.DataFrame(rows)


def near_misses(legs: pd.DataFrame, books=BOOKS, kinds=KINDS, min_p: float | dict = MIN_P, n: int = 5,
                value_tol: float | dict = VALUE_TOL) -> dict:
    """Why legs did not qualify: counts at each rule, and the n legs at or above the minimum chance that came
    closest to fair value (value = chance x best price at the chosen books - 1; qualifying needs >= 0)."""
    if legs is None or legs.empty:
        return {"legs": 0}
    books = tuple(books)
    df = legs[legs["kind"].isin(kinds) & legs["book"].isin(books)]
    trusted = df[df["trusted"].fillna(False).astype(bool)] if "trusted" in df else df
    rows = []
    for (sport, gid, sel), g in trusted.groupby(["sport", "game_id", "selection"]):
        by_book = {r.book: r for r in g.itertuples()}
        if not all(b in by_book for b in books):
            continue
        r0 = by_book[books[0]]
        p = float(r0.p_use)
        if p < _min_for(min_p, r0.kind):
            continue
        best = max(float(by_book[b].price) for b in books)
        rows.append({"sport": sport, "selection": sel, "home": r0.home, "away": r0.away, "kind": r0.kind,
                     "p_use": p, "price": best, "value": p * best - 1, "fair_price": 1 / p})
    rows.sort(key=lambda r: -r["value"])
    best_per_game, seen = [], set()
    for r in rows:                                   # the closest leg of each game, not five of one game
        k = (r["sport"], r["home"], r["away"])
        if k not in seen:
            seen.add(k)
            best_per_game.append(r)
    return {"legs": int(len(legs)), "at_books": int(df.groupby(["sport", "game_id", "selection"]).ngroups),
            "trusted": int(trusted.groupby(["sport", "game_id", "selection"]).ngroups),
            "at_min_chance": len(rows),
            "positive_value": sum(_tol_for(value_tol, r["sport"]) is None or r["value"] >= -_tol_for(value_tol, r["sport"])
                                  for r in rows),
            "closest": [{**r, "american": decimal_to_american(r["price"]),
                         "fair_american": decimal_to_american(r["fair_price"])} for r in best_per_game[:n]]}


def _pareto(cands: list[dict]) -> list[dict]:
    """Drop legs another leg in the same game beats on chance AND on (worst-book) price."""
    keep = []
    for c in cands:
        if not any(o is not c and o["p_use"] >= c["p_use"] and o["lp"] >= c["lp"]
                   and (o["p_use"] > c["p_use"] or o["lp"] > c["lp"]) for o in cands):
            keep.append(c)
    return keep


def build(legs: pd.DataFrame, books=BOOKS, kinds=KINDS, min_p: float | dict = MIN_P, value_tol: float | dict = VALUE_TOL,
          min_payout: int = MIN_PAYOUT, sizes=SIZES, exclude: set | None = None,
          locks: set | None = None) -> dict:
    """{"qualifying": n, "parlays": [one per size], "recommended": size or None, "reason": str}."""
    books = tuple(books)
    q = qualifying(legs, books, kinds, min_p, value_tol, exclude, locks)
    if q.empty:
        return {"qualifying": 0, "parlays": [], "recommended": None, "reason": "No legs qualify today.",
                "near": near_misses(legs, books, kinds, min_p, value_tol=value_tol)}
    locks = locks or set()
    target = math.log(american_to_decimal(min_payout))
    tb = int(math.ceil(target / STEP))
    games: dict[tuple, list[dict]] = {}
    for r in q.to_dict("records"):
        r["lp"] = math.log(min(r["prices"]))       # payout must be reached at every book: use the lowest price
        games.setdefault((r["sport"], r["game_id"]), []).append(r)
    locked_games = {}
    for key, cands in games.items():
        lk = [c for c in cands if (c["sport"], c["game_id"], c["selection"]) in locks]
        if lk:
            locked_games[key] = lk[:1]
    options = {k: (locked_games.get(k) or _pareto(v)) for k, v in games.items()}
    max_n = min(max(sizes), len(options))
    # dp[(k, b)] = (log chance, exact log price, chosen legs); b = floor(exact log price / STEP), capped
    # at the target bucket, so a state at the cap always truly reaches the payout
    dp: dict[tuple[int, int], tuple[float, float, tuple]] = {(0, 0): (0.0, 0.0, ())}
    for key in sorted(options, key=lambda k: (k not in locked_games, k)):
        nxt = {} if key in locked_games else dict(dp)
        for (k, b), (lpv, lpr, chosen) in dp.items():
            if k >= max_n:
                continue
            for c in options[key]:
                pr = lpr + c["lp"]
                nb = min(tb, int(pr / STEP))
                val = lpv + math.log(c["p_use"])
                cur = nxt.get((k + 1, nb))
                if cur is None or val > cur[0]:
                    nxt[(k + 1, nb)] = (val, pr, chosen + (c,))
        dp = nxt
    parlays = []
    for n in sizes:
        best = dp.get((n, tb))
        if best is None:
            continue
        legs_n = best[2]
        dec = [math.prod(l["prices"][i] for l in legs_n) for i in range(len(books))]
        if min(dec) < american_to_decimal(min_payout) - 1e-9:   # bucket rounding: verify the real price
            continue
        p = math.exp(best[0])
        parlays.append({
            "size": n, "p_hit": p,
            "prices": {b: decimal_to_american(d) for b, d in zip(books, dec)},
            "ev": {b: p * d - 1 for b, d in zip(books, dec)},
            "sports": sorted({l["sport"] for l in legs_n}),
            "legs": [{"sport": l["sport"], "game_id": l["game_id"], "home": l["home"], "away": l["away"],
                      "start_utc": str(l["start_utc"]), "kind": l["kind"], "selection": l["selection"],
                      "p_use": l["p_use"], "value": l["value"], "line": l["line"],
                      "bucket_n": None if pd.isna(l.get("bucket_n")) else int(l["bucket_n"]),
                      "bucket_hit": None if pd.isna(l.get("bucket_hit")) else float(l["bucket_hit"]),
                      "locked": (l["sport"], l["game_id"], l["selection"]) in locks,
                      "prices": {b: decimal_to_american(x) for b, x in zip(books, l["prices"])}}
                     for l in sorted(legs_n, key=lambda l: str(l["start_utc"]))],
        })
    n_games = len(options)
    if not parlays:
        reason = (f"Only {n_games} games have a qualifying leg (need {min(sizes)})." if n_games < min(sizes)
                  else f"No {min(sizes)}-{max(sizes)} leg parlay reaches +{min_payout} with qualifying legs.")
        return {"qualifying": n_games, "parlays": [], "recommended": None, "reason": reason,
                "near": near_misses(legs, books, kinds, min_p, value_tol=value_tol)}
    rec = min(p["size"] for p in parlays)
    for p in parlays:
        p["recommended"] = p["size"] == rec
    return {"qualifying": n_games, "parlays": parlays, "recommended": rec, "reason": ""}


def build_styles(legs: pd.DataFrame, styles: dict = STYLES, **kw) -> dict:
    """{style name: build(...)} for each style, e.g. "safest" and "mixed", with the same books, payout, locks."""
    return {name: build(legs, min_p=mins, **kw) for name, mins in styles.items()}
