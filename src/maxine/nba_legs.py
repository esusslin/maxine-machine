"""NBA legs for the Big Parlay, market-only: the fair chance comes from the market, not a model.

Why market-only: nba-model's walk-forward test (2020-21 to 2026-27) found no edge over the early line once
tonight's scratches are unknown (nba-model/docs/ROADMAP.md). What remains is line shopping: a leg qualifies
only where DraftKings or Bovada pays more than the fair price.

Fair chance:
  moneyline  no-vig Pinnacle h2h (else median no-vig of the books quoting both sides)
  spreads    mu = home expected margin, solved from the no-vig main spread (Pinnacle, else median):
             P(main cover) = Phi((mu + s) / SIGMA)  ->  mu = SIGMA * Phi^-1(q) - s
             any line L (half points only): P(team covers L) = Phi((team mu + L) / SIGMA)
  SIGMA = 13.6: SD of (margin - market) over 2020-21..2026-27; the resulting chances are calibrated within
  2 points on 6 seasons (reports/calibration_nba.csv, nba-model/src/nba/market_calibration.py).
Cost per pull: 2 credits (h2h + spreads, all games) + ~1 per game for alternate spreads at the bet books.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from statistics import NormalDist

import pandas as pd

from maxine.config import ODDS_BASE
from maxine.http import get, raw_path

SPORT = "basketball_nba"
SIGMA = 13.6
FAIR_BOOKS = ("pinnacle", "draftkings", "fanduel", "betmgm", "bovada", "williamhill_us", "betrivers", "espnbet")
BET_BOOKS = ("draftkings", "bovada")
HORIZON = timedelta(hours=24)
_N = NormalDist()


def _key() -> str:
    from maxine.ingest.odds import _require_key
    return _require_key()


def events() -> list[dict]:
    """Upcoming NBA games (free: the events endpoint costs no credits)."""
    r = get(f"{ODDS_BASE}/sports/{SPORT}/events", params={"apiKey": _key(), "dateFormat": "iso"})
    return r.json()


def first_start_today(tz) -> datetime | None:
    today = datetime.now(tz).date()
    starts = [datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00")) for e in events()]
    starts = [s for s in starts if s.astimezone(tz).date() == today and s > datetime.now(timezone.utc)]
    return min(starts) if starts else None


def pull() -> dict:
    """Main odds for all games + alternate spreads at the bet books for games in the next 24 h. Saved raw."""
    key = _key()
    now = datetime.now(timezone.utc)
    r = get(f"{ODDS_BASE}/sports/{SPORT}/odds", params={
        "apiKey": key, "bookmakers": ",".join(FAIR_BOOKS), "markets": "h2h,spreads",
        "oddsFormat": "decimal", "dateFormat": "iso"})
    main = r.json()
    remaining = r.headers.get("x-requests-remaining")
    soon = [e for e in main if now < datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00")) <= now + HORIZON]
    alts = []
    for e in soon:
        ra = get(f"{ODDS_BASE}/sports/{SPORT}/events/{e['id']}/odds", params={
            "apiKey": key, "bookmakers": ",".join(BET_BOOKS), "markets": "alternate_spreads",
            "oddsFormat": "decimal", "dateFormat": "iso"}, min_interval=1.0)
        alts.append(ra.json())
        remaining = ra.headers.get("x-requests-remaining", remaining)
    path = raw_path("odds_nba", f"{now.strftime('%Y-%m-%dT%H-%M-%SZ')}.json")
    path.write_text(json.dumps({"taken_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "main": main, "alts": alts}))
    return {"path": str(path), "games": len(soon), "credits_remaining": remaining}


def _no_vig(a: float, b: float) -> float:
    return (1 / a) / (1 / a + 1 / b)


def _fair(ev: dict) -> dict | None:
    """{"p_home": moneyline, "mu": home expected margin} from Pinnacle, else the median of the books."""
    h, a = ev["home_team"], ev["away_team"]
    ml, mus = {}, {}
    for bk in ev.get("bookmakers", []):
        for m in bk.get("markets", []):
            o = {x["name"]: x for x in m.get("outcomes", [])}
            if h not in o or a not in o:
                continue
            if m["key"] == "h2h":
                ml[bk["key"]] = _no_vig(o[h]["price"], o[a]["price"])
            elif m["key"] == "spreads" and o[h].get("point") is not None:
                q = _no_vig(o[h]["price"], o[a]["price"])
                s = float(o[h]["point"])
                mus[bk["key"]] = SIGMA * _N.inv_cdf(min(max(q, 1e-4), 1 - 1e-4)) - s
    if not mus:
        return None
    mu = mus.get("pinnacle", float(pd.Series(list(mus.values())).median()))
    p_home = ml.get("pinnacle", float(pd.Series(list(ml.values())).median()) if ml else _N.cdf(mu / SIGMA))
    return {"p_home": p_home, "mu": mu, "source": "pinnacle" if "pinnacle" in mus else "median"}


def legs(payload: dict) -> pd.DataFrame:
    """One row per bet book per line: the Big Parlay's leg shape (sport, game_id, kind, selection, team, line,
    book, price, p_model = p_use = p_market = fair chance)."""
    now = datetime.now(timezone.utc)
    alt_by_id = {e.get("id"): e for e in payload.get("alts", [])}
    rows = []
    for ev in payload.get("main", []):
        start = datetime.fromisoformat(ev["commence_time"].replace("Z", "+00:00"))
        if start <= now:
            continue
        fair = _fair(ev)
        if fair is None:
            continue
        h, a = ev["home_team"], ev["away_team"]
        base = {"sport": "NBA", "game_id": ev["id"], "home": h, "away": a, "start_utc": ev["commence_time"]}
        books = [b for b in ev.get("bookmakers", []) if b["key"] in BET_BOOKS]
        books += [b for b in alt_by_id.get(ev["id"], {}).get("bookmakers", []) if b["key"] in BET_BOOKS]
        for bk in books:
            for m in bk.get("markets", []):
                for o in m.get("outcomes", []):
                    team, price = o.get("name"), o.get("price")
                    if team not in (h, a) or not price or price <= 1:
                        continue
                    if m["key"] == "h2h":
                        p = fair["p_home"] if team == h else 1 - fair["p_home"]
                        rows.append({**base, "kind": "moneyline", "selection": f"{team} to win", "team": team,
                                     "side": "home" if team == h else "away", "line": 0.0,
                                     "book": bk["key"], "price": float(price), "p_model": p})
                    elif m["key"] in ("spreads", "alternate_spreads") and o.get("point") is not None:
                        L = float(o["point"])
                        if L % 1 == 0:
                            continue                      # whole numbers can push
                        mu_t = fair["mu"] if team == h else -fair["mu"]
                        rows.append({**base, "kind": "spread", "selection": f"{team} {L:+.1f}", "team": team,
                                     "side": "home" if team == h else "away", "line": L,
                                     "book": bk["key"], "price": float(price), "p_model": _N.cdf((mu_t + L) / SIGMA)})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values("price", ascending=False).drop_duplicates(["book", "game_id", "selection"])
    df["p_market"] = df["p_model"]
    df["p_use"] = df["p_model"]
    df.attrs["priced_at"] = payload.get("taken_at")
    return df.reset_index(drop=True)


def scores(days_from: int = 3) -> dict:
    """{event_id: (home_score, away_score)} for completed games (2 credits)."""
    r = get(f"{ODDS_BASE}/sports/{SPORT}/scores", params={"apiKey": _key(), "daysFrom": days_from, "dateFormat": "iso"})
    out = {}
    for e in r.json():
        if not e.get("completed") or not e.get("scores"):
            continue
        s = {x["name"]: int(x["score"]) for x in e["scores"]}
        if e["home_team"] in s and e["away_team"] in s:
            out[e["id"]] = (s[e["home_team"]], s[e["away_team"]])
    return out
