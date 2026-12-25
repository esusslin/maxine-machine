"""Scheduled jobs (APScheduler, in-process, one at a time). Times are America/Los_Angeles.

    03:30  results + xG + grade paper picks
    14:00  picks: today's games only, game-day line (one run a day; Admin -> Run picks does the same)
    every 15 min, 09:00-20:45  closing-price capture, only when a picked game is about to start
    hourly heartbeat
First boot with an empty warehouse: backfill five NHL seasons from the free NHL API (about 2 hours).
"""
from __future__ import annotations

import json
import logging
import math
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from maxine import evaluate, paper, picks
from maxine.ingest import betnhl, nhl
from maxine.models import xg
from maxine.warehouse import load
from maxine.warehouse.db import connect
from maxine.web.appdb import job_run, last_run, set_kv
from maxine.web.settings import settings

log = logging.getLogger(__name__)
BOOTSTRAP_SEASONS = [20212022, 20222023, 20232024, 20242025, 20252026]


def _clean(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if hasattr(v, "isoformat"):
        return v.isoformat()
    if hasattr(v, "item"):
        return v.item()
    return v


def heartbeat() -> None:
    with job_run("heartbeat"):
        pass


def warehouse_games() -> int:
    con = connect()
    try:
        return con.execute("SELECT count(*) FROM games").fetchone()[0]
    finally:
        con.close()


def bootstrap() -> None:
    """Fill an empty volume from the NHL API. Safe to re-run: downloaded files are skipped."""
    with job_run("bootstrap") as ctx:
        total = 0
        for season in BOOTSTRAP_SEASONS:
            total += nhl.ingest_season(season, with_pbp=True)
            log.info("bootstrap: season %s done (%s games so far)", season, total)
        con = connect()
        try:
            ctx["note"] = json.dumps({"load": load.load_nhl(con), "xg": xg.score_shots(con)["shots_scored"]})
        finally:
            con.close()
        ctx["rows_affected"] = total


def results_and_grade() -> None:
    with job_run("results_and_grade") as ctx:
        con = connect()
        try:
            status = picks.catch_up(con)
            graded = paper.grade(con)
            try:
                from maxine import bigparlay_live
                big_graded = bigparlay_live.grade(con)
            except Exception as e:  # noqa: BLE001 — never break the nightly grading
                big_graded = f"{type(e).__name__}: {e}"
        finally:
            con.close()
        ctx["rows_affected"] = graded
        ctx["note"] = json.dumps({"catch_up": status, "graded": graded, "big_parlays_graded": big_graded})


def run_picks() -> dict:
    with job_run("picks") as ctx:
        con = connect()
        try:
            r = picks.run(con, hours=24, min_edge=settings.MIN_EDGES, game_day=True, today_only=True,
                          reg3_feed=settings.REG3_FEED)
        finally:
            con.close()
        board = r["board"]
        cols = ["game_id", "game_date", "start_utc", "home", "away", "market", "selection", "line", "side",
                "p_model", "p_market", "edge", "min_edge", "best_price", "best_book", "med_price", "books",
                "clean", "early", "line_type", "validated", "is_pick", "home_goalie", "away_goalie", "covered_by",
                "other_selection", "other_p_model", "other_p_market", "other_best_price", "other_best_book"]
        records = [] if board.empty else [{c: _clean(row.get(c)) for c in cols}
                                          for row in board.to_dict("records")]
        set_kv("board", json.dumps({"records": records, "min_edges": settings.MIN_EDGES,
                                    "game_day_picks": settings.GAME_DAY_PICKS}))
        set_kv("parlays", json.dumps({"parlays": r.get("parlays", []), **(r.get("parlays_meta") or {})},
                                     default=_clean))
        set_kv("ladder", json.dumps(r.get("ladder") or {"options": []}, default=_clean))
        if r.get("ladder_state"):
            set_kv("ladder_state", json.dumps(r["ladder_state"], default=_clean))
        _big_parlay_quiet(r.get("ladder_state") or {}, pull_nba=True)
        if r.get("credits_remaining") is not None:
            set_kv("odds_credits_remaining", str(r["credits_remaining"]))
        stored = paper.store_picks(r["picks"]) if not r["picks"].empty else 0
        ctx["rows_affected"] = stored
        ctx["note"] = json.dumps({"board": len(records), "new_picks": stored})
        return {"board": len(records), "new_picks": stored}


def _big_parlay_quiet(state: dict, pull_nba: bool = False) -> None:
    """Rebuild the Big Parlay after new lines; never breaks the job that called it."""
    try:
        build_big_parlay(state, pull_nba=pull_nba)
    except Exception as e:  # noqa: BLE001
        log.warning("big parlay build failed: %s", e)


def build_big_parlay(state: dict | None = None, pull_nba: bool = True) -> dict:
    """Today's NHL legs (from the Ladder's last pull) + NBA legs (fresh NBA odds, ~2 + 1 per game credits)
    -> legs table -> Safest / Mixed with default settings -> kv "bigparlay"; records each style's recommended
    parlay once per day (first build wins). Paper only."""
    from maxine import bigparlay_live
    from maxine.web.appdb import get_kv
    with job_run("big_parlay") as ctx:
        if state is None:
            row = get_kv("ladder_state")
            state = json.loads(row["value"]) if row else {}
        nba = None
        if pull_nba:
            try:
                nba = bigparlay_live.refresh_nba()
                if nba.get("credits_remaining") is not None:
                    set_kv("odds_credits_remaining", str(nba["credits_remaining"]))
            except Exception as e:  # noqa: BLE001 — NBA odds failing must not stop the NHL build
                nba = {"error": f"{type(e).__name__}: {e}"}
        out = bigparlay_live.build(state, write_legs=True)
        recorded = bigparlay_live.record_daily(out)
        set_kv("bigparlay", json.dumps(out, default=_clean))
        ctx["note"] = json.dumps({s: len(v.get("parlays", [])) for s, v in out.get("styles", {}).items()}
                                 | {"recorded": recorded, "sports": out.get("sports"), "nba": nba})
        return out


def refresh_ladder() -> dict:
    """Re-price the Ladder with fresh odds (no model refit): about 5 credits per game not yet started."""
    from maxine.web.appdb import get_kv
    with job_run("ladder_refresh") as ctx:
        row = get_kv("ladder_state")
        if not row:
            raise RuntimeError("no Ladder state yet: run the full formula first")
        state = json.loads(row["value"])
        out = picks.ladder_refresh(state)
        credits = out.pop("credits_remaining", None)
        state["alt_path"] = out.pop("alt_path", None) or state.get("alt_path")
        set_kv("ladder_state", json.dumps(state, default=_clean))
        set_kv("ladder", json.dumps(out, default=_clean))
        _big_parlay_quiet(state, pull_nba=True)
        if credits is not None:
            set_kv("odds_credits_remaining", str(credits))
        ctx["note"] = json.dumps({"options": len(out["options"]), "games": out["games"], "priced_at": out["priced_at"]})
        return out


def evaluate_season() -> dict:
    """Model on every finished game this season + picks by side. Stored for the Picks tab."""
    with job_run("evaluate") as ctx:
        con = connect()
        try:
            model = evaluate.model_season(con, picks.CURRENT_SEASON)
        finally:
            con.close()
        rows = [dict(r) for r in paper.query("SELECT * FROM paper_bets")]
        report = {"model": model, "picks": evaluate.picks_breakdown(rows)}
        set_kv("evaluation", json.dumps(report, default=_clean))
        ctx["note"] = json.dumps({"games": model.get("moneyline", {}).get("games")})
        return report


def capture_closes(force: bool = False) -> dict:
    with job_run("capture_closes") as ctx:
        r = paper.capture_closes(force=force)
        if r.get("credits_remaining") is not None:
            set_kv("odds_credits_remaining", str(r["credits_remaining"]))
        ctx["rows_affected"] = r["closed"]
        ctx["note"] = json.dumps(r)
        return r


def betnhl_snapshot() -> dict:
    with job_run("betnhl_snapshot") as ctx:
        r = betnhl.snapshot(date.today())
        con = connect()
        try:
            n = load.load_betnhl(con)
        finally:
            con.close()
        ctx["rows_affected"] = r["picks"]
        ctx["note"] = json.dumps({**r, "loaded_total": n})
        return r


EARLY_LEAD = timedelta(minutes=90)


def _ran_today(job_name: str = "picks") -> bool:
    row = last_run(job_name, "success")
    if not row:
        return False
    tz = ZoneInfo(settings.TZ)
    return datetime.fromisoformat(row["started_at"]).astimezone(tz).date() == datetime.now(tz).date()


def first_start_today() -> datetime | None:
    """Earliest scheduled start today (local date) across NHL (free NHL schedule) and NBA (free Odds API
    events list)."""
    tz = ZoneInfo(settings.TZ)
    today = datetime.now(tz).date()
    starts = [datetime.fromisoformat(g["startTimeUTC"].replace("Z", "+00:00"))
              for g in nhl.games_between(today, today, refresh=True)
              if g.get("gameType") == 2 and g.get("gameState") in ("FUT", "PRE")]
    try:
        from maxine import nba_legs
        nba_first = nba_legs.first_start_today(tz)
        if nba_first:
            starts.append(nba_first)
    except Exception as e:  # noqa: BLE001
        log.warning("NBA schedule unavailable: %s", e)
    return min(starts) if starts else None


def early_picks() -> None:
    """Every 15 min, 6 AM-1:45 PM: run the full formula early when the first game starts within 90 minutes
    (weekend matinees), unless it already ran today."""
    if _ran_today():
        return
    first = first_start_today()
    if first is not None and datetime.now(timezone.utc) >= first - EARLY_LEAD:
        log.info("early run: first game at %s", first.isoformat())
        run_picks()


def picks_2pm() -> None:
    """The 2 PM run, skipped if an early run already happened today (rerun by hand any time from Admin)."""
    if _ran_today():
        log.info("2 PM run skipped: already ran today")
        return
    run_picks()


JOBS = [
    (results_and_grade, "cron", dict(hour=3, minute=30), "results_and_grade"),
    (picks_2pm, "cron", dict(hour=14, minute=0), "picks_gameday"),
    (early_picks, "cron", dict(hour="6-13", minute="*/15"), "picks_early"),
    (capture_closes, "cron", dict(hour="9-20", minute="*/15"), "capture_closes"),
    (evaluate_season, "cron", dict(hour=4, minute=0), "evaluate"),
    (heartbeat, "interval", dict(minutes=60), "heartbeat"),
]
