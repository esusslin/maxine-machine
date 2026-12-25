"""Serving plane: auth flow copied from the-algo, paper-pick storage and grading."""
import os
import tempfile

_tmp = tempfile.mkdtemp()
os.environ.update({"APP_DB_PATH": os.path.join(_tmp, "app.db"), "ENABLE_JOBS": "false",
                   "ADMIN_USERNAME": "admin", "ADMIN_PASSWORD": "adminpass1", "JWT_SECRET_KEY": "test-secret"})

import duckdb  # noqa: E402
import pandas as pd  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import server  # noqa: E402
from maxine import paper  # noqa: E402


def test_login_invite_and_admin_guard():
    with TestClient(server.app) as c:
        assert c.get("/api/board").status_code == 401
        tok = c.post("/api/auth/login", json={"username": "admin", "password": "adminpass1"}).json()["token"]
        h = {"Authorization": f"Bearer {tok}"}
        assert c.post("/api/auth/login", json={"username": "admin", "password": "wrong"}).status_code == 401
        assert c.post("/api/admin/invites", headers=h, json={"phone": "5105551234"}).status_code == 400   # name required
        inv = c.post("/api/admin/invites", headers=h, json={"name": "Dave Smith", "phone": "(510) 555-1234"}).json()
        assert inv["phone"] == "+15105551234" and inv["sms_url"].startswith("sms:+15105551234?&body=")
        assert "Hey Dave" in inv["message"] and inv["link"].endswith(inv["code"])
        info = c.get(f"/api/auth/invite/{inv['code']}").json()
        assert info == {"valid": True, "reason": "ok", "name": "Dave", "needs_username": False}
        r = c.post("/api/auth/register", json={"invite": inv["code"], "password": "palpass12"})   # password only
        assert r.status_code == 200 and r.json()["user"]["username"] == "dave.smith"
        # sign in with the name-based username or the phone, any format
        for who in ("dave.smith", "510-555-1234", "+1 (510) 555 1234"):
            assert c.post("/api/auth/login", json={"username": who, "password": "palpass12"}).status_code == 200
        # a second Dave gets a distinct username
        inv2 = c.post("/api/admin/invites", headers=h, json={"name": "Dave Smith"}).json()
        assert inv2["sms_url"] is None                                   # no phone: copy the message instead
        r2 = c.post("/api/auth/register", json={"invite": inv2["code"], "password": "otherpass1"})
        assert r2.json()["user"]["username"] == "dave.smith2"
        reset = c.post(f"/api/admin/reset-link/{r.json()['user']['user_id']}", headers=h).json()
        assert reset["sms_url"].startswith("sms:+15105551234")
        h2 = {"Authorization": f"Bearer {r.json()['token']}"}
        assert c.get("/api/board", headers=h2).status_code == 200
        assert c.get("/api/admin/status", headers=h2).status_code == 403
        # an invite works once
        again = c.post("/api/auth/register", json={"invite": inv["code"], "password": "palpass12"})
        assert again.status_code == 400


def _bet(game_id, market, side, selection, line, price=2.0, line_type="early"):
    return {"game_id": game_id, "game_date": "2026-10-20", "start_utc": pd.Timestamp("2026-10-21T00:00Z"),
            "home": "NYR", "away": "ANA", "market": market, "side": side, "selection": selection, "line": line,
            "line_type": line_type, "validated": market in ("h2h", "totals"), "p_model": 0.55, "p_market": 0.5,
            "edge": 0.05, "best_price": price, "best_book": "fanduel", "med_price": price - 0.05, "books": 10}


def test_paper_store_dedupe_and_grade_all_markets():
    server.run_migrations()
    bets = pd.DataFrame([
        _bet(99, "h2h", "b", "ANA", 0.0, 2.25),            # away wins -> W
        _bet(99, "totals", "a", "Over 5.5", 5.5),          # 3+2 = 5 -> L
        _bet(97, "spreads", "b", "ANA +1.5", -1.5),        # home line -1.5, away covers -> W
        _bet(99, "reg3", "draw", "Tie after regulation", 0.0, 4.2),   # reg 2-2 -> W
        _bet(98, "totals", "b", "Under 6", 6.0),           # 4+2 = 6 -> push
    ])
    assert paper.store_picks(bets) == 5
    assert paper.store_picks(bets) == 0              # first price seen is the bet; never overwritten
    # same game, same team as the open ANA moneyline bet: covered by it, not stored
    assert paper.store_picks(pd.DataFrame([_bet(99, "reg3", "away", "ANA in regulation", 0.0)])) == 0
    con = duckdb.connect()
    con.execute("CREATE TABLE games (game_id BIGINT, home_score INT, away_score INT, home_team_id INT, away_team_id INT)")
    con.execute("CREATE TABLE shots (game_id BIGINT, event_type VARCHAR, period INT, owner_team_id INT)")
    con.execute("INSERT INTO games VALUES (99, 2, 3, 1, 2), (98, 4, 2, 1, 2), (97, 2, 3, 1, 2)")
    con.executemany("INSERT INTO shots VALUES (?,?,?,?)", [(99, "goal", 1, 1), (99, "goal", 2, 1), (99, "goal", 2, 2),
                                                          (99, "goal", 3, 2), (99, "goal", 4, 2)])
    assert paper.grade(con) == 5
    res = {(r["game_id"], r["market"]): (r["result"], r["profit"]) for r in paper.summary()["picks"]}
    assert res[(99, "h2h")] == ("W", 1.25)
    assert res[(99, "totals")] == ("L", -1.0)
    assert res[(97, "spreads")][0] == "W"
    assert res[(99, "reg3")] == ("W", 3.2)
    assert res[(98, "totals")] == ("P", 0.0)
    by = paper.summary()["by_market"]
    assert by["totals|early"]["pushes"] == 1


def test_first_time_setup_from_main_url():
    with TestClient(server.app) as c:
        tok = c.post("/api/auth/login", json={"username": "admin", "password": "adminpass1"}).json()["token"]
        h = {"Authorization": f"Bearer {tok}"}
        assert c.post("/api/auth/setup", json={"phone": "415 555 0000"}).json() == {"status": "none"}
        c.post("/api/admin/invites", headers=h, json={"name": "Maria Lopez", "phone": "415-555-0000"})
        found = c.post("/api/auth/setup", json={"phone": "(415) 555-0000"}).json()
        assert found["status"] == "found" and found["name"] == "Maria"
        r = c.post("/api/auth/register", json={"invite": found["code"], "password": "mariapass1"})
        assert r.status_code == 200 and r.json()["user"]["username"] == "maria.lopez"
        assert c.post("/api/auth/setup", json={"phone": "4155550000"}).json() == {"status": "has_account"}
        assert c.post("/api/auth/login", json={"username": "4155550000", "password": "mariapass1"}).status_code == 200


def test_big_parlay_record_grade_and_endpoints():
    from maxine import bigparlay_live
    legs = [{"game_id": 901, "home": "TOR", "away": "MTL", "kind": "puck line", "selection": "MTL +2.5",
             "start_utc": "2026-12-24T00:00:00Z", "sport": "NHL"},
            {"game_id": 902, "home": "BOS", "away": "NYR", "kind": "moneyline", "selection": "BOS to win",
             "start_utc": "2026-12-24T00:30:00Z", "sport": "NHL"}]
    result = {"books": ["draftkings"], "min_payout": 600, "styles": {
        "safest": {"parlays": [{"size": 2, "recommended": True, "p_hit": 0.6, "prices": {"draftkings": 650}, "legs": legs}]},
        "mixed": {"parlays": []}}}
    with TestClient(server.app) as c:
        assert bigparlay_live.record_daily(result) == 1
        assert bigparlay_live.record_daily(result) == 0            # first build of the day wins
        con = duckdb.connect()
        con.execute("CREATE TABLE games (game_id INTEGER, home_score INTEGER, away_score INTEGER)")
        con.execute("INSERT INTO games VALUES (901, 4, 2)")         # MTL loses by 2: +2.5 covers
        assert bigparlay_live.grade(con) == 0                       # game 902 not final yet
        con.execute("INSERT INTO games VALUES (902, 3, 2)")         # BOS wins
        assert bigparlay_live.grade(con) == 1
        s = bigparlay_live.summary()
        assert s["record"]["safest"]["won"] == 1 and s["record"]["safest"]["units"] == 6.5
        tok = c.post("/api/auth/login", json={"username": "admin", "password": "adminpass1"}).json()["token"]
        h = {"Authorization": f"Bearer {tok}"}
        d = c.get("/api/bigparlay", headers=h).json()
        assert d["paper"]["parlays"][0]["result"] == "W"
        r = c.post("/api/bigparlay/custom", headers=h, json={})
        assert r.status_code == 200 and r.json()["styles"] == {} and "games left to price" in r.json()["reason"]


def test_big_parlay_leg_won():
    from maxine.bigparlay_live import leg_won
    leg = {"home": "TOR", "away": "MTL", "kind": "puck line", "selection": "MTL +1.5"}
    assert leg_won(leg, 3, 2) and not leg_won(leg, 4, 2)
    assert leg_won({**leg, "kind": "moneyline", "selection": "TOR to win"}, 3, 2)
    assert leg_won({**leg, "selection": "TOR -1.5"}, 4, 2) and not leg_won({**leg, "selection": "TOR -1.5"}, 3, 2)


def test_early_run_rule(monkeypatch):
    from datetime import datetime, timedelta, timezone
    from maxine.web import jobs
    calls = []
    monkeypatch.setattr(jobs, "run_picks", lambda: calls.append(1))
    monkeypatch.setattr(jobs, "_ran_today", lambda name="picks": False)
    now = datetime.now(timezone.utc)
    monkeypatch.setattr(jobs, "first_start_today", lambda: now + timedelta(minutes=60))
    jobs.early_picks()
    assert calls == [1]                                    # first game within 90 min: run now
    monkeypatch.setattr(jobs, "first_start_today", lambda: now + timedelta(hours=5))
    jobs.early_picks()
    assert calls == [1]                                    # too early: wait for 2 PM
    monkeypatch.setattr(jobs, "_ran_today", lambda name="picks": True)
    monkeypatch.setattr(jobs, "first_start_today", lambda: now + timedelta(minutes=30))
    jobs.early_picks(); jobs.picks_2pm()
    assert calls == [1]                                    # already ran today: neither runs again


def test_big_parlay_grades_nba_legs(monkeypatch):
    from maxine import bigparlay_live, nba_legs
    legs = [{"sport": "NBA", "game_id": "ev1", "home": "Boston Celtics", "away": "New York Knicks",
             "kind": "spread", "selection": "New York Knicks +7.5", "start_utc": "2026-12-25T17:00:00Z"},
            {"sport": "NBA", "game_id": "ev2", "home": "Los Angeles Lakers", "away": "Golden State Warriors",
             "kind": "moneyline", "selection": "Los Angeles Lakers to win", "start_utc": "2026-12-26T01:00:00Z"}]
    result = {"books": ["draftkings"], "min_payout": 300, "styles": {
        "mixed": {"parlays": [{"size": 2, "recommended": True, "p_hit": 0.5, "prices": {"draftkings": 320}, "legs": legs}]}}}
    with TestClient(server.app):
        from maxine.web.appdb import db
        with db() as conn:
            conn.execute("DELETE FROM big_parlays")
        assert bigparlay_live.record_daily(result) == 1
        monkeypatch.setattr(nba_legs, "scores", lambda days_from=3: {"ev1": (110, 104), "ev2": (120, 118)})
        assert bigparlay_live.grade(duckdb.connect()) == 1          # Knicks lose by 6 (+7.5 covers), Lakers win
        rec = bigparlay_live.summary()["record"]["mixed"]
        assert rec["won"] == 1


def test_big_parlay_sport_filter():
    from maxine import bigparlay_live
    with TestClient(server.app):
        out = bigparlay_live.build({}, sports=["NBA"])
        assert out["styles"] == {} and "No NBA games" in out["reason"]
