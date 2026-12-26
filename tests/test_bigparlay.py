import itertools
import math
import sqlite3

import pandas as pd

from maxine import bigparlay as bp
from maxine import calibration as cal
from maxine import legs_table as lt


def _legs(n_games=8, books=("draftkings", "bovada")):
    rows = []
    for g in range(n_games):
        for sel, kind, line, p, am in ((f"T{g} ML", "moneyline", 0.0, 0.62 + 0.02 * g, -150),
                                       (f"T{g} +1.5", "puck line", 1.5, 0.80 + 0.01 * g, -300),
                                       (f"T{g} +2.5", "puck line", 2.5, 0.90, -650),
                                       (f"Over {g}", "total", 6.5, 0.95, -800)):
            for i, b in enumerate(books):
                rows.append({"sport": "NHL" if g % 2 else "NBA", "game_id": str(g), "home": f"H{g}", "away": f"A{g}",
                             "start_utc": f"2026-12-24T0{g % 10}:00:00Z", "kind": kind, "selection": sel, "line": line,
                             "book": b, "price": bp.american_to_decimal(am - 10 * i), "p_use": p, "p_market": p - 0.02})
    return pd.DataFrame(rows)


def _brute(legs, books, min_payout, n):
    q = bp.qualifying(legs, books)
    per_game = [list(g.to_dict("records")) for _, g in q.groupby(["sport", "game_id"])]
    best = 0.0
    for games in itertools.combinations(per_game, n):
        for combo in itertools.product(*games):
            dec = [math.prod(c["prices"][i] for c in combo) for i in range(len(books))]
            if min(dec) >= bp.american_to_decimal(min_payout):
                best = max(best, math.prod(c["p_use"] for c in combo))
    return best


def test_matches_brute_force_and_rules():
    legs = _legs(8)
    out = bp.build(legs, books=("draftkings", "bovada"), min_payout=300, sizes=range(5, 7))
    assert out["parlays"], out["reason"]
    for p in out["parlays"]:
        assert len(p["legs"]) == p["size"]
        assert len({(l["sport"], l["game_id"]) for l in p["legs"]}) == p["size"]      # one leg per game
        assert all(l["kind"] != "total" for l in p["legs"])                         # totals excluded
        assert all(v >= 300 for v in p["prices"].values())                           # payout at every book
        brute = _brute(legs, ("draftkings", "bovada"), 300, p["size"])
        assert p["p_hit"] <= brute + 1e-12 and p["p_hit"] >= brute * 0.995         # optimal up to price bucketing
    assert out["recommended"] == min(p["size"] for p in out["parlays"])


def test_min_p_value_and_too_few_games():
    legs = _legs(4)
    out = bp.build(legs, min_payout=300)
    assert out["parlays"] == [] and "Only 4 games" in out["reason"]
    legs = _legs(8)
    legs.loc[legs.selection.str.contains(r"\+"), "p_use"] = 0.5                     # spreads now below MIN_P and bad value
    out = bp.build(legs, min_payout=300)
    assert all(l["kind"] == "moneyline" for p in out["parlays"] for l in p["legs"]) or not out["parlays"]


def test_exclude_and_lock():
    legs = _legs(10)
    base = bp.build(legs, min_payout=300, sizes=[5])
    first = base["parlays"][0]["legs"][0]
    ex = bp.build(legs, min_payout=300, sizes=[5], exclude={(first["sport"], first["game_id"])})
    assert all(l["game_id"] != first["game_id"] for l in ex["parlays"][0]["legs"])
    lock = ("NHL", "1", "T1 ML")
    lk = bp.build(legs, min_payout=300, sizes=[5], locks={lock})
    assert any((l["sport"], l["game_id"], l["selection"]) == lock and l["locked"] for l in lk["parlays"][0]["legs"])


def test_untrusted_legs_are_dropped():
    legs = _legs(8)
    legs["trusted"] = legs["kind"] == "moneyline"
    out = bp.build(legs, min_payout=300)
    assert all(l["kind"] == "moneyline" for p in out["parlays"] for l in p["legs"])


def test_calibration_buckets_and_apply():
    import numpy as np
    rng = np.random.default_rng(1)
    n = 4000
    p = rng.uniform(0.75, 0.95, n)
    good = pd.DataFrame({"sport": "NHL", "market": "puck line", "line": 2.5, "p": p, "won": (rng.uniform(size=n) < p).astype(int)})
    bad = pd.DataFrame({"sport": "NHL", "market": "moneyline", "line": 0.0, "p": p, "won": (rng.uniform(size=n) < p - 0.10).astype(int)})
    t = cal.buckets(pd.concat([good, bad]))
    assert t[t.market == "puck line"].trusted.all()
    assert not t[t.market == "moneyline"].trusted.any()
    legs = pd.DataFrame({"sport": "NHL", "kind": ["puck line", "moneyline"], "line": [2.5, 0.0],
                         "p_use": [0.86, 0.86], "p_market": [0.80, 0.80]})
    a = cal.apply(t, legs)
    assert a.loc[0, "trusted"] and a.loc[0, "p_use"] == 0.86
    assert not a.loc[1, "trusted"] and a.loc[1, "p_use"] == 0.80


def test_legs_table_write_replace_history_and_prices():
    con = sqlite3.connect(":memory:")
    legs = _legs(2)
    rows = lt.from_ladder(legs[legs.sport == "NBA"], sport="NBA")
    assert lt.write(con, rows) == len(rows)
    assert lt.write(con, rows) == len(rows)                                          # rerun replaces, not duplicates
    assert len(lt.read(con, ("NBA",))) == len(rows)
    assert con.execute("SELECT COUNT(*) FROM legs_history").fetchone()[0] == len(rows)
    upd = pd.DataFrame([{"sport": "NBA", "game_id": "0", "selection": "T0 ML", "book": "draftkings", "price": 2.5}])
    lt.update_prices(con, upd)
    assert con.execute("SELECT price FROM legs WHERE selection='T0 ML' AND book='draftkings'").fetchone()[0] == 2.5


def test_per_market_minimums_and_styles():
    legs = _legs(10)                               # moneylines 0.62-0.80, puck lines 0.80-0.90
    only_pl = bp.build(legs, min_p={"moneyline": 0.95, "puck line": 0.75}, min_payout=300)
    assert all(l["kind"] == "puck line" for p in only_pl["parlays"] for l in p["legs"])
    styles = bp.build_styles(legs, min_payout=300, books=("draftkings", "bovada"))
    assert set(styles) == {"safest", "mixed"}
    mixed_q = bp.qualifying(legs, ("draftkings", "bovada"), min_p=bp.STYLES["mixed"])
    safe_q = bp.qualifying(legs, ("draftkings", "bovada"), min_p=bp.STYLES["safest"])
    assert (mixed_q.kind == "moneyline").sum() > (safe_q.kind == "moneyline").sum()


def test_parlays_and_ladder_drop_totals_and_unproven_legs():
    from maxine import ladder, parlays
    table = pd.DataFrame([
        {"sport": "NHL", "market": "puck line", "line": 1.5, "p_lo": 0.75, "p_hi": 0.8, "n": 900, "mean_p": 0.77,
         "hit": 0.77, "gap": 0.0, "se": 0.01, "trusted": True},
        {"sport": "NHL", "market": "moneyline", "line": 0.0, "p_lo": 0.6, "p_hi": 0.65, "n": 900, "mean_p": 0.62,
         "hit": 0.59, "gap": -0.03, "se": 0.01, "trusted": False}])
    base = {"home": "TOR", "away": "MTL", "start_utc": pd.Timestamp("2026-12-27T00:00:00Z")}
    inputs = [{**base, "game_id": 1, "market": "totals", "line": 6.5, "p_a": 0.7, "p_mkt_a": 0.5},
              {**base, "game_id": 1, "market": "h2h", "line": 0.0, "p_a": 0.62, "p_mkt_a": 0.55},
              {**base, "game_id": 1, "market": "spreads", "line": -1.5, "p_a": 0.23, "p_mkt_a": 0.3}]
    legs = parlays.candidate_legs(inputs, table)
    assert set(legs["selection"]) == {"MTL +1.5"}            # no totals; moneyline bucket unproven; TOR -1.5 unknown
    assert len(parlays.candidate_legs(inputs)) == 4           # without a table: only totals are dropped
    df = pd.DataFrame([{"kind": "total", "trusted": True}, {"kind": "puck line", "trusted": False}])
    assert ladder.search(df) == []                            # nothing proven left to suggest


def test_weighted_platt():
    import numpy as np
    from maxine.models import goals
    rng = np.random.default_rng(0)
    p = rng.uniform(0.2, 0.8, 4000); y = (rng.uniform(size=4000) < p).astype(int)
    a0, b0 = goals._platt(p, y)
    a1, b1 = goals._platt(p, y, np.ones(4000))
    assert abs(a0 - a1) < 1e-6 and abs(b0 - b1) < 1e-6


def test_nba_market_only_legs():
    from maxine import nba_legs
    ev = {"id": "ev1", "home_team": "Boston Celtics", "away_team": "New York Knicks",
          "commence_time": "2099-01-01T00:00:00Z", "bookmakers": [
              {"key": "pinnacle", "markets": [
                  {"key": "h2h", "outcomes": [{"name": "Boston Celtics", "price": 1.40}, {"name": "New York Knicks", "price": 3.10}]},
                  {"key": "spreads", "outcomes": [{"name": "Boston Celtics", "price": 1.92, "point": -7.5},
                                                  {"name": "New York Knicks", "price": 1.92, "point": 7.5}]}]},
              {"key": "draftkings", "markets": [
                  {"key": "spreads", "outcomes": [{"name": "Boston Celtics", "price": 1.91, "point": -7.5},
                                                  {"name": "New York Knicks", "price": 1.91, "point": 7.5}]}]}]}
    alt = {"id": "ev1", "bookmakers": [{"key": "draftkings", "markets": [{"key": "alternate_spreads", "outcomes": [
        {"name": "New York Knicks", "price": 1.25, "point": 15.5}, {"name": "New York Knicks", "price": 1.5, "point": 12.0}]}]}]}
    lg = nba_legs.legs({"main": [ev], "alts": [alt], "taken_at": "x"})
    knicks = lg[lg.selection == "New York Knicks +15.5"].iloc[0]
    main = lg[lg.selection == "New York Knicks +7.5"].iloc[0]
    assert abs(main.p_use - 0.5) < 0.01                               # fair main line ~ 50%
    assert 0.70 < knicks.p_use < 0.80                                  # +8 points of cushion at sigma 13.6
    assert not (lg.selection == "New York Knicks +12.0").any()          # whole numbers skipped
    assert set(lg.book) == {"draftkings"}                               # only bet books become legs


def test_calibration_tables_found_from_any_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                       # as on Railway: not the repo folder
    t = cal.load_all()
    assert t is not None and set(t.sport) == {"NHL", "NBA"}
    assert "calibration_data" in str(cal.table_path("calibration_nba.csv"))


def test_near_misses_explain_empty_days():
    legs = _legs(8)
    legs["price"] = 1 / legs["p_use"] * 0.97              # every leg priced 3% worse than fair
    out = bp.build(legs, min_payout=300, value_tol={"NHL": 0.0, "NBA": 0.0})   # with the optional price gate on
    assert out["parlays"] == [] and out["near"]["positive_value"] == 0
    c = out["near"]["closest"][0]
    assert abs(c["value"] + 0.03) < 1e-9 and c["fair_american"] < c["american"] or c["value"] < 0


def test_every_game_counts_nhl_needs_model_at_least_market():
    legs = _legs(10)
    legs["price"] = 1 / legs["p_use"] * 0.95                  # every leg 5% worse than fair: no price gate any more
    legs["p_model"] = legs["p_use"]
    legs.loc[legs.sport == "NHL", "p_model"] = legs.loc[legs.sport == "NHL", "p_market"] - 0.01   # model below market
    q = bp.qualifying(legs, ("draftkings", "bovada"))
    assert set(q.sport) == {"NBA"}                            # NHL legs fail the model gate, NBA legs all count
    legs["p_model"] = legs["p_market"] + 0.01
    q = bp.qualifying(legs, ("draftkings", "bovada"))
    assert q.game_id.nunique() == 10                          # every game takes part
    strict = bp.qualifying(legs, ("draftkings", "bovada"), value_tol={"NHL": 0.0, "NBA": 0.0})
    assert strict.empty                                       # the optional price gate still works
    assert len({c["home"] for c in bp.near_misses(legs)["closest"]}) == len(bp.near_misses(legs)["closest"])
