"""NHL calibration replay: grade every moneyline and puck-line leg of past games, walk-forward.

  python -m maxine.calibration_replay            # writes reports/calibration_nhl.csv and prints the table

Honesty rules (nba-model/docs/BIG_PARLAY_PLAN.md, audit items 1-2):
  - Moneyline: winprob.walk_forward, bet-time features only (no actual starting goalie). Season S is predicted
    by a model fit on earlier seasons and calibrated on earlier seasons' out-of-sample predictions.
  - Puck lines: goals.walk_forward score grid; each line's Platt calibration for season S is fit ONLY on
    out-of-sample predictions of seasons before S (the live line_calibrators use all seasons, which would
    leak here).
  - The first test season has no earlier out-of-sample data to calibrate on: it is the warm-up, graded
    but excluded from the buckets.
  - Graded from final scores; no odds needed. Buckets judge the model's calibrated chance (p_model); the
    live p_use also blends in the market, which historical alternate lines cannot be replayed with.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from maxine import calibration, features
from maxine.models import goals, winprob

FIRST_TEST = 20222023
HOME_LINES = (-4.5, -3.5, -2.5, -1.5, 1.5, 2.5, 3.5, 4.5)


def graded_legs(con) -> pd.DataFrame:
    games = goals.game_outcomes(con)
    rows = []
    # moneyline
    feats = [f for f in features.FEATURES if f != features.ACTUAL_GOALIE]
    p_ml, _ = winprob.walk_forward(features.game_features(con), first_test_season=FIRST_TEST, features=feats)
    g = games[games.game_id.isin(p_ml)]
    for r in g.itertuples():
        p = float(p_ml[r.game_id])
        rows.append((r.season, r.game_id, "moneyline", 0.0, "home", p, int(r.home_win)))
        rows.append((r.season, r.game_id, "moneyline", 0.0, "away", 1 - p, int(not r.home_win)))
    # puck lines: raw out-of-sample chance per line, then season-by-season Platt from earlier seasons only
    lam, models = goals.walk_forward(con, first_test_season=FIRST_TEST)
    g = games.merge(lam, on=["game_id", "season"])
    raw = []
    for r in g.itertuples():
        pr = goals.price(models[int(r.season)], r.lam_h, r.lam_a)
        M = r.home_score - r.away_score
        for h in HOME_LINES:
            c, l_, _ = goals.prob_spread(pr, h)
            raw.append((r.season, r.game_id, h, c / (c + l_), int(M + h > 0)))
    raw = pd.DataFrame(raw, columns=["season", "game_id", "h", "p_raw", "y"])
    for season in sorted(raw.season.unique()):
        cur = raw[raw.season == season]
        prior = raw[raw.season < season]
        for h, grp in cur.groupby("h"):
            pri = prior[prior.h == h]
            ab = goals._platt(pri.p_raw, pri.y) if len(pri) >= 500 else None
            for r in grp.itertuples():
                p = goals.apply_cal(r.p_raw, ab)
                rows.append((season, r.game_id, "puck line", h, "home", p, r.y))
                rows.append((season, r.game_id, "puck line", -h, "away", 1 - p, 1 - r.y))
    df = pd.DataFrame(rows, columns=["season", "game_id", "market", "line", "side", "p", "won"])
    df["sport"] = "NHL"
    return df


def run(con) -> pd.DataFrame:
    legs = graded_legs(con)
    warm = legs.season.min()
    scored = legs[legs.season > warm]
    table = calibration.buckets(scored)
    # stability: each bucket's gap per season (a trusted bucket should not hide one bad season)
    sc = scored.copy()
    sc["p_lo"] = calibration._bin(sc["p"])
    per = sc.groupby(["market", "line", "p_lo", "season"]).agg(n=("won", "size"), gap=("won", "mean"),
                                                               mp=("p", "mean")).reset_index()
    per["gap"] = per["gap"] - per["mp"]
    worst = per[per.n >= 50].groupby(["market", "line", "p_lo"])["gap"].min().rename("worst_season_gap")
    table = table.merge(worst, on=["market", "line", "p_lo"], how="left")
    print(f"graded legs: {len(legs):,} (warm-up season {warm} excluded from buckets: {len(legs) - len(scored):,}); "
          f"scored seasons {sorted(scored.season.unique())}")
    return table


def main() -> None:
    from maxine.config import DB_PATH
    import duckdb
    con = duckdb.connect(str(sys.argv[1]) if len(sys.argv) > 1 else str(DB_PATH), read_only=True)
    table = run(con)
    out = "reports/calibration_nhl.csv"
    table.to_csv(out, index=False)
    table.to_csv("src/maxine/calibration_data/calibration_nhl.csv", index=False)   # the copy Railway ships
    show = table[table.p_lo >= 0.70].sort_values(["market", "line", "p_lo"])
    pd.set_option("display.width", 160)
    print(show.assign(mean_p=show.mean_p.round(3), hit=show.hit.round(3), gap=show.gap.round(3),
                      se=show.se.round(3), worst_season_gap=show.worst_season_gap.round(3)).to_string(index=False))
    print(f"\nwrote {out}; trusted buckets at 75%+: "
          f"{int(table[(table.p_lo >= 0.75) & table.trusted].shape[0])} of {int((table.p_lo >= 0.75).sum())}")


if __name__ == "__main__":
    main()
