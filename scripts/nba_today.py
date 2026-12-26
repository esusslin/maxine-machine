"""What would the Big Parlay pick right now for the NBA games left today? (about 5 odds credits)

  cd /Users/emmetsusslin/dev/maxine-machine && source .venv/bin/activate && PYTHONPATH=src python scripts/nba_today.py

Prints, per game, the best legs at 55%+ chance: fair price (Pinnacle no-vig), DraftKings and Bovada prices,
and value (chance x price - 1; positive = the book pays more than fair). Then the best 2- and 3-leg parlays
under the Big Parlay rules (Safest and Mixed, DraftKings and DraftKings + Bovada), payout floor +100.
Paper only: nothing is recorded.
"""
import json

import pandas as pd
from dotenv import load_dotenv

load_dotenv(".env")

from maxine import bigparlay as bp, calibration as cal, nba_legs  # noqa: E402

snap = nba_legs.pull()
print(f"NBA games left today: {snap['games']} (credits left: {snap['credits_remaining']})")
lg = nba_legs.legs(json.load(open(snap["path"])))
if lg.empty:
    raise SystemExit("no NBA legs priced (games may have started)")
lg = cal.apply(cal.load_all(), lg, bin_col="p_model")
am = bp.decimal_to_american
for (gid, home, away, start), g in lg.groupby(["game_id", "home", "away", "start_utc"]):
    t = pd.Timestamp(start).tz_convert("America/Los_Angeles")
    print(f"\n=== {away} @ {home}, {t:%-I:%M %p} PT ===")
    piv = g.pivot_table(index=["selection", "p_use"], columns="book", values="price").reset_index()
    vals = []
    for b in ("draftkings", "bovada"):
        if b in piv:
            piv[b + "_val"] = piv["p_use"] * piv[b] - 1
            vals.append(b + "_val")
    piv["best"] = piv[vals].max(axis=1)
    for r in piv[piv.p_use >= 0.55].sort_values("best", ascending=False).head(8).itertuples():
        dk = am(r.draftkings) if "draftkings" in piv and r.draftkings == r.draftkings else "-"
        bv = am(r.bovada) if "bovada" in piv and r.bovada == r.bovada else "-"
        print(f"  {r.selection:34s} chance {r.p_use:5.1%}  fair {am(1 / r.p_use):>6}  DK {dk:>6}  Bovada {bv:>6}  "
              f"value {r.best:+.1%}")
print("\nBig Parlay rules, 2-3 legs (only 3 games left), pays at least +100:")
for books in (("draftkings",), ("draftkings", "bovada")):
    for name, mins in bp.STYLES.items():
        out = bp.build(lg, books=books, min_p=mins, min_payout=100, sizes=range(2, 4))
        label = f"  {name:6s} at {' + '.join(books)}:"
        if not out["parlays"]:
            n = out.get("near") or {}
            print(f"{label} none ({n.get('at_min_chance', 0)} legs at the minimum chance, "
                  f"{n.get('positive_value', 0)} pay more than fair)")
        for p in out["parlays"]:
            print(f"{label} {p['size']} legs, hit {p['p_hit']:.0%}, pays {p['prices']}: "
                  + " | ".join(l["selection"] for l in p["legs"]))
