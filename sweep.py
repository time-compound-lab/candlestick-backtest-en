"""Change the rules of the hammer a little at a time and watch the answer move (Chapter 9)."""
from itertools import product
from pathlib import Path
import pandas as pd
import candles as C, data, measure as M

OUT = Path(__file__).resolve().parent / "results"


def hammers(df):
    """3 lower-shadow lengths x 3 upper-shadow limits x 2 body rules x 3 trend rules"""
    b = C.Bars(df)
    c = df.close
    flow = {"below 10-day average": c < c.rolling(10).mean(), "below 5 days ago": c < c.shift(5), "ignore": c > 0}
    for tail, stub, small, f in product((1.5, 2, 3), (0.1, 0.2, 0.3), (False, True), flow):
        s = (b("lo") >= tail * b("body")) & (b("up") <= stub * b("range")) & ~b("doji") & (df.high > df.low)
        s &= flow[f].shift(1, fill_value=False)
        if small:
            s &= b("small")
        yield dict(tail=tail, stub=stub, small=small, flow=f), s


if __name__ == "__main__":
    rows = []
    for m in ("nikkei", "sp500", "spy"):
        d = data.load(m)
        for k, s in hammers(d):
            rows.append(dict(market=m, **k, **M.measure(d, s, 5)))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "sweep_hammer.csv", index=False)
    for m, g in t.groupby("market", sort=False):
        print(m, len(g), "count", g["count"].min(), g["count"].max(), "diff", g["diff"].min().round(2), g["diff"].max().round(2),
              "positive", (g["diff"] > 0).sum(), "p<.05", (g.p < .05).sum(), "win rate", g.win.min().round(1), g.win.max().round(1))
        print(g.sort_values("diff").iloc[[0, 1, -2, -1]].round(3).to_string())
