"""Compute the numbers in Chapters 1, 2 and 5 that no other file writes out (run run_all.py first).

Writes "name,value" to results/text_numbers.csv.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import audit_data as A, candles as C, data, measure as M

OUT = Path(__file__).resolve().parent / "results"
rows = []


def put(name, value):
    rows.append(dict(name=name, value=value))


def days_of(d, P, ok, r, p):
    """Dates of a pattern and the return after 5 trading days"""
    for t, v in r[P[p].to_numpy() & ok].items():
        put(f"{p} {t.date()}", round(v, 2))


def best_worlds(P, ok, wins):
    """Best win rate among patterns seen at least 10 times. First value is real; the rest are shifted worlds"""
    S = [P[p].to_numpy()[ok] for p in P]
    return np.max([M.shifts(s, wins) for s in S if s.sum() >= 10], axis=0) * 100


def soldiers(d, ok, r):
    """Drop conditions from the three white soldiers (Section 1.5)"""
    o, c = d.open, d.close
    w = c > o
    three = w & w.shift(1, fill_value=False) & w.shift(2, fill_value=False) & (c > c.shift()) & (c.shift() > c.shift(2))
    inside = (o > o.shift()) & (o < c.shift()) & (o.shift() > o.shift(2)) & (o.shift() < c.shift(2))
    down = (c < c.rolling(10).mean()).shift(3, fill_value=False)
    for name, s in (("This book's rule", three & inside & down), ("Drop 'after a decline'", three & inside),
                    ("Drop 'opens inside the body'", three & down), ("Drop both", three)):
        s = s.to_numpy() & ok
        put(f"{name} count", int(s.sum()))
        put(f"{name} win", round((r[s] > 0).mean() * 100))


if __name__ == "__main__":
    d = data.load("nikkei")
    P, ok, r = C.all_patterns(d), M.usable(d), M.forward(d, 5)
    for p in ("Three white soldiers", "Advance block", "Morning star", "Three gaps down"):
        days_of(d, P, ok, r, p)
    soldiers(d, ok, r)
    w = {n: best_worlds(P, ok, (M.forward(d, n).to_numpy()[ok] > 0) * 1.0) for n in M.HORIZONS}
    top = w[5][0] - 1e-9
    put("shifted worlds", len(w[5]) - 1)
    put("worlds with best pattern at 93% or more", round((w[5][1:] >= top).mean() * 100, 1))
    put("also choosing the horizon", round((np.max(list(w.values()), axis=0)[1:] >= top).mean() * 100, 1))
    put("Nikkei days", len(d))
    put("days matched with FRED", len(A.closes(d, "fred_nikkei_close.csv", "NIKKEI225")[0]))

    s = data.raw("sp500")
    a = s.loc["1962":"1982-04-19"]                    # up to the last day with an open of 0
    put("share of white candles while opens were 0", round((a.close > a.open).mean() * 100, 1))
    for name, x in (("copied opens", s.loc["1984":"2005"]), ("since 2008", s.loc["2008":])):
        q = C.patterns(x)
        put(f"{name}: engulfing", int(q["Bullish engulfing"].sum() + q["Bearish engulfing"].sum()))
        put(f"{name}: days", len(x))
    for m, x in (("index", s), ("SPY", data.raw("spy"))):
        for day in ("2015-08-24", "2008-10-13"):
            i = x.index.get_loc(day)
            put(f"{m} gap {day}", round((x.open.iloc[i] / x.close.iloc[i - 1] - 1) * 100, 2))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "text_numbers.csv", index=False)
    print(t.to_string())
