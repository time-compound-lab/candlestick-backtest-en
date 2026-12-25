"""Measure U.S. stocks together to get many more cases.

The benchmark is buying the other stocks on the same day.
Patterns show up in many stocks on the same day, so the dates of all stocks are shifted together.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import candles as C, data, measure as M

OUT = Path(__file__).resolve().parent / "results"


def panel():
    a = pd.read_csv(data.HERE / "us_stocks_2013_2018.csv", parse_dates=["date"]).dropna()
    days = pd.DatetimeIndex(sorted(a.date.unique()))
    keep = {}
    for name, g in a.groupby("Name"):
        g = g.set_index("date")[["open", "high", "low", "close"]]
        if len(g) == len(days):                       # only stocks with prices for the whole period
            keep[name] = g
    return days, keep


def excess(keep, n):
    """(stock x day) tables: the raw return, and the return minus that day's average over all stocks"""
    raw = np.array([M.forward(g, n).to_numpy()[M.usable(g)] for g in keep.values()])
    return raw, raw - raw.mean(axis=0)


def stat(S, raw, R):
    """S marks (stock x day). The calendar is a ring, and all stocks are shifted together."""
    k = int(S.sum())
    if k == 0:
        return dict(count=0)
    f = np.fft.irfft((np.fft.rfft(R, axis=1) * np.conj(np.fft.rfft(S.astype(float), axis=1))).sum(axis=0), R.shape[1]) / k
    f = M.far(f)
    return dict(count=k, days=int(S.any(axis=0).sum()), diff=f[0], se=f[1:].std(), z=f[0] / f[1:].std(),
                p=(np.abs(f[1:]) >= abs(f[0]) - 1e-12).mean(), win=(raw[S] > 0).mean() * 100, base_win=(raw > 0).mean() * 100)


if __name__ == "__main__":
    days, keep = panel()
    print(len(keep), "stocks", len(days), "days", days[0].date(), days[-1].date())
    sig = {k: C.all_patterns(g) for k, g in keep.items()}
    rows = []
    for n in M.HORIZONS:
        raw, R = excess(keep, n)
        for p in C.SAYS_ALL:
            S = np.array([sig[k][p].to_numpy()[M.usable(keep[k])] for k in keep])
            rows.append(dict(pattern=p, says=C.SAYS_ALL[p], n=n, **stat(S, raw, R)))
        print(n, raw.shape)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "stocks.csv", index=False)
    w = t[t.n == 5].set_index("pattern").drop(columns=["n"])
    for n in (1, 10, 20):
        w[f"d{n}"] = t[t.n == n].set_index("pattern")["diff"]
        w[f"p{n}"] = t[t.n == n].set_index("pattern").p
    print(w.round(3).to_string())
