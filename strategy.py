"""Turn patterns into trades (Chapter 11): look-ahead cheating, costs, and buy-and-hold."""
from pathlib import Path
import numpy as np
import pandas as pd
import candles as C, data, measure as M

OUT = Path(__file__).resolve().parent / "results"


def three_entries(df, sig, n=5):
    """Pretend to buy the same pattern at three different prices."""
    out = df.close.shift(-n)
    ok = M.usable(df)
    s = sig.to_numpy() & ok
    r = {"same day's open (sees the future)": out / df.open - 1, "same day's close": out / df.close - 1, "next day's open": out / df.open.shift(-1) - 1}
    return {k: ((v[s].mean() - v[ok].mean()) * 100, (v[s] > 0).mean() * 100) for k, v in r.items()}


def follow(df, sig, n=5, cost=0.0):
    """Buy at the open after any buy pattern; sell at the close n days after the last one. cost is one way, as a fraction. Returns growth of 1."""
    hold = sig.rolling(n).max().shift(1).fillna(0).to_numpy() > 0      # are we holding on that day?
    o, c = df.open.to_numpy(), df.close.to_numpy()
    w, out, trades = 1.0, np.ones(len(df)), 0
    for t in range(1, len(df)):
        if hold[t]:
            if not hold[t - 1]:
                w *= c[t] / o[t] * (1 - cost)
                trades += 1
            else:
                w *= c[t] / c[t - 1]
            if t + 1 == len(df) or not hold[t + 1]:
                w *= 1 - cost
        out[t] = w
    return pd.Series(out, df.index), trades, hold.mean()


def follow_luck(df, sig, n=5, step=12):
    """Shift the pattern dates in steps of step days and make the same trades: final growth in each world (no costs)."""
    s = sig.to_numpy()
    return np.array([follow(df, pd.Series(np.roll(s, k), df.index), n)[0].iloc[-1] for k in range(M.NEAR, len(s) - M.NEAR, step)])


if __name__ == "__main__":
    ent, fol, luck = [], [], []
    for m in ("nikkei", "sp500", "spy"):
        d = data.load(m)
        P = C.all_patterns(d)
        for p in ("Long white candle", "Bullish engulfing", "Hammer", "Bearish engulfing", "Triple top"):
            for k, (x, w) in three_entries(d, P[p]).items():
                ent.append(dict(market=m, pattern=p, entry=k, diff=x, win=w))
        yrs = (d.index[-1] - d.index[0]).days / 365.25
        buy = P[[p for p in P if C.SAYS_ALL[p] > 0]].any(axis=1)
        bh = d.close.iloc[-1] / d.close.iloc[0]
        w = follow_luck(d, buy)
        luck.append(dict(market=m, worlds=len(w), low=np.quantile(w, .025), mid=np.median(w), high=np.quantile(w, .975)))
        for cost in (0, 0.0005, 0.001):
            w, tr, frac = follow(d, buy, 5, cost)
            fol.append(dict(market=m, cost=cost * 100, times=w.iloc[-1], cagr=(w.iloc[-1] ** (1 / yrs) - 1) * 100, trades=tr, held=frac * 100,
                            bh=bh, bh_cagr=(bh ** (1 / yrs) - 1) * 100, years=yrs, dd=(w / w.cummax() - 1).min() * 100,
                            bh_dd=(d.close / d.close.cummax() - 1).min() * 100))
    d = data.load("nikkei")                                # again from 2002, when the opens can be trusted (Section 2.4)
    P = C.all_patterns(d)
    buy = P[[p for p in P if C.SAYS_ALL[p] > 0]].any(axis=1).loc["2002":]
    d = d.loc["2002":]
    w = follow_luck(d, buy)
    pd.DataFrame([dict(times=follow(d, buy)[0].iloc[-1], bh=d.close.iloc[-1] / d.close.iloc[0], worlds=len(w), low=np.quantile(w, .025), mid=np.median(w), high=np.quantile(w, .975))]).to_csv(OUT / "follow_2002.csv", index=False)
    a, b = pd.DataFrame(ent), pd.DataFrame(fol)
    a.to_csv(OUT / "entries.csv", index=False)
    b.to_csv(OUT / "follow.csv", index=False)
    pd.DataFrame(luck).to_csv(OUT / "follow_luck.csv", index=False)
    print(pd.DataFrame(luck).round(2).to_string())
    print(a.round(2).to_string(), "\n", b.round(2).to_string())
