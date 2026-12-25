"""Measure Japanese stocks together. python japan.py

Rules (fixed before looking at any result)
- Use only days the Tokyo market was open (at least 500 stocks traded)
- Use a stock only if it traded on each of the last 60 days with a median daily value of at least 100 million yen (no future information)
- Where a close jumps above 1.6x or below 0.6x in one day, treat it as a data flaw (an unadjusted split, say) and drop the days around it
  (dropping the 21 days before the jump does use future prices; it removes 589 of 4.96 million candles)
- The benchmark is every stock that qualified on the same day
- A second benchmark is the stocks with a similar 10-day return on the same day (same tenth)
"""
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
import candles as C, data, measure as M

OUT = Path(__file__).resolve().parent / "results"
CACHE = data.HERE / "jp_panel.npz"
FIRST = "2001-01-01"
YEN = 1e8


def build():
    """Build the (stock x day) tables from the CSV and cache them."""
    d = pd.read_csv(data.HERE / "jp_stocks_1999_2024.csv", usecols=["Date", "Ticker", "Open", "High", "Low", "Close", "Volume"])
    d = d[(d.Volume > 0) & (d.Date >= FIRST)].dropna()
    n = d.groupby("Date").size()
    d = d[d.Date.isin(n.index[n >= 500])]
    t = {c: d.pivot(index="Ticker", columns="Date", values=c) for c in ("Open", "High", "Low", "Close", "Volume")}
    x = {k.lower(): v.to_numpy() for k, v in t.items()}
    np.savez(CACHE, names=t["Close"].index.to_numpy(str), days=t["Close"].columns.to_numpy(str), **x)


def load():
    if not CACHE.exists():
        build()
    z = np.load(CACHE)
    return {k: z[k] for k in z.files}


def eligible(x):
    c = pd.DataFrame(x["close"].T)
    jump = c / c.shift()
    broken = (jump > 1.6) | (jump < 0.6)
    bad = (broken.rolling(60, min_periods=1).max().fillna(0) > 0) | (broken[::-1].rolling(22, min_periods=1).max()[::-1].fillna(0) > 0)
    money = c * x["volume"].T
    ok = (money.rolling(60).median() >= YEN) & ~bad          # one missing day out of 60 gives NaN, so the stock drops out
    ok.iloc[-max(M.HORIZONS) - 1:] = False
    return ok.to_numpy().T


def one(a):
    """Patterns for one stock. Days without trading are skipped."""
    o, h, l, c = a
    has = ~np.isnan(c)
    out = np.zeros((len(C.SAYS_ALL), len(c)), bool)
    g = pd.DataFrame(dict(open=o[has], high=h[has], low=l[has], close=c[has]))
    p = C.all_patterns(g)
    for i, k in enumerate(C.SAYS_ALL):
        out[i, has] = p[k].to_numpy()
    return np.packbits(out, axis=1)


def signals(x, ok):
    f = data.HERE / "jp_signals.npy"
    if f.exists():
        return np.load(f)
    use = np.flatnonzero(ok.any(axis=1))
    sig = np.zeros((len(C.SAYS_ALL), ) + ok.shape, bool)
    with Pool(8) as pool:
        for i, b in zip(use, pool.imap(one, [[x[k][i] for k in ("open", "high", "low", "close")] for i in use], 16)):
            sig[:, i] = np.unpackbits(b, axis=1, count=ok.shape[1]).astype(bool)
    sig &= ok
    np.save(f, sig)
    return sig


def returns(x, n):
    o, c = x["open"], x["close"]
    r = np.full(c.shape, np.nan)
    r[:, :-n] = (c[:, n:] / o[:, 1:c.shape[1] - n + 1] - 1) * 100
    return r


def groups(x, ok, look=10, k=10):
    """Within each day, split the stocks into k groups by their return over the last look days."""
    m = np.full(ok.shape, np.nan)
    m[:, look:] = x["close"][:, look:] / x["close"][:, :-look]
    q = pd.DataFrame(np.where(ok, m, np.nan)).rank(axis=0, pct=True).to_numpy()
    return np.where(np.isnan(q), -1, np.minimum((q * k).astype(float), k - 1e-9) // 1)


def minus_day(r, E):
    R = np.where(E, r, 0.0)
    return np.where(E, r - R.sum(0) / np.maximum(E.sum(0), 1), 0.0)


def minus_group(r, E, G):
    out = np.zeros(r.shape)
    for g in range(10):
        e = E & (G == g)
        out += minus_day(r, e)
    return out


class Tester:
    """Shift the dates of all stocks together, using only qualifying days."""
    def __init__(self, r, E, R):
        self.r, self.E, self.T = r, E, r.shape[1]
        self.fR, self.fE, self.R = np.fft.rfft(R, axis=1), np.fft.rfft(E.astype(float), axis=1), R
        self.base = (r[E] > 0).mean() * 100

    def __call__(self, S):
        S = S & self.E
        k = int(S.sum())
        if k == 0:
            return dict(count=0)
        i = S.any(axis=1)
        g = np.conj(np.fft.rfft(S[i].astype(float), axis=1))
        a = np.fft.irfft((self.fR[i] * g).sum(0), self.T)
        b = np.fft.irfft((self.fE[i] * g).sum(0), self.T)
        a, b = M.far(a), M.far(b)
        fake = (a[1:] / np.maximum(b[1:], 1))[b[1:] >= 0.3 * k]
        # Far shifts can only land on stocks that stayed in the pool for years, and those did slightly better than the rest.
        # So the shifted worlds centre a little above 0. That is not luck; the band is their spread around their own centre.
        diff = a[0] / k
        return dict(count=k, days=int(S.any(0).sum()), diff=diff, se=fake.std(), centre=fake.mean(), win=(self.r[S] > 0).mean() * 100,
                    base_win=self.base, p=(np.abs(fake - fake.mean()) >= abs(diff) - 1e-12).mean(), worlds=len(fake))


if __name__ == "__main__":
    x = load()
    ok = eligible(x)
    print("stocks", ok.any(1).sum(), "days", ok.any(0).sum(), x["days"][ok.any(0)][[0, -1]], "candles", ok.sum(), "average per day", ok.sum(0)[ok.any(0)].mean())
    sig = signals(x, ok)
    G = groups(x, ok)
    half = np.array([d < "2013-01-01" for d in x["days"]])
    rows = []
    for n in M.HORIZONS:
        r = returns(x, n)
        E = ok & ~np.isnan(r)
        t = Tester(r, E, minus_day(r, E))
        tg = Tester(r, E, minus_group(r, E, G)) if n == 5 else None
        for i, p in enumerate(C.SAYS_ALL):
            w = dict(pattern=p, says=C.SAYS_ALL[p], n=n, **t(sig[i]))
            if n == 5 and w["count"]:
                g = tg(sig[i])
                w |= dict(diff_like=g["diff"], se_like=g["se"], p_like=g["p"])
                S = sig[i] & E
                for h, name in ((half, "old"), (~half, "new")):
                    w[f"n_{name}"] = int(S[:, h].sum())
                    w[f"diff_{name}"] = t.R[:, h][S[:, h]].mean() if S[:, h].any() else np.nan
            rows.append(w)
        print(n, "ordinary win rate", t.base, "mean", r[E].mean(), "candles", E.sum(), flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "japan.csv", index=False)
    print(d[d.n == 5].drop(columns=["n", "base_win"]).round(3).to_string())
