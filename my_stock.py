"""Measure your own stocks with the same yardstick as the book.

  python my_stock.py prices.csv          one stock (compared with that stock's ordinary days)
  python my_stock.py folder              a folder of CSV files, 10 stocks or more
                                         (compared with the other stocks on the same day)
  python my_stock.py folder 10           the last number: sell after how many trading days (1-20, default 5)
  python my_stock.py folder 5 --since 2026-12-24   count only patterns from that day on (Chapter 12)
  python my_stock.py --demo              try it on random prices (no data needed)

Each CSV needs the columns date, open, high, low, close. "Close/Last" and "$" signs are fine too.
Use split-adjusted prices.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import candles as C, measure as M
from verdict import verdict

COLS = {"close/last": "close", "adj open": "open", "adj high": "high", "adj low": "low"}


def read(path):
    d = pd.read_csv(path, encoding="utf-8-sig")
    d = d.rename(columns=lambda c: COLS.get(c.strip().lower(), c.strip().lower()))
    lack = [c for c in ("date", "open", "high", "low", "close") if c not in d]
    if lack:
        sys.exit(f"{path}: missing columns {lack}. Found {list(d.columns)}")
    d["date"] = pd.to_datetime(d["date"])
    d = d.set_index("date").sort_index()[["open", "high", "low", "close"]]
    d = d.apply(lambda s: pd.to_numeric(s.astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")).dropna()
    return d[~d.index.duplicated()]


def health(d, name):
    """Are the opens real? (Chapter 2)"""
    copy = (d.open / d.close.shift() - 1).abs().lt(1e-6).mean() * 100
    flat = ((d.high == d.low) & (d.open == d.close)).mean() * 100
    print(f"{name}: {len(d)} days, open = previous close {copy:.0f}%, all four prices equal {flat:.0f}%")
    if copy > 50 or flat > 20:
        print("  ! The opens may not be real. Engulfing and gap patterns cannot be measured")
    jump = d.close / d.close.shift()
    if ((jump > 1.6) | (jump < 0.6)).any():
        print("  ! Some day jumped above 1.6x or below 0.6x. Check that prices are split-adjusted")


def start(d, since):
    """First row to keep when measuring from the since date. M.usable drops the first 20 days, so keep 20 extra"""
    return 0 if since is None else max(0, d.index.searchsorted(since) - 20)


def single(d, n, since=None):
    P, k = C.all_patterns(d), start(d, since)            # judge patterns on all the data, then cut
    return {p: M.measure(d.iloc[k:], P[p].iloc[k:], n) for p in P}


def many(ds, n, since=None):
    """Line the stocks up in a (stock x day) table and subtract each day's average"""
    sig = [C.all_patterns(d).iloc[start(d, since):] for d in ds]
    ds = [d.iloc[start(d, since):] for d in ds]
    days = sorted(set().union(*[d.index for d in ds]))
    r = np.array([M.forward(d, n).where(M.usable(d)).reindex(days).to_numpy() for d in ds])
    E = ~np.isnan(r)
    R = np.where(E, r - np.nansum(r, axis=0) / np.maximum(E.sum(axis=0), 1), 0.0)
    sig = [s.reindex(days, fill_value=False) for s in sig]
    f = lambda a: np.fft.rfft(a.astype(float), axis=1)
    out = {}
    for p in C.SAYS_ALL:
        S = np.array([s[p].to_numpy() for s in sig]) & E
        k = int(S.sum())
        if k == 0:
            out[p] = dict(count=0)
            continue
        g = np.conj(f(S))
        a = M.far(np.fft.irfft((f(R) * g).sum(axis=0), len(days)))
        b = M.far(np.fft.irfft((f(E) * g).sum(axis=0), len(days)))
        fake = (a[1:] / np.maximum(b[1:], 1))[b[1:] >= 0.3 * k]
        out[p] = dict(count=k, diff=a[0] / k, se=np.sqrt((fake ** 2).mean()) if len(fake) else np.nan,
                      win=(r[S] > 0).mean() * 100, base_win=(r[E] > 0).mean() * 100)
    return out


def demo(k=30, days=2500):
    """Random prices that know nothing about patterns"""
    rng = np.random.default_rng(1)
    out = []
    for _ in range(k):
        w = np.exp(np.cumsum(rng.normal(0, 0.006, days * 8))).reshape(days, 8) * 1000
        out.append(pd.DataFrame(dict(open=w[:, 0], high=w.max(1), low=w.min(1), close=w[:, -1]), pd.bdate_range("2015-01-01", periods=days)))
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    args, since = sys.argv[1:], None
    if "--since" in args:
        i = args.index("--since")
        if i + 1 == len(args):
            sys.exit("--since needs a date after it, like 2026-12-24")
        since = pd.Timestamp(args[i + 1])
        del args[i:i + 2]
    n = int(args[1]) if len(args) > 1 else 5
    if not 1 <= n <= max(M.HORIZONS):
        sys.exit(f"The number of days must be from 1 to {max(M.HORIZONS)}")
    if args[0] == "--demo":
        ds = demo()
    else:
        src = Path(args[0])
        files = sorted(src.glob("*.csv")) if src.is_dir() else [src]
        ds = [read(f) for f in files]
        for d, f in zip(ds, files):
            health(d, f.name)
    ds = [d for d in ds if len(d) >= 120]
    if not ds:
        sys.exit("At least 120 days of prices are needed")
    if since is not None:
        ds = [d for d in ds if (d.index >= since).sum() >= 100]
        if not ds:
            sys.exit(f"Fewer than 100 days of prices since {since.date()}. Please wait a little longer")
    t = many(ds, n, since) if len(ds) >= 10 else single(ds[0], n, since)
    if 1 < len(ds) < 10:
        print("Fewer than 10 stocks, so only the first one is measured")
    base = next((v["base_win"] for v in t.values() if v["count"]), None)
    if base is None:
        sys.exit("No pattern appeared even once")
    print(f"\n{len(ds) if len(ds) >= 10 else 1} stock(s), {n} trading days later. Win rate on ordinary days {base:.1f}%")
    print("  count  win   diff    band  verdict       pattern")
    for p, v in t.items():
        if v["count"] >= 10:
            print(f"{v['count']:>7} {v['win']:>3.0f}% {v['diff']:>+6.2f} {'±%.2f' % (1.96 * v['se']):>7}  {verdict(v['diff'], v['se'], C.SAYS_ALL[p]):<12}  {p}")
        else:
            can = "Can't tell"
            print(f"{v['count']:>7} {'-':>4} {'-':>6} {'-':>7}  {can:<12}  {p}")
