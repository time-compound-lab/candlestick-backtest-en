"""Compare what happens after a pattern with what happens on ordinary days."""
import numpy as np
import pandas as pd

HORIZONS = (1, 5, 10, 20)
NEAR = 25          # shifts closer than this are not used (the pattern's own candles would leak into the return)


def forward(df, n):
    """Return in % from buying at the next day's open and selling at the close n trading days after the pattern."""
    return (df.close.shift(-n) / df.open.shift(-1) - 1) * 100


def usable(df):
    """Use only days with 20 days of future data and enough past data for the averages."""
    ok = np.zeros(len(df), bool)
    ok[20:len(df) - max(HORIZONS)] = True
    return ok


def far(x):
    """Keep the first value (shift 0 = the real one) and the shifts farther than NEAR days."""
    return np.concatenate([x[..., :1], x[..., NEAR + 1:x.shape[-1] - NEAR]], axis=-1)


def shifts(sig, ret):
    """Slide the marks by 1 day, 2 days, ... and recompute the average return on marked days each time.
    The first value is the real one. The calendar is joined into a ring, so the number of marks and their clustering never change."""
    f = np.fft.rfft(ret)
    g = np.fft.rfft(sig.astype(float))
    return far(np.fft.irfft(f * np.conj(g), len(ret)) / max(sig.sum(), 1))


def measure(df, sig, n):
    ok = usable(df)
    r = forward(df, n).to_numpy()[ok]
    s = np.asarray(sig)[ok]
    k = int(s.sum())
    if k == 0:
        return dict(n=n, count=0)
    fake = shifts(s, r) - r.mean()
    diff = fake[0]
    p = (np.abs(fake[1:]) >= abs(diff) - 1e-12).mean()
    return dict(n=n, count=k, mean=r[s].mean(), base=r.mean(), diff=diff, win=(r[s] > 0).mean() * 100,
                base_win=(r > 0).mean() * 100, sd=r[s].std(ddof=1) if k > 1 else np.nan, se=fake[1:].std(), p=p)
