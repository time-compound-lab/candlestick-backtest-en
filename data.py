"""Read the CSV files in data/. Every table ends up with the columns date, open, high, low, close."""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent / "data"


def clean(d):
    d = d.rename(columns=str.lower)
    d["date"] = pd.to_datetime(d["date"], format="mixed").dt.normalize()
    d = d.set_index("date").sort_index()[["open", "high", "low", "close"]]
    d = d.astype(float).dropna(subset=["close"])
    return d[~d.index.duplicated()]


def join(old, new):
    """Append to the old table only the days the new one adds."""
    return pd.concat([old, new[new.index > old.index[-1]]])


def raw(name):
    m = pd.read_csv(HERE / "markets_2000_2026.csv")
    if name == "nikkei":
        return join(clean(pd.read_csv(HERE / "n225_1965_2023.csv")), clean(m[m.symbol == "^N225"]))
    if name == "sp500":
        return join(clean(pd.read_csv(HERE / "spx_1927_2024.csv")), clean(m[m.symbol == "^GSPC"]))
    if name == "spy":
        return clean(pd.read_csv(HERE / "spy_2006_2026.csv"))
    raise ValueError(name)


START = {"nikkei": "1988-04-08", "sp500": "2008-01-01", "spy": "2008-01-01"}   # from where the opens can be trusted (Chapter 2)
NAME = {"nikkei": "Nikkei 225", "sp500": "S&P 500", "spy": "SPY"}


def load(name):
    return raw(name).loc[START[name]:]
