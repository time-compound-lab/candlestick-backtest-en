"""Find candlestick patterns in daily open, high, low, close data.

There are 40 patterns. Each one is judged only from data known once that day's close is set.
The numbers behind the shapes are gathered under "Rules" below. Change them and rerun.
"""
import numpy as np
import pandas as pd

# ---- Rules (change them and rerun) ----
LONG = 1.5      # long body: at least 1.5 times the average body of the previous 10 days
SMALL = 0.5     # small body: at most 0.5 times that average
DOJI = 0.1      # doji: body at most 10% of the high-low range
TAIL = 2.0      # long shadow: at least twice the body
STUB = 0.1      # next to no shadow: at most 10% of the high-low range
TIE = 0.0005    # prices this close count as equal: 0.05%
TREND = 10      # days in the moving average that defines the trend


class Bars:
    """Open, high, low, close plus the quantities the rules use. The argument k means "k days ago"."""

    def __init__(self, df):
        self.df = df
        o, h, l, c = (df[x] for x in ("open", "high", "low", "close"))
        body = (c - o).abs()
        usual = body.rolling(10).mean().shift(1)      # average of the 10 days up to yesterday
        sma = c.rolling(TREND).mean()
        self.s = {
            "o": o, "h": h, "l": l, "c": c, "body": body, "range": h - l,
            "top": np.maximum(o, c), "bot": np.minimum(o, c),
            "up": h - np.maximum(o, c), "lo": np.minimum(o, c) - l,
            "white": c > o, "black": c < o,
            "long": body >= LONG * usual, "small": body <= SMALL * usual,
            "doji": (body <= DOJI * (h - l)) & (h > l),
            "rising": c > sma, "falling": c < sma,
        }

    def __call__(self, name, k=0):
        x = self.s[name]
        return x.shift(k, fill_value=False) if x.dtype == bool else x.shift(k)


def near(a, b):
    return (a - b).abs() <= TIE * b


def patterns(df):
    """Pattern name -> did the pattern complete on that day? (True/False columns)"""
    b = Bars(df)
    o, h, l, c = b("o"), b("h"), b("l"), b("c")
    o1, h1, l1, c1 = b("o", 1), b("h", 1), b("l", 1), b("c", 1)
    o2, h2, l2, c2 = b("o", 2), b("h", 2), b("l", 2), b("c", 2)
    W, K = (lambda k=0: b("white", k)), (lambda k=0: b("black", k))
    big, tiny = (lambda k=0: b("long", k)), (lambda k=0: b("small", k))
    doji = lambda k=0: b("doji", k)
    # trend up to the day before the pattern starts (for an n-candle pattern: close and average n days ago)
    dn, up = (lambda n: b("falling", n)), (lambda n: b("rising", n))
    long_lo = (b("lo") >= TAIL * b("body")) & (b("up") <= STUB * b("range")) & (h > l)
    long_up = (b("up") >= TAIL * b("body")) & (b("lo") <= STUB * b("range")) & (h > l)
    mid1, mid2 = (o1 + c1) / 2, (o2 + c2) / 2
    in1 = (b("top") <= b("top", 1)) & (b("bot") >= b("bot", 1)) & (b("body") < b("body", 1))
    in2 = (b("top", 1) <= b("top", 2)) & (b("bot", 1) >= b("bot", 2)) & (b("body", 1) < b("body", 2))
    gap_up = lambda k=0: b("l", k) > b("h", k + 1)       # gap: above the previous day's high
    gap_dn = lambda k=0: b("h", k) < b("l", k + 1)
    step_up = (c > c1) & (c1 > c2) & (o > o1) & (o < c1) & (o1 > o2) & (o1 < c2)
    step_dn = (c < c1) & (c1 < c2) & (o < o1) & (o > c1) & (o1 < o2) & (o1 > c2)
    three_w, three_k = W() & W(1) & W(2) & step_up, K() & K(1) & K(2) & step_dn
    star_dn = K(2) & big(2) & tiny(1) & (b("top", 1) < c2) & W() & (c > mid2)
    star_up = W(2) & big(2) & tiny(1) & (b("bot", 1) > c2) & K() & (c < mid2)
    hold_up = W(4) & big(4) & W() & (c > b("c", 4)) & tiny(3) & tiny(2) & tiny(1)
    hold_dn = K(4) & big(4) & K() & (c < b("c", 4)) & tiny(3) & tiny(2) & tiny(1)
    for k in (1, 2, 3):
        inside = (b("top", k) <= b("h", 4)) & (b("bot", k) >= b("l", 4))
        hold_up, hold_dn = hold_up & inside, hold_dn & inside
    P = {
        # one candle
        "Long white candle": W() & big(), "Long black candle": K() & big(),
        "Hammer": dn(1) & long_lo & ~doji(), "Hanging man": up(1) & long_lo & ~doji(),
        "Inverted hammer": dn(1) & long_up & ~doji(), "Shooting star": up(1) & long_up & ~doji(),
        "Dragonfly doji": dn(1) & long_lo & doji(), "Gravestone doji": up(1) & long_up & doji(),
        "Downtrend doji": dn(1) & doji(), "Uptrend doji": up(1) & doji(),
        # two candles
        "Bullish engulfing": dn(2) & K(1) & W() & (o <= c1) & (c >= o1) & (b("body") > b("body", 1)),
        "Bearish engulfing": up(2) & W(1) & K() & (o >= c1) & (c <= o1) & (b("body") > b("body", 1)),
        "Bullish harami": dn(2) & K(1) & big(1) & W() & tiny() & in1,
        "Bearish harami": up(2) & W(1) & big(1) & K() & tiny() & in1,
        "Bullish harami cross": dn(2) & K(1) & big(1) & doji() & in1,
        "Bearish harami cross": up(2) & W(1) & big(1) & doji() & in1,
        "Piercing line": dn(2) & K(1) & big(1) & W() & (o < c1) & (c > mid1) & (c < o1),
        "Dark cloud cover": up(2) & W(1) & big(1) & K() & (o > c1) & (c < mid1) & (c > o1),
        "Tweezer bottom": dn(2) & near(l, l1), "Tweezer top": up(2) & near(h, h1),
        "In-neck line": dn(2) & K(1) & big(1) & W() & (o < c1) & near(c, c1),
        "Thrusting line": dn(2) & K(1) & big(1) & W() & (o < c1) & (c > c1 * (1 + TIE)) & (c <= mid1),
        "Bullish separating lines": up(2) & K(1) & W() & big() & near(o, o1),
        "Bearish separating lines": dn(2) & W(1) & K() & big() & near(o, o1),
        # three to five candles
        "Three white soldiers": dn(3) & three_w, "Three black crows": up(3) & three_k,
        "Advance block": three_w & (b("body") < b("body", 1)) & (b("body", 1) < b("body", 2)) & (b("up") > b("up", 2)),
        "Deliberation": W() & W(1) & W(2) & big(1) & tiny() & (c > c1) & (c1 > c2) & (o >= c1 - 0.2 * b("body", 1)),
        "Morning star": dn(3) & star_dn & ~doji(1), "Evening star": up(3) & star_up & ~doji(1),
        "Morning doji star": dn(3) & star_dn & doji(1), "Evening doji star": up(3) & star_up & doji(1),
        "Three gaps up": gap_up() & gap_up(1) & gap_up(2), "Three gaps down": gap_dn() & gap_dn(1) & gap_dn(2),
        "Rising three methods": hold_up, "Falling three methods": hold_dn,
        "Upside tasuki gap": up(3) & W(2) & W(1) & gap_up(1) & K() & (o < c1) & (o > o1) & (c < o1) & (c > h2),
        "Downside tasuki gap": dn(3) & K(2) & K(1) & gap_dn(1) & W() & (o > c1) & (o < o1) & (c > o1) & (c < l2),
        "Three inside up": dn(3) & K(2) & big(2) & W(1) & in2 & W() & (c > o2),
        "Three inside down": up(3) & W(2) & big(2) & K(1) & in2 & K() & (c < o2),
    }
    return pd.DataFrame({k: v.fillna(False).astype(bool) for k, v in P.items()})


# what the textbooks say comes next (+1: up, -1: down)
SAYS = {
    "Long white candle": 1, "Long black candle": -1, "Hammer": 1, "Hanging man": -1, "Inverted hammer": 1, "Shooting star": -1,
    "Dragonfly doji": 1, "Gravestone doji": -1, "Downtrend doji": 1, "Uptrend doji": -1,
    "Bullish engulfing": 1, "Bearish engulfing": -1, "Bullish harami": 1, "Bearish harami": -1,
    "Bullish harami cross": 1, "Bearish harami cross": -1, "Piercing line": 1, "Dark cloud cover": -1,
    "Tweezer bottom": 1, "Tweezer top": -1, "In-neck line": -1, "Thrusting line": -1,
    "Bullish separating lines": 1, "Bearish separating lines": -1,
    "Three white soldiers": 1, "Three black crows": -1, "Advance block": -1, "Deliberation": -1, "Morning star": 1, "Evening star": -1,
    "Morning doji star": 1, "Evening doji star": -1, "Three gaps up": -1, "Three gaps down": 1,
    "Rising three methods": 1, "Falling three methods": -1, "Upside tasuki gap": 1, "Downside tasuki gap": -1,
    "Three inside up": 1, "Three inside down": -1,
}


def three_peaks(df, side=1, wing=5, tol=0.02, span=90):
    """Triple top (side=1) or triple bottom (side=-1). True on the day the close crosses the neckline.

    A peak (trough) is a day higher (lower) than the wing days on each side. We cannot know it is a peak
    until wing days later, so it is only used from then on.
    """
    x = (df.high if side > 0 else -df.low).to_numpy()
    y = (df.low if side > 0 else -df.high).to_numpy()
    c = side * df.close.to_numpy()
    out = np.zeros(len(df), bool)
    peaks = []
    armed = None                                     # (neckline, last valid day)
    for t in range(2 * wing, len(df)):
        p = t - wing
        if x[p] == x[p - wing:t + 1].max() and (not peaks or p - peaks[-1] >= wing):
            peaks.append(p)
            if len(peaks) >= 3:
                i, j, k = peaks[-3:]
                tops = x[[i, j, k]]
                if k - i <= span and np.ptp(tops) <= tol * abs(tops.mean()):
                    armed = (y[i:k + 1].min(), k + 30)
        if armed and t <= armed[1]:
            if c[t] < armed[0]:
                out[t] = True
                armed = None
    return pd.Series(out, df.index)


def all_patterns(df):
    p = patterns(df)
    p["Triple top"] = three_peaks(df, 1)
    p["Triple bottom"] = three_peaks(df, -1)
    return p


SAYS_ALL = {**SAYS, "Triple top": -1, "Triple bottom": 1}
