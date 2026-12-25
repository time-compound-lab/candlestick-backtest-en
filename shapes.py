"""Sample shapes, one (open, high, low, close) per candle. Running this file checks that each sample triggers the book's own rule."""
import pandas as pd
import candles as C

FALL = {   # shapes that follow a decline (previous close = 0)
    "Hammer": [(-.6, -.15, -2.2, -.2)], "Inverted hammer": [(-.6, 1.4, -.65, -.2)],
    "Dragonfly doji": [(-.2, -.1, -2, -.15)], "Downtrend doji": [(-.3, .5, -1.1, -.25)],
    "Bullish engulfing": [(0, .2, -1.2, -1), (-1.3, .5, -1.5, .3)],
    "Bullish harami": [(0, .2, -2.2, -2), (-1.3, -.7, -1.5, -.9)],
    "Bullish harami cross": [(0, .2, -2.2, -2), (-1, -.5, -1.5, -.98)],
    "Piercing line": [(0, .2, -2.2, -2), (-2.4, -.5, -2.6, -.7)],
    "Tweezer bottom": [(0, .2, -1.3, -1), (-.9, 0, -1.3, -.2)],
    "In-neck line": [(0, .2, -2.2, -2), (-2.8, -1.9, -3, -2)],
    "Thrusting line": [(0, .2, -2.2, -2), (-2.7, -1.3, -2.9, -1.4)],
    "Three white soldiers": [(-.3, .9, -.5, .7), (.2, 1.8, 0, 1.6), (1.1, 2.7, .9, 2.5)],
    "Morning star": [(0, .2, -2.2, -2), (-2.6, -2.3, -3, -2.4), (-2.2, -.5, -2.4, -.7)],
    "Morning doji star": [(0, .2, -2.2, -2), (-2.6, -2.2, -3, -2.58), (-2.2, -.5, -2.4, -.7)],
    "Three inside up": [(0, .2, -2.2, -2), (-1.5, -.8, -1.7, -1), (-.9, .6, -1, .4)],
}
RISE = {   # shapes that follow an advance
    "Long white candle": [(0, 2.2, -.2, 2)],
    "Hanging man": [(.2, .65, -1.4, .6)], "Shooting star": [(.2, 2.2, .15, .6)], "Gravestone doji": [(.2, 2, .1, .15)],
    "Bullish separating lines": [(.5, .7, -.7, -.5), (.5, 2.6, .4, 2.4)],
    "Advance block": [(0, 2, -.1, 1.9), (1.2, 2.7, 1, 2.4), (2.1, 3.4, 2, 2.7)],
    "Deliberation": [(0, 1.1, -.1, 1), (.8, 3, .7, 2.9), (2.9, 3.5, 2.7, 3.2)],
    "Three gaps up": [(.2, 1, .1, .9), (1.3, 2.1, 1.2, 2), (2.4, 3.2, 2.3, 3.1), (3.5, 4.3, 3.4, 4.2)],
    "Rising three methods": [(0, 2.4, -.2, 2.2), (1.9, 2.1, 1.4, 1.6), (1.6, 1.8, 1.1, 1.3), (1.3, 1.5, .8, 1), (1.1, 3, 1, 2.8)],
    "Upside tasuki gap": [(0, 1, -.1, .9), (1.5, 2.5, 1.3, 2.3), (2, 2.1, 1.1, 1.2)],
}
MIRROR = {"Long black candle": "Long white candle", "Uptrend doji": "Downtrend doji", "Bearish engulfing": "Bullish engulfing", "Bearish harami": "Bullish harami",
          "Bearish harami cross": "Bullish harami cross", "Dark cloud cover": "Piercing line", "Tweezer top": "Tweezer bottom", "Three black crows": "Three white soldiers",
          "Evening star": "Morning star", "Evening doji star": "Morning doji star", "Three inside down": "Three inside up", "Bearish separating lines": "Bullish separating lines",
          "Three gaps down": "Three gaps up", "Falling three methods": "Rising three methods", "Downside tasuki gap": "Upside tasuki gap"}


def flip(bars):
    return [(-o, -l, -h, -c) for o, h, l, c in bars]


def shape(name):
    """(candles, +1 if the lead-in rises or -1 if it falls)"""
    if name in FALL:
        return FALL[name], -1
    if name in RISE:
        return RISE[name], 1
    b, d = shape(MIRROR[name])
    return flip(b), -d


def example(name, lead=14):
    """Prices with a lead-in added, ready for the rules"""
    bars, d = shape(name)
    pre = [(-d * (.8 * k + 1), 0, 0, -d * .8 * k) for k in range(lead - 1, -1, -1)]
    pre = [(o, max(o, c) + .3, min(o, c) - .3, c) for o, _, _, c in pre]
    return pd.DataFrame([[100 + v for v in b] for b in pre + bars], columns=["open", "high", "low", "close"]).round(6)


if __name__ == "__main__":
    for p in C.SAYS:
        ok = C.patterns(example(p))[p].iloc[-1]
        if not ok:
            print("sample not detected:", p)
    print(len(C.SAYS), "samples checked")
