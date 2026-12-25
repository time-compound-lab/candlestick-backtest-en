"""Measure two of the three survivors with the matching TA-Lib functions (Chapter 10). Needs TA-Lib.

TA-Lib's morning star does not exclude a doji in the middle, so we also measure what is left without those days.
"""
import numpy as np
import pandas as pd
import talib
import candles as C, japan as J, stocks as K, measure as M

MORE = {"Morning doji star": ("CDLMORNINGDOJISTAR", 1), "Downside tasuki gap": ("CDLTASUKIGAP", -1)}

if __name__ == "__main__":
    x = J.load(); ok = J.eligible(x); mine = J.signals(x, ok); r = J.returns(x, 5); E = ok & ~np.isnan(r)
    t = J.Tester(r, E, J.minus_day(r, E)); names = list(C.SAYS_ALL); rows = []

    def marks(f, sign):
        raw = np.zeros(ok.shape, bool)
        for i in np.flatnonzero(ok.any(1)):
            has = ~np.isnan(x["close"][i])
            raw[i, has] = getattr(talib, f)(*[x[k][i][has].astype(float) for k in ("open", "high", "low", "close")]) * sign > 0
        return raw & E

    def add(p, f, A, like):
        a = t(A)
        rows.append(dict(pattern=p, func=f, count=a["count"], diff=a["diff"], half=1.96 * a["se"], both=int((A & mine[names.index(like)]).sum())))

    for p, (f, sign) in MORE.items():
        add(p, f, marks(f, sign), p)
    star, doji = marks("CDLMORNINGSTAR", 1), marks("CDLMORNINGDOJISTAR", 1)
    add("Morning star and doji star overlap", "both", star & doji, "Morning doji star")
    add("Morning star without doji stars", "CDLMORNINGSTAR", star & ~doji, "Morning star")
    d = pd.DataFrame(rows); d.to_csv(J.OUT / "japan_talib_more.csv", index=False); print(d.round(3))
