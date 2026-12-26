"""How often did the benchmark (all qualifying stocks on the same day) rise on the days a pattern appeared? python japan_peer.py (needs TA-Lib)

base_win in japan.csv pools all days. The difference is measured against stocks on the same day, so this gives the win rate of that same benchmark.
"""
import numpy as np
import pandas as pd
import candles as C, japan as J, measure as M, stocks as U

SOLDIERS = 24                                           # position of Three white soldiers


def peer(S, r, E):
    """For each case, the share of that day's qualifying stocks that rose; then the average over cases."""
    up = (np.where(E, r, 0) > 0).sum(0) / np.maximum(E.sum(0), 1) * 100
    n = (S & E).sum(0)
    return (up * n).sum() / n.sum() if n.sum() else np.nan


if __name__ == "__main__":
    x = J.load()
    ok = J.eligible(x)
    sig, r = J.signals(x, ok), J.returns(x, 5)
    E = ok & ~np.isnan(r)
    rows = [dict(market="japan", pattern=p, count=int((sig[i] & E).sum()), win=(r[sig[i] & E] > 0).mean() * 100, peer_win=peer(sig[i], r, E)) for i, p in enumerate(C.SAYS_ALL)]
    days, keep = U.panel()
    raw, _ = U.excess(keep, 5)
    E = np.ones(raw.shape, bool)
    s = {k: C.all_patterns(g) for k, g in keep.items()}
    for p in C.SAYS_ALL:
        S = np.array([s[k][p].to_numpy()[M.usable(keep[k])] for k in keep])
        rows.append(dict(market="stocks", pattern=p, count=int(S.sum()), win=(raw[S] > 0).mean() * 100, peer_win=peer(S, raw, E)))
    import talib                                        # the soldiers by TA-Lib's rule too (Chapter 1)
    E, A = ok & ~np.isnan(r), np.zeros(ok.shape, bool)
    for i in np.flatnonzero(ok.any(1)):
        has = ~np.isnan(x["close"][i])
        A[i, has] = talib.CDL3WHITESOLDIERS(*[x[k][i][has].astype(float) for k in ("open", "high", "low", "close")]) > 0
    A &= E
    rows.append(dict(market="japan_talib", pattern=list(C.SAYS_ALL)[SOLDIERS], count=int(A.sum()), win=(r[A] > 0).mean() * 100, peer_win=peer(A, r, E)))
    t = pd.DataFrame(rows)
    t.to_csv(J.OUT / "japan_peer.csv", index=False)
    print(t.round(2).to_string())
