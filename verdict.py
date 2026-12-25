"""Give each pattern a verdict from its 5-day difference and its luck band (1.96 standard errors each way).

As taught   : the band around the difference excludes 0, and the direction matches the textbooks
Opposite    : the band excludes 0, but the direction is the reverse
No edge seen: the band includes 0 and is no wider than WIDE each way (any edge left would usually vanish into costs)
Can't tell  : the band includes 0 and is wider than that (not enough cases)
"""
from pathlib import Path
import pandas as pd

OUT = Path(__file__).resolve().parent / "results"
WIDE = 0.2        # in %. A rough round-trip cost: fees, spread, slippage


def verdict(diff, se, says):
    if not se or pd.isna(se):
        return "Can't tell"
    half = 1.96 * se
    if abs(diff) > half:
        return "As taught" if diff * says > 0 else "Opposite"
    return "No edge seen" if half <= WIDE else "Can't tell"


if __name__ == "__main__":
    a = {m: pd.read_csv(OUT / f"{m}.csv").query("n == 5").set_index("pattern") for m in ("nikkei", "sp500", "spy", "stocks", "japan")}
    t = pd.DataFrame({m: [verdict(r.get("diff"), r.se if r["count"] >= 10 else None, r.says) for _, r in d.iterrows()] for m, d in a.items()}, index=a["stocks"].index)
    for m, d in a.items():
        t[f"{m}_n"], t[f"{m}_d"], t[f"{m}_h"] = d["count"], d["diff"], 1.96 * d.se
    t.to_csv(OUT / "verdicts.csv")
    print(t.round(2).to_string())
    for m in a:
        print(m, "42:", t[m].value_counts().to_dict(), "40:", t[m].iloc[:40].value_counts().to_dict())
