import random

# how often each of the 33 patterns seen at least
# 10 times on the Nikkei 225 appeared
counts = [
    11, 11, 11, 14, 15, 18, 20, 22, 22, 23, 31,
    31, 35, 36, 36, 37, 44, 47, 51, 54, 56, 95,
    109, 118, 128, 131, 144, 174, 236, 387, 473,
    1141, 1217]
rng = random.Random(1)


def best_rate():
    """win rate of the luckiest of the 33 coins"""
    rates = []
    for n in counts:
        wins = sum(rng.random() < 0.523
                   for _ in range(n))
        rates.append(wins / n)
    return max(rates)


best = sorted(best_rate() for _ in range(2000))
print("median:", round(best[1000] * 100), "%")
over70 = sum(b >= 0.7 for b in best) / 20
over93 = sum(b >= 13 / 14 for b in best) / 20
print("70% or more:", round(over70), "%")
print("93% or more:", over93, "%")
