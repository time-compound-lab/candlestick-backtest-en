import random

rng = random.Random(3)
# 500 days of random returns (%)
ret = [rng.gauss(0.05, 2.0) for _ in range(500)]
# the 14 days the pattern appeared
days = sorted(rng.sample(range(500), 14))


def average(shift):
    """average with the pattern days moved by shift"""
    got = [ret[(d + shift) % 500] for d in days]
    return sum(got) / len(got)


usual = sum(ret) / len(ret)
real = average(0) - usual
fake = [average(k) - usual for k in range(1, 500)]
far = sum(abs(f) >= abs(real) for f in fake)
share = far / len(fake) * 100
square = sum(f * f for f in fake) / len(fake)
width = square ** 0.5
print(f"difference: {real:+.2f} points")
print(f"luck band: ±{1.96 * width:.2f} points")
print(f"worlds at least this far out: {share:.0f}%")
