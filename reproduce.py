"""Recompute the main results and comparisons of the paper from the squared errors per block.

usage: python reproduce.py        (needs numpy only, takes about a minute)

results/block_errors.csv holds, for every test, block of 3 degrees, range of distance,
band of latitude, ocean and cruise, the number of points and the sum of the squared
errors before and after the regional depth is replaced. Intervals are 95 % bootstrap
intervals over blocks.
"""
import csv

import numpy as np

T = list(csv.DictReader(open("results/block_errors.csv")))
col = lambda k, t=str: np.array([t(r[k]) for r in T])
test, comp, half, cruise, ocean = (col(k) for k in ("test", "comparison", "half", "cruise", "ocean"))
block, d0, south, n = (col(k, int) for k in ("block", "distance_from", "lat_from", "n"))
before, after = col("sse_before", float), col("sse_after", float)


def show(text, z, draws=20000):
    u, i = np.unique(block[z], return_inverse=True)
    a, b, m = (np.bincount(i, v[z]) for v in (before, after, n))
    g = np.random.default_rng(0)
    h = []
    for _ in range(draws // 1000):
        w = g.multinomial(len(u), np.ones(len(u)) / len(u), 1000)
        h.append(100 * (1 - np.sqrt((w @ b) / (w @ a))))
    lo, hi = np.quantile(np.concatenate(h), [.025, .975])
    ci = f"[{lo:5.1f}, {hi:5.1f}]" if len(u) >= 10 else "(fewer than 10 blocks)"
    print(f"  {text:34} blocks {len(u):4}  RMSE {np.sqrt(a.sum() / m.sum()):6.1f} -> {np.sqrt(b.sum() / m.sum()):6.1f} m  {100 * (1 - np.sqrt(b.sum() / a.sum())):6.1f} % {ci}")


far = d0 >= 25
for name, base in (("Public test set, half B", (test == "public") & (half == "B")), ("Blind test", test == "blind"), ("New cruises", test == "cruises")):
    print("\n" + name)
    main = base & (comp == "mean_main")
    show("main result, 25-400 km", main & far)
    show("10-25 km", main & (d0 == 10))
    show("25-50 km", main & (d0 == 25))
    show("50-400 km", main & (d0 >= 50))
    show("UON, 25-400 km", base & (comp == "uon_main") & far)
    show("plain U-Net, first training", base & (comp == "mean_plain1") & far)
    show("plain U-Net, second training", base & (comp == "mean_plain2") & far)
    for o in ("Indian", "Pacific", "Atlantic", "Southern"):
        show(f"without the {o} Ocean", main & far & (ocean != o))
    if name == "New cruises":
        show("without cruise SO308/1", main & far & (cruise != "SO308/1"))
        for c in np.unique(cruise[main]):
            show(c, main & far & (cruise == c))

# the published mean with other sources of the regional depth, and with networks trained in other ways
OTHER = (("interpolation", "interpolation"), ("spline", "spline"), ("kriging", "kriging"), ("regression kriging", "regression_kriging"), ("boosted trees", "trees"))
TRAIN = (("plain U-Net, soundings hidden", "plain"), ("smooth map, soundings hidden", "smooth_hidden"), ("wide map, nothing hidden", "standard"),
         ("smooth map, nothing hidden", "smooth_nothing_hidden"), ("soundings, nothing hidden", "nothing_hidden"), ("plain U-Net without circles", "no_circles"))
for name, base in (("half B", (test == "public") & (half == "B")), ("blind test", test == "blind"), ("new cruises", test == "cruises"),
                   ("new cruises without SO308/1", (test == "cruises") & (cruise != "SO308/1"))):
    print(f"\nComparisons beyond 25 km, {name}")
    for text, c in OTHER + tuple((f"{a}, {i}", f"{b}{i}") for a, b in TRAIN for i in (1, 2)):
        z = base & far & (comp == "mean_" + c)
        if z.any():
            show(text, z)

for name in ("public", "blind"):
    print(f"\nBy latitude, {name} test" + (" (both halves)" if name == "public" else ""))
    for s, e in ((-75, -60), (-60, -40), (-40, -20), (-20, 0), (0, 20), (20, 60), (60, 75)):
        show(f"{s} to {e}", (test == name) & (comp == "mean_main") & far & (south == s))
