# ============================================================================================
#  Module 7, session 7.6 — Does light measure activity?
#  Night light, compared with GDP, electricity, burnt gas and people
#  Part 1: made-up numbers; 2 to 7: REAL data (NASA and data-dz, World Bank, Ember, Global Carbon Budget, WorldPop, 2008 census)
#  Hicham Kebieche — University of Béjaïa          Python: NumPy
#  python lab_m7s06.py        all parts (one second);   python lab_m7s06.py 5    one part only
# ============================================================================================
import csv
import sys
import numpy as np


def f(v, k=2):
    v = 0.0 if abs(v) < 0.5 * 10.0**-k else v
    return f"{v:.{k}f}"


def row(v, k=2):
    return " ".join(f(a, k) for a in v)


# The data: LIT and EMPTY (light of the 69 wilayas, populated areas and areas without people), P (the country, by year), W (the people).
def read(name):
    L = list(csv.DictReader(open(name, encoding="utf-8")))
    return {c: [l[c] if c == "wilaya" else np.nan if l[c] == "NA" else float(l[c]) for l in L] for c in L[0]}


D, P, W = read("lights_wilayas.csv"), read("country.csv"), read("people.csv")
NAME, YEARS = W["wilaya"], np.arange(2012, 2026)
GDP, ELEC, FLARES, PEOPLE, CENSUS = (np.array(v) for v in (P["gdp"], P["electricity"], P["flaring"], W["population_2025"], W["census_2008"]))
LIT, EMPTY = (np.array(D[k]).reshape(14, 69).T for k in ("populated", "empty"))
LIGHT = LIT.sum(0) / 1000


# Yearly growth, in % (difference of logarithms); and the 95% interval of a correlation (Fisher's formula).
def growth(x):
    return 100 * np.diff(np.log(x))


def cor(x, y):
    return np.corrcoef(x, y)[0, 1]


def corr(name, x, y):
    r, n = cor(x, y), len(x)
    i = [np.tanh(np.arctanh(r) + s / np.sqrt(n - 3)) for s in (-1.96, 1.96)]
    print(f"{name}: correlation {f(r)}; interval {f(i[0])} to {f(i[1])} ({n} points)")


# A line: constant, slope, robust standard error of the slope, R2.
def line(x, y):
    d, n = x - np.mean(x), len(x)
    b = np.sum(d * y) / np.sum(d**2)
    a = np.mean(y) - b * np.mean(x)
    return a, b, np.sqrt(np.sum(d**2 * (y - a - b * x)**2) * n / (n - 2)) / np.sum(d**2), cor(x, y)**2


# By hand: a correlation of three points; then two noisy measurements of the same growth, and their best mean.
def part1():
    g, l = np.array([1.0, 2, 3]), np.array([2.0, 3, 7])
    print(f"GDP 1 2 3, light 2 3 7: sum of products {f(np.sum((g - 2) * (l - 4)), 0)}, correlation {f(cor(g, l), 3)}, slope {f(line(g, l)[1], 1)}")
    v = np.array([1.0, 4])
    w = (1 / v) / np.sum(1 / v)
    print(f"two measurements, 3 and 5, with variances 1 and 4: weights {row(w, 1)}; mean {f(np.sum(w * [3, 5]), 1)}; variance {f(np.sum(w**2 * v), 1)}")


# Levels: everything that rises looks alike.
def part2():
    l, g, e = np.log(LIGHT), np.log(GDP), np.log(ELEC)
    k = ~np.isnan(e)
    print(f"light and GDP: {f(cor(l, g), 3)}; light and electricity: {f(cor(l[k], e[k]), 3)}; light and the number of the year: {f(cor(l, YEARS), 3)}")
    print(f"2012 to 2025: light {f(100 * (LIGHT[13] / LIGHT[0] - 1), 1)}%, GDP {f(100 * (GDP[13] / GDP[0] - 1), 1)}%; ratio of the growths {f((l[13] - l[0]) / (g[13] - g[0]))}")


# Growth: are the good years of one the good years of the other?
def part3():
    l, g, e = growth(LIGHT), growth(GDP), growth(ELEC)
    k, s = ~np.isnan(e), YEARS[1:] != 2020
    print("light:", row(l, 1))
    print("GDP:", row(g, 1))
    print("electricity, up to 2024:", row(e[k], 1))
    corr("light and GDP", l, g)
    corr("light and GDP, without 2020", l[s], g[s])
    corr("light and electricity", l[k], e[k])
    corr("electricity and GDP", e[k], g[k])
    b = line(g, l)
    print(f"one more point of GDP: {f(b[1])} point of light (standard error {f(b[2])}); R2 {f(b[3])}")


# Burnt gas: does the light without people follow the emissions of the flares?
def part4():
    v = EMPTY.sum(0) / 1000
    print("light without people:", row(v, 1))
    print("CO2 from flares, million tonnes:", row(FLARES, 1))
    corr("levels", np.log(v), np.log(FLARES))
    corr("growth", growth(v), growth(FLARES))


# The wilayas: does light follow people? In 2025 with WorldPop; in 2012 with the 2008 census, on the 48 former wilayas.
def part5():
    x, y = np.log(PEOPLE), np.log(LIT[:, 13])
    b = line(x, y)
    q = np.exp(y - b[0] - b[1] * x)
    o = np.argsort(-q)
    print(f"69 wilayas, 2025: ten times more people, light multiplied by {f(10**b[1], 1)}; slope {f(b[1])} (standard error {f(b[2])}); R2 {f(b[3])}")
    s = np.array([n not in ("Ouargla", "Illizi") for n in NAME])
    b = line(x[s], y[s])
    print(f"without Ouargla and Illizi: slope {f(b[1])} (standard error {f(b[2])}); R2 {f(b[3])}")
    names = lambda o: ", ".join(f"{NAME[i]} {f(q[i], 1)}" for i in o)
    print("observed light / expected light:", names(o[:4]), "...", names(o[65:]))
    z = 1000 * LIT[:, 13] / PEOPLE
    print(f"light per 1000 people: median {f(np.median(z), 1)}; " + ", ".join(f"{n} {f(z[NAME.index(n)], 1)}" for n in ("Béjaïa", "Alger", "Ouargla", "Illizi")))
    h = np.log(np.bincount(np.array(W["mother_48"], int), LIT[:, 0])[1:])
    r, s = np.log(CENSUS[:48]), s[:48]
    b, c = line(r, h), line(r[s], h[s])
    print(f"48 wilayas, 2012 light and 2008 census: slope {f(b[1])} ({f(b[2])}), R2 {f(b[3])}; without Ouargla and Illizi: slope {f(c[1])} ({f(c[2])}), R2 {f(c[3])}")


# Are two measurements better than one? The weight of official GDP in the best mean, depending on how much we trust it.
def part6():
    g, l = growth(GDP), growth(LIGHT)
    r2, b = cor(g, l)**2, line(l, g)
    a = b[0] + b[1] * l
    print(f"GDP growth read from light: {row(a, 1)}; R2 {f(r2)}")
    for phi in (1, 0.9, 0.7, 0.5):
        w = (phi - r2) / (1 - r2)
        print(f"trust {f(phi, 1)}: weight of official GDP {f(w)}, of light {f(1 - w)}; growth in 2025: {f(w * g[12] + (1 - w) * a[12], 1)}%")


# Does the light of the year help to guess GDP growth? From 2018 to 2025, each line uses past years only.
def part7():
    g, l, E = growth(GDP), growth(LIGHT), []
    for t in range(5, 13):
        b = line(l[:t], g[:t])
        E.append([abs(g[t] - p) for p in (np.mean(g[:t]), g[t - 1], b[0] + b[1] * l[t])])
    E, s = np.array(E), np.arange(2018, 2026) != 2020
    for j, name in enumerate(("the mean of the past", "same as last year", "with the light of the year")):
        d = E[:, j] - E[:, 0]
        print(f"{name}: error {f(E[:, j].mean())} point" + (f"; gap {f(d.mean())}, standard error {f(d.std(ddof=1) / np.sqrt(8))}" if j else "") + f"; without 2020: {f(E[s, j].mean())}")
    print("error by year, with light:", row(E[:, 2], 1))
    print("error by year, the mean:", row(E[:, 0], 1))


PARTS = [part1, part2, part3, part4, part5, part6, part7]
if __name__ == "__main__":
    for k in [int(a) for a in sys.argv[1:]] or range(1, 8):
        print(f"--- part {k}")
        PARTS[k - 1]()
