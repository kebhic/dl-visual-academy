# ============================================================================================
#  Module 7, session 7.5 — Algeria at night
#  A beautiful picture is not a measurement; then the light of 69 wilayas (provinces), every year from 2012 to 2025, seen by a satellite
#  Part 1: made-up numbers; 2: REAL NASA picture; 3 to 7: REAL measurements (NASA Black Marble, computed per wilaya by data-dz)
#  Hicham Kebieche — University of Béjaïa          Python: NumPy
#  python lab_m7s05.py        all parts (a few seconds);   python lab_m7s05.py 4    one part only
# ============================================================================================
import csv
import sys
import numpy as np


def f(v, k=2):
    v = 0.0 if abs(v) < 0.5 * 10.0**-k else v
    return f"{v:.{k}f}"


def row(v, k=2):
    return " ".join(f(a, k) for a in v)


# The contrast of a point: its value, minus the mean of its neighbours (at most r points away). At the edge, the last line is repeated.
def contrast(X, r=2):
    n, p = X.shape
    B, k = np.pad(X, r, mode="edge"), 2 * r + 1
    S = sum(B[a:a + n, b:b + p] for a in range(k) for b in range(k))
    return X - (S - X) / (k**2 - 1)


# The NASA picture, in three colours: one point every 10 km or so. "algeria" is 1 inside the country.
def read_picture():
    L = np.loadtxt("night_algeria.csv", delimiter=",", skiprows=1)
    la, _, R, G, B, dz = (L[:, j].reshape(len(np.unique(L[:, 0])), -1) for j in range(6))
    return R, 0.299 * R + 0.587 * G + 0.114 * B, dz == 1, la > 34


# The measurements: one row per wilaya, one column per year. POP: populated areas; EMPTY: areas without people (gas flares, isolated sites).
D = list(csv.DictReader(open("lights_wilayas.csv", encoding="utf-8")))
YEARS, NAME = np.arange(2012, 2026), [l["wilaya"] for l in D if l["year"] == "2012"]
POP, EMPTY = (np.array([float(l[k]) for l in D]).reshape(14, 69).T for k in ("populated", "empty"))


# A line and the standard error of its slope (robust: each wilaya has its own variance).
def slope(x, y):
    d, n = x - np.mean(x), len(x)
    b = np.sum(d * y) / np.sum(d**2)
    a = np.mean(y) - b * np.mean(x)
    return a, b, np.sqrt(np.sum(d**2 * (y - a - b * x)**2) * n / (n - 2)) / np.sum(d**2)


def names(o, v, k=1):
    return ", ".join(f"{NAME[i]} {f(v[i], k)}" for i in o)


# By hand: a town on dark sand, then bright sand; and the total light of three cells.
def part1():
    V, S = np.full((3, 3), 40), np.full((3, 3), 90)
    V[1, 1] = 90
    print(f"town: point {V[1, 1]}, neighbours {V[0, 0]}, contrast {f(contrast(V, 1)[1, 1], 0)}; bright sand: point {S[1, 1]}, neighbours {S[0, 0]}, contrast {f(contrast(S, 1)[1, 1], 0)}")
    r = np.array([25, 4, 0.5])
    print(f"light of three cells of 0.2 km2: {row(r * 0.2, 1)}; total {f(np.sum(r * 0.2), 1)}; lit area {f(0.2 * np.sum(r >= 1), 1)} km2")


# The picture: where is the brightness? And where are the lights, if we look for points redder than their neighbours?
def part2():
    R, C, dz, up = read_picture()
    N, S = dz & up, dz & ~up
    print(f"{R.shape[0]} x {R.shape[1]} points, {dz.sum()} of them in Algeria; north (above 34 degrees): {f(100 * N.sum() / dz.sum(), 1)}% of the area")
    print(f"mean brightness: north {f(C[N].mean(), 1)}, south {f(C[S].mean(), 1)}; share of total brightness in the south: {f(100 * C[S].sum() / C[dz].sum(), 1)}%")
    K = contrast(R)
    for t in (10, 20, 30):
        print(f"red contrast above {t}: {np.sum(dz & (K > t))} points, {f(100 * np.sum(N & (K > t)) / np.sum(dz & (K > t)), 0)}% of them in the north")


# The whole country, year by year.
def part3():
    h, v = POP.sum(0), EMPTY.sum(0)
    print("populated areas, thousands:", row(h / 1000, 1))
    print("areas without people, thousands:", row(v / 1000, 1))
    print("yearly growth of populated areas, %:", row(100 * (h[1:] / h[:-1] - 1), 1))
    print(f"2012 to 2025: populated areas {f(100 * (h[13] / h[0] - 1), 1)}%, that is {f(100 * ((h[13] / h[0])**(1 / 13) - 1), 1)}% a year; areas without people {f(100 * (v[13] / v[0] - 1), 1)}%")


# The wilayas in 2025: the ranking, the concentration, and Béjaïa.
def part4():
    x, x0 = POP[:, 13], POP[:, 0]
    o = np.argsort(-x)
    print("populated areas, the top ten:", names(o[:10], 100 * x / x.sum()))
    print(f"share of the top ten: {f(100 * x[o[:10]].sum() / x.sum(), 1)}%, against {f(100 * np.sort(x0)[-10:].sum() / x0.sum(), 1)}% in 2012")
    b = NAME.index("Béjaïa")
    print(f"Béjaïa: rank {np.sum(x > x[b]) + 1} in 2025, {np.sum(x0 > x0[b]) + 1} in 2012; growth {f(100 * (x[b] / x0[b] - 1), 0)}%")
    y = x + EMPTY[:, 13]
    print("with the areas without people, the top five:", names(np.argsort(-y)[:5], 100 * y / y.sum()))


# The light without people: where is it?
def part5():
    v, v0 = EMPTY[:, 13], EMPTY[:, 0]
    print(f"share of the country's light: {f(100 * v0.sum() / (POP[:, 0] + v0).sum(), 1)}% in 2012, {f(100 * v.sum() / (POP[:, 13] + v).sum(), 1)}% in 2025")
    print("the top five wilayas:", names(np.argsort(-v)[:5], 100 * v / v.sum()))
    w = [NAME.index("Ouargla"), NAME.index("Illizi")]
    print(f"Ouargla and Illizi: {f(100 * v[w].sum() / v.sum(), 1)}% in 2025, {f(100 * v0[w].sum() / v0.sum(), 1)}% in 2012")
    for i in w:
        print(f"{NAME[i]}, areas without people, thousands:", row(EMPTY[i] / 1000, 1))


# Do the dark wilayas catch up? Mean yearly growth against starting light, in logarithms.
def part6():
    L = np.log(POP)
    x, y, q = L[:, 0], 100 * (L[:, 13] - L[:, 0]) / 13, POP[:, 13] / POP[:, 0]
    o = np.argsort(-q)
    print("light multiplied by:", names(o[:4], q), "...", names(o[65:], q))
    a, b, e = slope(x, y)
    print(f"growth on the log of 2012 light: constant {f(a)}, slope {f(b)}; standard error {f(e)}; R2 {f(np.corrcoef(x, y)[0, 1]**2)}")
    print(f"twice the light at the start: {f(b * np.log(2))} point of growth a year")
    _, b, e = slope(x, 100 * (L[:, 13] - L[:, 1]) / 12)
    print(f"start 2012, growth measured from 2013 to 2025: slope {f(b)}, standard error {f(e)}")
    k = np.array([n not in ("Ouargla", "Illizi") for n in NAME])
    _, b, e = slope(x[k], y[k])
    print(f"without Ouargla and Illizi: slope {f(b)}, standard error {f(e)}")
    print(f"standard deviation of log light: {f(np.std(x, ddof=1))} in 2012, {f(np.std(L[:, 13], ddof=1))} in 2025")


# Forecast the light of a wilaya one year ahead, from 2018 to 2025. Error in % (difference of logarithms).
def part7():
    L = np.log(POP)
    A = []
    for t in range(6, 14):
        g = np.diff(L[:, :t], axis=1)
        s, m = g.mean(1), g.mean()
        A.append([np.mean(100 * abs(L[:, t] - L[:, t - 1] - c)) for c in (0, s, m, (s + m) / 2)])
    A = np.array(A)
    for j, name in enumerate(("same as last year", "its own past growth", "the past growth of all", "mean of the two")):
        d = A[:, j] - A[:, 0]
        print(f"{name}: mean error {f(A[:, j].mean())}%" + (f"; gap {f(d.mean())}, standard error by year {f(d.std(ddof=1) / np.sqrt(8))}" if j else ""))
    print("error by year, same as last year:", row(A[:, 0], 1))


PARTS = [part1, part2, part3, part4, part5, part6, part7]
if __name__ == "__main__":
    for k in [int(a) for a in sys.argv[1:]] or range(1, 8):
        print(f"--- part {k}")
        PARTS[k - 1]()
