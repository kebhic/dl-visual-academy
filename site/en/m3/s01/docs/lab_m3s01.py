# Module 3, session 3.1 — The question and the data: monthly inflation in Algiers, 2002-2025.
# Computer lab in Python: NumPy and SciPy; same output as the R program (base R).
#
#     python lab_m3s01.py        runs the seven parts
#     python lab_m3s01.py 4      runs part 4 only
#
# REAL data: consumer price index of the city of Algiers (ONS, the national statistics office; 2001 = 100), January 2002
# to December 2025, from the workbooks of the Bank of Algeria (overall index, eight groups of products, annual average
# inflation). Second file: the 120 index values of the ONS yearly note 2015-2024, copied separately, to compare two
# sources.
# Third file (part 7): monthly_2002_2025.csv, dinar, currency, M2 and interbank rate (Bank of Algeria).
import datetime as dt
import math
import sys
import numpy as np
from scipy import stats


def f(v, k=4):
    return f"{v:.{k}f}"


def show(name, v, k=4):
    v = np.atleast_1d(np.asarray(v, dtype=float)).copy()
    v[np.abs(v) < 0.5 * 10.0 ** -k] = 0.0                 # avoids printing -0.0000
    print(name + ":", " ".join(f(x, k) for x in v))


MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# Arithmetical (tabular) Islamic calendar: 354 or 355 days, 11 long years out of 30.
# Julian day of year Islamic date; 1948439.5 = 1 Muharram of year 1.
def jd_islamic(year, month, day):
    return day + math.ceil(29.5 * (month - 1)) + (year - 1) * 354 + math.floor((3 + 11 * year) / 30) + 1948439.5 - 1


def date_jd(jd):                                        # Julian day -> Gregorian date
    return dt.date.fromordinal(int(jd - 1721424.5))


# First day of Ramadan (month 9) and first day of Shawwal (month 10), Islamic years 1422 to 1450.
def ramadans(a0=1422, a1=1450):
    return [(date_jd(jd_islamic(a, 9, 1)), date_jd(jd_islamic(a, 10, 1))) for a in range(a0, a1 + 1)]


# Share of the days of the month (year, month) that fall in Ramadan.
def ramadan_share(year, month, P):
    d0, d1 = dt.date(year, month, 1), dt.date(year + month // 12, month % 12 + 1, 1)
    return sum(max(0, (min(d1, b) - max(d0, a)).days) for a, b in P) / (d1 - d0).days


# The data. pi_t = 100 (I_t / I_{t-1} - 1), from February 2002 on: December 2001 exists only in the old base
# (1989 = 100), with another basket. t = 0 stands for January 2002; pi[0] is never used.
read = lambda name: [l.split(",") for l in open(name, encoding="utf-8").read().strip().split("\n")[1:]]
L = read("cpi_algiers_2002_2025.csv"); DATES = [x[0] for x in L]; N = len(L); A0 = int(DATES[0][:4])
I = np.array([float(x[1]) for x in L]); G = np.array([[float(v) for v in x[2:10]] for x in L])
WEIGHTS = np.array([430.9, 74.5, 92.9, 49.6, 62, 158.5, 45.2, 86.4]) / 1000
OFF = np.array([float(x[10]) if x[10] else np.nan for x in L])                          # published annual inflation
pi = np.r_[np.nan, 100 * (I[1:] / I[:-1] - 1)]
P = ramadans()
r = np.array([ramadan_share(A0 + k // 12, k % 12 + 1, P) for k in range(N + 12)])      # r[t]: month t
rp = np.r_[ramadan_share(A0 - 1, 12, P), r]                                             # rp[t]: r_{t-1}


# Regression of pi_t on twelve month dummies, r_t and r_{t-1}, for the months in k.
def regression(k):
    X0 = np.eye(12)[k % 12]; X = np.column_stack([X0, r[k], rp[k]]); y = pi[k]; n = len(k)
    b = np.linalg.solve(X.T @ X, X.T @ y); e = y - X @ b; s2 = e @ e / (n - 14); se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    e0 = y - X0 @ np.linalg.solve(X0.T @ X0, X0.T @ y); tss = np.sum((y - y.mean()) ** 2); F = ((e0 @ e0 - e @ e) / 2) / s2
    return {"b": b, "se": se, "e": e, "R0": 1 - e0 @ e0 / tss, "R2": 1 - e @ e / tss, "F": F, "p": stats.f.sf(F, 2, n - 14), "n": n}


T1 = np.arange(1, N)                                    # all the months where pi is known (287)


# The other data of the Bank of Algeria, as changes: v[t] is the change of month t (in %, in points for the rate).
def others():
    B = np.array([[float(v) if v else np.nan for v in x[1:]] for x in read("monthly_2002_2025.csv")])     # row 0: December 2001
    V = 100 * (B[1:] / B[:-1] - 1); V[:, 4] = B[1:, 4] - B[:-1, 4]; return V


# Do the three lags v[t-1], v[t-2], v[t-3] add something to the season, to Ramadan and to pi[t-1]? F test, 2002-2017.
def added_value(v):
    t = np.arange(4, 192); W = np.column_stack([v[t - 1], v[t - 2], v[t - 3]]); k = ~np.isnan(W).any(axis=1); t, W = t[k], W[k]
    X = np.column_stack([np.eye(12)[t % 12], r[t], rp[t], pi[t - 1]]); Z = np.column_stack([X, W])
    rss = lambda M: np.sum((pi[t] - M @ np.linalg.solve(M.T @ M, M.T @ pi[t])) ** 2); s0, s1 = rss(X), rss(Z); d = len(t) - 18
    F = ((s0 - s1) / 3) / (s1 / d); return F, d, stats.f.sf(F, 3, d)


def part1():
    print(f"{N} months, from {DATES[0]} to {DATES[-1]}; missing values: {int(np.isnan(I).sum() + np.isnan(G).sum())}")
    print(f"index: from {f(I.min(), 2)} ({DATES[I.argmin()]}) to {f(I.max(), 2)} ({DATES[I.argmax()]}); last {f(I[-1], 2)}")
    print(f"weighted mean of the eight groups minus overall index: largest gap {f(np.abs(G @ WEIGHTS - I).max(), 4)}")


def part2():
    a = np.array([np.nan] * 23 + [100 * (I[t - 11:t + 1].mean() / I[t - 23:t - 11].mean() - 1) for t in range(23, N)]); k = ~np.isnan(OFF); e = np.abs(a[k] - OFF[k])
    print(f"recomputed minus published annual inflation, {k.sum()} months (from {DATES[np.argmax(k)]} to {DATES[-1]}): largest gap {f(e.max(), 4)}, mean gap {f(e.mean(), 4)}")
    J = np.array([float(x[1]) for x in read("cpi_algiers_2015_2024.csv")]); u = np.abs(I[156:276] - J)
    print(f"Bank of Algeria minus ONS, {len(J)} months (2015-2024): largest gap {f(u.max(), 3)}; in 2024 (two decimals): {f(u[-12:].max(), 3)}")


def part3():
    m = np.array([I[12 * k:12 * k + 12].mean() for k in range(N // 12)]); d = I[11::12]
    for name, v in (("annual average", 100 * (m[1:] / m[:-1] - 1)), ("December on December", 100 * (d[1:] / d[:-1] - 1))):
        show(f"inflation, {name}, 2003 to 2013 (%)", v[:11], 2); show(f"inflation, {name}, 2014 to 2025 (%)", v[11:], 2)


def part4():
    x = pi[T1]; k0, k1 = T1[x.argmin()], T1[x.argmax()]
    print(f"monthly inflation ({len(x)} months): mean {f(x.mean(), 3)}, standard deviation {f(x.std(ddof=1), 3)}; minimum {f(x.min(), 3)} ({DATES[k0]}), "
          f"maximum {f(x.max(), 3)} ({DATES[k1]}); negative months: {f(np.mean(x < 0), 3)}")
    show("mean by calendar month, January ... December", [x[T1 % 12 == m].mean() for m in range(12)], 2)
    show("autocorrelations at lags 1, 2, 3 and 12", [np.corrcoef(x[k:], x[:-k])[0, 1] for k in (1, 2, 3, 12)], 3)
    C = 100 * (G[1:] - G[:-1]) * WEIGHTS / I[:-1, None]                                   # contributions: their sum is pi_t
    show("share of each group in the variance of pi (%)", [100 * np.cov(C[:, j], x)[0, 1] / x.var(ddof=1) for j in range(8)], 1)


def part5():
    strong = r[T1] >= 0.5; after = rp[T1] >= 0.5; others = ~strong & ~after; x = pi[T1]
    print(f"mean of pi: months at least half in Ramadan ({strong.sum()}) {f(x[strong].mean(), 3)}; following months ({after.sum()}) {f(x[after].mean(), 3)}; "
          f"others ({others.sum()}) {f(x[others].mean(), 3)}")
    for label, k in (("2002-2025", T1), ("2002-2017", T1[T1 < 192]), ("2018-2025", T1[T1 >= 192])):
        R = regression(k)
        print(f"{label} ({R['n']} months): r_t {f(R['b'][12], 3)} ({f(R['se'][12], 3)}), r_{{t-1}} {f(R['b'][13], 3)} ({f(R['se'][13], 3)}); "
              f"R2 {f(R['R2'], 3)} (months alone {f(R['R0'], 3)}); F = {f(R['F'], 2)}, p = {float(f'{R['p']:.2g}'):g}")


def part6():
    for s, (a, b) in (("estimation", (1, 192)), ("validation", (192, 228)), ("test", (228, 288))):
        k = slice(a, b)
        print(f"{s:<10} {DATES[a]} to {DATES[b - 1]}: {b - a:3d} months, mean {f(pi[k].mean(), 3)}, standard deviation {f(pi[k].std(ddof=1), 3)}, "
              f"months touched by Ramadan {int((r[k] > 0).sum())}")


def part7():
    V = others()
    for j, name in enumerate(("euro", "dollar", "currency", "M2", "interbank rate")):
        k = np.where(~np.isnan(V[:, j]))[0]; F, d, p = added_value(V[:, j])
        print(f"{name:<15s}: {len(k)} changes, last {DATES[k[-1]]}, standard deviation {f(V[k, j].std(ddof=1), 3)} | three lags, 2002-2017: F(3, {d}) = {f(F, 2)}, p = {f(p, 4)}")


PARTS = [part1, part2, part3, part4, part5, part6, part7]
if __name__ == "__main__":
    chosen = [int(a) for a in sys.argv[1:]] or range(1, len(PARTS) + 1)
    for k in chosen:
        print(f"--- part {k}")
        PARTS[k - 1]()
