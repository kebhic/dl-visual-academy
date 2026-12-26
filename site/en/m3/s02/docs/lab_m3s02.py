# Module 3, session 3.2 — An honest benchmark: the season and Ramadan.
# Computer lab in Python: NumPy and SciPy (Student and Fisher distributions); same output as the R program (base R).
#
#     python lab_m3s02.py        runs the seven parts (a few seconds)
#     python lab_m3s02.py 4      runs part 4 only
#
# REAL data: consumer price index of the city of Algiers (ONS, the national statistics office; 2001 = 100), January 2002
# to December 2025, from the workbooks of the Bank of Algeria (file cpi_algiers_2002_2025.csv of session 3.1), and
# currency in circulation (monthly_2002_2025.csv). pi_t = 100 (I_t / I_{t-1} - 1), from February 2002 on.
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


# Arithmetical (tabular) Islamic calendar: 354 or 355 days, 11 long years out of 30.
# Julian day of year Islamic date; 1948439.5 = 1 Muharram of year 1.
def jd_islamic(year, month, day):
    return day + math.ceil(29.5 * (month - 1)) + (year - 1) * 354 + math.floor((3 + 11 * year) / 30) + 1948439.5 - 1


def date_jd(jd):                                        # Julian day -> Gregorian date
    return dt.date.fromordinal(int(jd - 1721424.5))


# Gregorian periods of year Islamic event (month m, days j0 to j1), years 1421 to 1450: first day, day after the last one.
def periods(m, j0, j1):
    return [(date_jd(jd_islamic(a, m, j0)), date_jd(jd_islamic(a, m, j1) + 1)) for a in range(1421, 1451)]


# Share of the days of the month (year, month) that fall in one of the periods P.
def share(year, month, P):
    d0, d1 = dt.date(year, month, 1), dt.date(year + month // 12, month % 12 + 1, 1)
    return sum(max(0, (min(d1, b) - max(d0, a)).days) for a, b in P) / (d1 - d0).days


RAMADAN = [(a, date_jd(jd_islamic(year, 10, 1))) for year, (a, _) in zip(range(1421, 1451), periods(9, 1, 29))]
ADHA = periods(12, 1, 10)                               # the first ten days of the month of the pilgrimage; Eid al-Adha is the 10th


# The real series. t = 0: January 2002; pi[0] is not defined (nan) and is never used.
read = lambda name: [l.split(",") for l in open(name, encoding="utf-8").read().strip().split("\n")[1:]]
I = np.array([float(x[1]) for x in read("cpi_algiers_2002_2025.csv")]); N = len(I)
pi = np.r_[np.nan, 100 * (I[1:] / I[:-1] - 1)]
shares = lambda P: np.array([share(2002 + t // 12, t % 12 + 1, P) for t in range(-1, N)])    # from December 2001 to the end
r, a = shares(RAMADAN), shares(ADHA)                        # r[t + 1]: Ramadan share of month t; the same for a
B = np.array([float(x[3]) if x[3] else np.nan for x in read("monthly_2002_2025.csv")])      # B[0]: December 2001
v = 100 * (B[1:] / B[:-1] - 1)                            # change of currency in circulation, month t


def lagged(x, k):
    return np.r_[np.full(k, np.nan), x[:-k]]


# The variables added to the twelve month effects and to the p lags of pi: one row per month.
NONE = np.empty((N, 0))
RAM = np.column_stack([r[1:], r[:-1]])                   # r_t, r_{t-1}
EXTRA = {"without Ramadan": NONE, "with Ramadan": RAM, "+ Eid al-Adha": np.column_stack([RAM, a[1:], a[:-1]]),
         "+ currency 1-3": np.column_stack([RAM] + [lagged(v, k) for k in (1, 2, 3)]),
         "+ currency 13-15": np.column_stack([RAM] + [lagged(v, k) for k in (13, 14, 15)])}


def rmse(e):
    return math.sqrt(np.mean(np.square(e)))


# Regressors of month t: 12 month dummies, p lags of y, then row t of the added variables X.
def regressors(y, X, p, t):
    return np.array(list(np.eye(12)[t % 12]) + [y[t - k] for k in range(1, p + 1)] + list(X[t]))


# OLS on the estimation period (months start ... NE - 1, complete rows only).
def ols(X, p, start=1, end=192):
    L = np.array([regressors(pi, X, p, t) for t in range(max(start, p), end)]); Y = pi[max(start, p):end]
    k = ~np.isnan(L).any(axis=1); L, Y = L[k], Y[k]
    b = np.linalg.solve(L.T @ L, L.T @ Y); e = Y - L @ b; df = len(Y) - L.shape[1]
    se = np.sqrt(np.diag(e @ e / df * np.linalg.inv(L.T @ L)))
    return {"b": b, "se": se, "rss": e @ e, "df": df, "n": len(Y)}


# F test: are the variables that the free model l adds to the restricted model c all zero? (same observations)
def test_F(c, l):
    q = c["df"] - l["df"]; F = ((c["rss"] - l["rss"]) / q) / (l["rss"] / l["df"])
    return F, q, l["df"], stats.f.sf(F, q, l["df"])


# Iterated forecast at h steps from the origin o (months 0 ... o - 1 known); the calendar of the forecast months is known.
def forecast(b, X, p, o, h):
    y = np.r_[pi[:o], np.zeros(h)]
    for t in range(o, o + h):
        y[t] = regressors(y, X, p, t) @ b
    return y[-1]


# Diebold and Mariano test (1995), correction of Harvey, Leybourne and Newbold (1997);
# Bartlett weights (Newey and West, 1987) if the variance with rectangular weights is not positive.
def diebold_mariano(e1, e2, h):
    d = e1 ** 2 - e2 ** 2; n = len(d); db = d.mean()
    g = [np.sum((d[k:] - db) * (d[:n - k] - db)) / n for k in range(h)]
    V = g[0] + 2 * sum(g[1:])
    if V <= 0:
        V = g[0] + 2 * sum((1 - k / h) * g[k] for k in range(1, h))
    s = db / math.sqrt(V / n) * math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return s, 2 * stats.t.sf(abs(s), n - 1)


# The split of session 3.1: estimation 2002-2017, validation 2018-2020 (36 months), test 2021-2025 (60 months); the
# parameters stay fixed on the estimation period. Errors actual - forecast at horizon h, for the forecast months start to end - 1.
NE, NV = 192, 228


def errors(X, p, h, start=NV, end=N):
    b = ols(X, p)["b"]
    return np.array([pi[o + h - 1] - forecast(b, X, p, o, h) for o in range(start, end - h + 1)])


def naive_errors(k, h):                                   # k = 1: last known month; k = 12: same month, one year before
    return np.array([pi[o + h - 1] - pi[o - 1 if k == 1 else o + h - 13] for o in range(NV, N - h + 1)])


def choose(X):                                           # order p = 0 ... 3 chosen on the validation period, at one month
    w = [rmse(errors(X, p, 1, NE, NV)) for p in range(4)]
    return int(np.argmin(w)), w


P = choose(RAM)[0]                                       # order of the benchmark


def part1():
    for k in (2, 15, 24):
        d, end = RAMADAN[k]; e = ADHA[k]
        print(f"Ramadan: from {d} to {end - dt.timedelta(days=1)} | Eid al-Adha: {e[1] - dt.timedelta(days=1)}")
    print("yearly shift (days):", f(365.2425 - 354.3667, 2))
    show("Ramadan share, January to December 2024", r[265:277])
    print("months touched by Ramadan, 2002-2025:", int((r[1:] > 0).sum()), "of", N)
    t = np.arange(N)
    for name, d, e in (("estimation", 1, NE), ("validation", NE, NV), ("test", NV, N)):
        print(f"months of Ramadan by calendar month, {name}:", " ".join(str(int((r[1:][d:e] > 0)[t[d:e] % 12 == m].sum())) for m in range(12)))


def part2():
    p, w = choose(NONE)
    show("seasonal AR, validation RMSE, p = 0 ... 3", w); print("order chosen: p =", p)
    m = ols(NONE, p); print("observations:", m["n"], "| degrees of freedom:", m["df"])
    show("12 month effects", m["b"][:12], 3); show("lags", m["b"][12:], 3); show("standard errors", m["se"][12:], 3)


def part3():
    p, w = choose(RAM)
    show("seasonal AR + Ramadan, validation RMSE, p = 0 ... 3", w); print("order chosen: p =", p)
    c, m = ols(NONE, p), ols(RAM, p)
    show("12 month effects", m["b"][:12], 3); show("lags 1, 2; r_t, r_{t-1}", m["b"][12:], 3)
    show("standard errors", m["se"][12:], 3); show("t statistics", m["b"][12:] / m["se"][12:], 2)
    F, q, df, pv = test_F(c, m)
    print(f"RSS without and with Ramadan: {f(c['rss'], 3)} {f(m['rss'], 3)} | F({q}, {df}) = {f(F, 2)}, p = {f(pv)}")


def part4():
    d = 16                                                # same sample for all: from month 16 (May 2003)
    base = ols(RAM, P, d); ad = ols(EXTRA["+ Eid al-Adha"], P, d)
    show("a_t, a_{t-1}: coefficients", ad["b"][-2:], 3); show("standard errors", ad["se"][-2:], 3)
    print("Eid al-Adha: F({1}, {2}) = {0}, p = {3}".format(*(lambda x: (f(x[0], 2), x[1], x[2], f(x[3])))(test_F(base, ad))))
    for name in ("+ currency 1-3", "+ currency 13-15"):
        X = EXTRA[name]; Y = np.column_stack([EXTRA["+ Eid al-Adha"], X[:, 2:]])
        F1, F2 = test_F(base, ols(X, P, d)), test_F(ad, ols(Y, P, d))
        print(f"{name}: without Eid F = {f(F1[0], 2)}, p = {f(F1[3])} | with Eid F = {f(F2[0], 2)}, p = {f(F2[3])}")
    for name, X in EXTRA.items():
        print(f"validation, p = {P}, {name:<16s}:", " ".join(f(rmse(errors(X, P, h, NE, NV))) for h in (1, 3, 12)))


def part5():
    b0, b1 = ols(NONE, P)["b"], ols(RAM, P)["b"]; o = 266    # March 2024 (t = 266), forecast from February
    show("January, February, March 2024", pi[o - 2:o + 1]); show("r February, r March", r[o:o + 2])
    show("March 2024 forecast, without then with Ramadan", [forecast(b0, NONE, P, o, 1), forecast(b1, RAM, P, o, 1)])
    for name, e in (("naive", lambda h: naive_errors(1, h)), ("seasonal naive", lambda h: naive_errors(12, h)),
                   ("seasonal AR", lambda h: errors(NONE, P, h)), ("seasonal AR + Ramadan", lambda h: errors(RAM, P, h))):
        print(f"{name:<24s} RMSE at 1, 3, 12 months:", " ".join(f(rmse(e(h))) for h in (1, 3, 12)), "| mean error at 1 month:", f(e(1).mean()))
    print("mean actual value, test:", f(pi[NV:].mean()), "| estimation:", f(pi[1:NE].mean()))


def part6():
    for h in (1, 3, 12):
        e0, e1 = errors(NONE, P, h), errors(RAM, P, h); ram = r[np.arange(NV, N - h + 1) + h] > 0
        print(f"h = {h}: {len(e0)} forecasts, of which {int(ram.sum())} months of Ramadan")
        show("  RMSE without Ramadan: months of Ramadan, others", [rmse(e0[ram]), rmse(e0[~ram])])
        show("  RMSE with Ramadan: months of Ramadan, others", [rmse(e1[ram]), rmse(e1[~ram])])
        for name, e in (("seasonal AR", e0), ("naive", naive_errors(1, h)), ("seasonal naive", naive_errors(12, h))):
            s, pv = diebold_mariano(e1, e, h); print(f"  Diebold-Mariano against {name}: {f(s, 3)}, p = {f(pv)}")


def part7():
    e = errors(RAM, P, 1)
    for k in range(5):
        show(f"{2021 + k}: RMSE at 1 month, mean error", [rmse(e[12 * k:12 * k + 12]), e[12 * k:12 * k + 12].mean()], 3)
    for name in ("+ Eid al-Adha", "+ currency 1-3", "+ currency 13-15"):         # turned down on the validation period: wrongly?
        print(f"test, {name:<16s}:", " ".join(f(rmse(errors(EXTRA[name], P, h))) for h in (1, 3, 12)))


PARTS = [part1, part2, part3, part4, part5, part6, part7]
if __name__ == "__main__":
    chosen = [int(a) for a in sys.argv[1:]] or range(1, len(PARTS) + 1)
    for k in chosen:
        print(f"--- part {k}")
        PARTS[k - 1]()
