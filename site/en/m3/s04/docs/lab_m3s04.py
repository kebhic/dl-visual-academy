# Module 3, session 3.4 — Evaluating and testing: does the benchmark hold?
# Computer lab in Python: NumPy, SciPy and PyTorch (torch.nn.LSTM, torch.optim.Adam); same output as the R program
# (base R, networks, gradients and Adam written by hand).
#
#     python lab_m3s04.py        runs the eight parts (about one minute)
#     python lab_m3s04.py 4      runs part 4 only
#
# REAL data: consumer price index of the city of Algiers (ONS, the national statistics office; 2001 = 100), January 2002
# to December 2025, from the workbooks of the Bank of Algeria (file cpi_algiers_2002_2025.csv of session 3.1).
# pi_t = 100 (I_t / I_{t-1} - 1), from February 2002 on.
import datetime as dt
import math
import sys
import numpy as np
import torch
from scipy import stats

torch.set_default_dtype(torch.float64)

M = 2147483647


def f(v, k=4):
    return f"{v:.{k}f}"


def show(name, v, k=4):
    v = np.atleast_1d(np.asarray(v, dtype=float)).copy()
    v[np.abs(v) < 0.5 * 10.0 ** -k] = 0.0                 # avoids printing -0.0000
    print(name + ":", " ".join(f(x, k) for x in v))


class ParkMiller:
    """s <- 16807 s mod (2^31 - 1); ten values thrown away; normal = sum of 12 uniforms - 6."""
    def __init__(self, seed):
        self.s = seed
        self.uniforms(10)

    def uniforms(self, n):
        u = np.empty(n)
        for i in range(n):
            self.s = (16807 * self.s) % M
            u[i] = self.s / M
        return u

    def normals(self, n):
        return np.array([self.uniforms(12).sum() - 6 for _ in range(n)])


# Arithmetical (tabular) Islamic calendar: 354 or 355 days, 11 long years out of 30.
# Julian day of year Islamic date; 1948439.5 = 1 Muharram of year 1.
def jd_islamic(year, month, day):
    return day + math.ceil(29.5 * (month - 1)) + (year - 1) * 354 + math.floor((3 + 11 * year) / 30) + 1948439.5 - 1


def date_jd(jd):                                        # Julian day -> Gregorian date
    return dt.date.fromordinal(int(jd - 1721424.5))


# First day of Ramadan (month 9) and first day of Shawwal (month 10), Islamic years 1420 to 1450.
def ramadans(a0=1420, a1=1450):
    return [(date_jd(jd_islamic(a, 9, 1)), date_jd(jd_islamic(a, 10, 1))) for a in range(a0, a1 + 1)]


# Share of the days of the month (year, month) that fall in Ramadan.
def ramadan_share(year, month, P):
    d0, d1 = dt.date(year, month, 1), dt.date(year + month // 12, month % 12 + 1, 1)
    return sum(max(0, (min(d1, b) - max(d0, a)).days) for a, b in P) / (d1 - d0).days


# The real series and the Ramadan share. r[k]: Ramadan share of month k, counted from the December that comes before
# the series (r[0] = December 2001), and 12 months beyond.
def load_series(file="cpi_algiers_2002_2025.csv"):
    x = [l.split(",") for l in open(file, encoding="utf-8").read().strip().split("\n")[1:]]
    I = np.array([float(c[1]) for c in x]); a0 = int(x[0][0][:4]); n = len(I); P = ramadans()
    pi = np.r_[np.nan, 100 * (I[1:] / I[:-1] - 1)]
    r = np.array([ramadan_share(a0 + (k - 1) // 12, (k - 1) % 12 + 1, P) for k in range(n + 13)])
    return pi, r, a0, "consumer prices in Algiers (ONS), real data"


def rmse(e):
    return math.sqrt(np.mean(np.square(e)))


# Benchmark of session 3.2, by OLS: 12 month dummies, 2 lags and, with Ramadan, r_t and r_{t-1}
# (order 2, chosen in session 3.2 on the validation period). Estimation on the months start ... end - 1.
def regressors(y, r, ram, t):
    return np.array(list(np.eye(12)[t % 12]) + [y[t - 1], y[t - 2]] + ([r[t + 1], r[t]] if ram else []))


def ols(y, r, ram, end, start=0):
    d = max(start, 3)                                              # April 2002: first month whose two lags are known
    X = np.array([regressors(y, r, ram, t) for t in range(d, end)])
    return np.linalg.solve(X.T @ X, X.T @ y[d:end])


def forecast_ar(b, r, ram, hist, h):
    y = list(hist)
    for _ in range(h):
        y.append(float(regressors(np.array(y + [0.0]), r, ram, len(y)) @ b))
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


# The data: estimation 2002-2017 (191 months), validation 2018-2020 (36), test 2021-2025 (60); windows of L = 12
# months, first forecast month FIRST (February 2003). Series standardised with the mean and standard deviation of the estimation period.
pi, r, A0, SOURCE = load_series()
NE, NV, N, L = 192, 228, len(pi), 12; FIRST = L + 1
MU = pi[1:NE].mean(); SD = pi[1:NE].std()
Z = (pi - MU) / SD


# Calendar of month t (t = 0: January of the first year): sin and cos of the month, Ramadan share.
def cal(t):
    a = 2 * math.pi * (t % 12) / 12
    return [math.sin(a), math.cos(a), r[t + 1]]


# Inputs of a target t. Recurrent networks: 12 steps j = t-12 ... t-1, each one [z_j, calendar of month j+1].
# MLP: 12 past values, sin and cos of month t, r_t and r_{t-1} (16 inputs).
def seq(z, t):
    return np.array([[z[j]] + cal(j + 1) for j in range(t - L, t)])


def flat(z, t):
    return np.array(list(z[t - 12:t]) + cal(t) + [r[t]])


# MLP with 12 boxes: the same MLP, the month encoded with 12 dummies instead of the sine and the cosine (26 inputs, session 3.3).
def boxes(z, t):
    return np.array(list(z[t - 12:t]) + list(np.eye(12)[t % 12]) + [r[t + 1], r[t]])


INPUT = {"mlp": flat, "boxes": boxes, "lstm": seq, "tr": seq}


def make_data(kind, z, T):
    return torch.tensor(np.array([INPUT[kind](z, t) for t in T])), torch.tensor(z[list(T)])


# The three networks; starting weights uniform on [-1/root(n), 1/root(n)], drawn with Park and Miller
# in the order of the parameters (n: number of inputs of the layer; 8 for all the matrices of the LSTM).
class MLP(torch.nn.Module):                      # 16 -> 16 (tanh) -> 1
    def __init__(self, seed, n=16, H=16):
        super().__init__()
        g = ParkMiller(seed); U = lambda k, fan: torch.tensor((2 * g.uniforms(k) - 1) / math.sqrt(fan))
        self.W1 = torch.nn.Parameter(U(H * n, n).reshape(H, n)); self.b1 = torch.nn.Parameter(U(H, n))
        self.w2 = torch.nn.Parameter(U(H, H)); self.b2 = torch.nn.Parameter(U(1, H))

    def forward(self, X):
        return torch.tanh(X @ self.W1.T + self.b1) @ self.w2 + self.b2


# LSTM: gates, cell state; PyTorch computes the gradients (session 2.4).
class LSTMSeries(torch.nn.Module):               # 4 inputs per step, 8 cells; forget gate open (+1)
    def __init__(self, seed, H=8, din=4):
        super().__init__()
        self.lstm = torch.nn.LSTM(din, H, batch_first=True)
        g = ParkMiller(seed); U = lambda k: torch.tensor((2 * g.uniforms(k) - 1) / math.sqrt(H))
        with torch.no_grad():
            self.lstm.weight_ih_l0.copy_(U(4 * H * din).reshape(4 * H, din))
            self.lstm.weight_hh_l0.copy_(U(4 * H * H).reshape(4 * H, H))
            bih = U(4 * H); bih[H:2 * H] += 1.0
            self.lstm.bias_ih_l0.copy_(bih); self.lstm.bias_hh_l0.copy_(U(4 * H))
        self.v = torch.nn.Parameter(U(H)); self.c = torch.nn.Parameter(U(1))

    def forward(self, X):
        out, _ = self.lstm(X)
        return out[:, -1, :] @ self.v + self.c


# Transformer block: causal attention, then pointwise network (session 2.6).
class TransformerSeries(torch.nn.Module):        # block of session 2.6; embedding 4 -> 8, d_ff = 16, causal mask
    def __init__(self, seed, d=8, dff=16, din=4):
        super().__init__()
        g = ParkMiller(seed); U = lambda k, fan: torch.tensor((2 * g.uniforms(k) - 1) / math.sqrt(fan))
        P = {"We": U(din * d, din).reshape(din, d), "be": U(d, din)}
        for k in ("Wq", "Wk", "Wv", "Wo"):
            P[k] = U(d * d, d).reshape(d, d)
        P["W1"] = U(d * dff, d).reshape(d, dff); P["c1"] = U(dff, d)
        P["W2"] = U(dff * d, dff).reshape(dff, d); P["c2"] = U(d, dff)
        P["ws"] = U(d, d); P["bs"] = U(1, d)
        self.P = torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in P.items()})
        pos = np.arange(L)[:, None]; i = np.arange(d // 2)[None, :]; PE = np.zeros((L, d))
        PE[:, 0::2] = np.sin(pos / 10000 ** (2 * i / d)); PE[:, 1::2] = np.cos(pos / 10000 ** (2 * i / d))
        self.PE = torch.tensor(PE); self.mask = torch.triu(torch.ones(L, L, dtype=torch.bool), 1)

    def forward(self, X):
        P = self.P; d = self.PE.shape[1]
        e = X @ P["We"] + P["be"] + self.PE
        a = torch.nn.functional.layer_norm(e, (d,), eps=1e-5)
        S = (a @ P["Wq"]) @ (a @ P["Wk"]).transpose(1, 2) / math.sqrt(d)
        h = e + (torch.softmax(S.masked_fill(self.mask, float("-inf")), dim=-1) @ (a @ P["Wv"])) @ P["Wo"]
        b = torch.nn.functional.layer_norm(h, (d,), eps=1e-5)
        g = h + torch.relu(b @ P["W1"] + P["c1"]) @ P["W2"] + P["c2"]
        return g[:, -1, :] @ P["ws"] + P["bs"]


# Starting weights, gradients and outputs: here, one PyTorch class per network.
CLASSES = {"mlp": MLP, "boxes": lambda g: MLP(g, 26), "lstm": LSTMSeries, "tr": TransformerSeries}


# Adam (step 0.01): estimation up to month est_end - 1, validation on the next 36 months. Every 10 steps, RMSE on the
# validation period; we keep the weights of the best step. 100 steps are enough: with the 300 of session 3.3, the choices are
# the same (checked). Trained networks stay in memory.
NETS = {}


def train(kind, seed, est_end=NE):
    if (kind, seed, est_end) in NETS:
        return NETS[(kind, seed, est_end)]
    Xe, Ye = make_data(kind, Z, range(FIRST, est_end)); Xv, Yv = make_data(kind, Z, range(est_end, est_end + 36))
    m = CLASSES[kind](seed); opt = torch.optim.Adam(m.parameters(), lr=0.01)
    best, trace = (math.inf, 0, None), []
    for k in range(1, 101):
        opt.zero_grad(); loss = torch.mean((m(Xe) - Ye) ** 2); loss.backward(); opt.step()
        if k % 10 == 0:
            with torch.no_grad():
                rv = math.sqrt(torch.mean((m(Xv) - Yv) ** 2).item()) * SD
            trace.append((k, math.sqrt(loss.item()) * SD, rv))
            if rv < best[0]:
                best = (rv, k, {n: p.detach().clone() for n, p in m.state_dict().items()})
    m.load_state_dict(best[2])
    NETS[(kind, seed, est_end)] = (m, best[1], best[0], trace)
    return NETS[(kind, seed, est_end)]


# Iterated forecast at h steps from the origin o (history 0 ... o-1); the calendar is known.
def forecast(kind, m, o, h):
    z = list(Z[:o])
    with torch.no_grad():
        for _ in range(h):
            t = len(z); za = np.array(z + [0.0])
            x = torch.tensor(INPUT[kind](za, t)[None])
            z.append(float(m(x)[0]))
    return z[-1] * SD + MU


# Errors of the benchmark (seasonal AR + Ramadan) for the months start to end - 1, at h steps, for each way to estimate:
# fixed: 2002-2017 once and for all; growing: each January, all the known months; a number w: each
# January, the last w known months (sliding window). COEF keeps the coefficients already estimated.
COEF = {}


def coefficients(mode, o):
    end = NE if mode == "fixed" else 12 * (o // 12); d = end - mode if isinstance(mode, int) else 0
    if (d, end) not in COEF:
        COEF[(d, end)] = ols(pi, r, True, end, d)
    return COEF[(d, end)]


def benchmark_errors(mode, h, start=NV, end=N):
    return np.array([pi[o + h - 1] - forecast_ar(coefficients(mode, o), r, True, pi[:o], h) for o in range(start, end - h + 1)])


# Level correction: we add to the forecast a share a of the mean one-month error of the last 12 known months.
def corrected_errors(a, h, start=NV, end=N):
    e = []
    for o in range(start, end - h + 1):
        b = coefficients("growing", o); recent = np.mean([pi[t] - forecast_ar(b, r, True, pi[:t], 1) for t in range(o - 12, o)])
        e.append(pi[o + h - 1] - forecast_ar(b, r, True, pi[:o], h) - a * recent)
    return np.array(e)


# The networks of session 3.3, frozen, or trained again each January (suffix _c): the last 36 known months are used
# for validation, the months before for estimation; the seed is chosen among 3301 ... 3305 on this validation period.
SEEDS = range(3301, 3306)
LABELS = {"fixed": "frozen benchmark", "growing": "updated benchmark", "mlp": "frozen MLP", "mlp_c": "updated MLP", "boxes": "frozen MLP, 12 boxes",
        "boxes_c": "updated MLP, 12 boxes", "lstm": "frozen LSTM", "lstm_c": "updated LSTM", "tr": "frozen Transformer", "tr_c": "updated Transformer"}


def chosen_seed(kind, est_end):
    return min(SEEDS, key=lambda g: train(kind, g, est_end)[2])


ERRORS = {}


def errors(name, h=1):                            # errors (actual minus forecast) at h steps
    if (name, h) not in ERRORS:
        kind = name.split("_")[0]; e = []
        for o in range(NV, N - h + 1):
            if name in ("fixed", "growing"):
                p = forecast_ar(coefficients(name, o), r, True, pi[:o], h)
            else:
                est_end = 12 * (o // 12) - 36 if name.endswith("_c") else NE; p = forecast(kind, train(kind, chosen_seed(kind, est_end), est_end)[0], o, h)
            e.append(pi[o + h - 1] - p)
        ERRORS[(name, h)] = np.array(e)
    return ERRORS[(name, h)]


# The comparisons: each network against the benchmark estimated in the same way.
PAIRS = [("mlp", "fixed"), ("boxes", "fixed"), ("lstm", "fixed"), ("tr", "fixed"), ("mlp_c", "growing"), ("boxes_c", "growing"), ("lstm_c", "growing"), ("tr_c", "growing")]


# Moving block bootstrap: 10 blocks of 6 consecutive months, starts drawn with Park and Miller (seed 3401),
# 999 draws; 95% interval of the RMSE gap (network minus benchmark) given by ranks 25 and 975.
def bootstrap(e_net, e_bench, B=999, l=6):
    g = ParkMiller(3401); n = len(e_bench); d = []
    for _ in range(B):
        idx = np.concatenate([np.arange(s, s + l) for s in np.floor(g.uniforms(n // l) * (n - l + 1)).astype(int)])
        d.append(rmse(e_net[idx]) - rmse(e_bench[idx]))
    d = np.sort(d)
    return d[24], d[974], np.mean(d < 0)


def part1():
    for mode in ("fixed", "growing", 120, 72):
        name = mode if isinstance(mode, str) else f"sliding, {mode} months"
        print(f"benchmark, {name:19s}: validation {' '.join(f(rmse(benchmark_errors(mode, h, NE, NV))) for h in (1, 3, 12))}"
              f" | test {' '.join(f(rmse(benchmark_errors(mode, h))) for h in (1, 3, 12))}")
    for year in (2017, 2020, 2021, 2022, 2023, 2024):
        end = 12 * (year - A0 + 1)
        show(f"data up to December {year}: phi_1, phi_2, beta_0, beta_1, all", ols(pi, r, True, end)[12:], 3)
        show(f"data up to December {year}: phi_1, phi_2, beta_0, beta_1, 72 months", ols(pi, r, True, end, end - 72)[12:], 3)


def part2():
    for kind in ("mlp", "boxes", "lstm", "tr"):
        for year in range(2020, 2025):
            est_end = 12 * (year - A0 + 1) - 36; g = chosen_seed(kind, est_end); R = train(kind, g, est_end)
            print(f"{LABELS[kind + '_c']:26s} in January {year + 1}: seed {g}, step {R[1]:3d}, validation {f(R[2])}")
        for k in (kind, kind + "_c"):
            print(f"{LABELS[k]:26s}: RMSE at 1, 3, 12 months {' '.join(f(rmse(errors(k, h))) for h in (1, 3, 12))}")


def part3():
    show("mean of pi: 2002-2017, then 2021 ... 2025", [pi[1:NE].mean()] + [pi[NV + 12 * j:NV + 12 * j + 12].mean() for j in range(5)], 3)
    for k in LABELS:
        e = errors(k)
        print(f"{LABELS[k]:26s} RMSE, then mean error, 2021 ... 2025: {' '.join(f(rmse(e[12 * j:12 * j + 12]), 3) for j in range(5))}"
              f" | {' '.join(f(e[12 * j:12 * j + 12].mean(), 3) for j in range(5))} | overall {f(e.mean(), 3)}")


def part4():
    for a in (0, 0.5, 1):
        print(f"level correction, share {f(a, 1)}: validation {' '.join(f(rmse(corrected_errors(a, h, NE, NV))) for h in (1, 3, 12))}"
              f" | test {' '.join(f(rmse(corrected_errors(a, h))) for h in (1, 3, 12))}")
    e = corrected_errors(1, 1); show("mean error with the full correction, 2021 ... 2025", [e[12 * j:12 * j + 12].mean() for j in range(5)], 3)


def part5():
    y = pi[NV:N]
    for k in LABELS:
        e = errors(k); fc = y - e; X = np.column_stack([np.ones(len(y)), fc]); b = np.linalg.solve(X.T @ X, X.T @ y); u = y - X @ b
        F = ((np.sum(e ** 2) - u @ u) / 2) / (u @ u / (len(y) - 2))
        print(f"Mincer-Zarnowitz, {LABELS[k]:26s} a = {f(b[0], 3)}, b = {f(b[1], 3)}, F = {f(F, 3)}, p = {f(stats.f.sf(F, 2, len(y) - 2))}")


def part6():
    for k, k0 in PAIRS:
        e0 = errors(k0); x = e0 - errors(k); lam = (x @ e0) / (x @ x); u = e0 - lam * x
        t = lam / math.sqrt(u @ u / (len(x) - 1) / (x @ x))
        print(f"{LABELS[k0]} and {LABELS[k]:26s}: lambda = {f(lam, 3)}, t = {f(t, 3)}, p = {f(2 * stats.t.sf(abs(t), len(x) - 1))}")


def part7():
    for k, k0 in [("growing", "fixed")] + PAIRS:
        e, e0 = errors(k), errors(k0); low, high, neg = bootstrap(e, e0); s, pv = diebold_mariano(e, e0, 1)
        print(f"{LABELS[k]:26s} minus {LABELS[k0]}: RMSE gap {f(rmse(e) - rmse(e0))}, 95% interval [{f(low)}, {f(high)}], "
              f"negative share {f(neg, 3)} | Diebold-Mariano {f(s, 2)}, p = {f(pv)}")


def part8():
    for k, k0 in PAIRS:
        e, e0 = errors(k), errors(k0); ratio = [rmse(e[j - 12:j]) / rmse(e0[j - 12:j]) for j in range(12, len(e) + 1)]
        print(f"{LABELS[k]:26s} / {LABELS[k0]}: RMSE ratio over 12 sliding months, min {f(min(ratio), 3)}, max {f(max(ratio), 3)}, "
              f"windows won by the network {sum(x < 1 for x in ratio)} of {len(ratio)}")


PARTS = [part1, part2, part3, part4, part5, part6, part7, part8]
if __name__ == "__main__":
    chosen = [int(a) for a in sys.argv[1:]] or range(1, len(PARTS) + 1)
    for k in chosen:
        print(f"--- part {k}")
        PARTS[k - 1]()
