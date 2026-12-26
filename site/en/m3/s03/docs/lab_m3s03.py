# Module 3, session 3.3 — The networks against the benchmark.
# Computer lab in Python: NumPy, SciPy and PyTorch (torch.nn.LSTM, torch.optim.Adam); same output as the R program
# (base R, networks, gradients and Adam written by hand).
#
#     python lab_m3s03.py        runs the seven parts (about two minutes)
#     python lab_m3s03.py 4      runs part 4 only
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
# (order 2, chosen in session 3.2 on the validation period).
def regressors(y, r, ram, t):
    return np.array(list(np.eye(12)[t % 12]) + [y[t - 1], y[t - 2]] + ([r[t + 1], r[t]] if ram else []))


def ols(y, r, ram, end):
    d = 3                                               # April 2002: first month whose two lags are known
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


def make_data(kind, z, T):
    return torch.tensor(np.array([flat(z, t) if kind == "mlp" else seq(z, t) for t in T])), torch.tensor(z[list(T)])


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
CLASSES = {"mlp": MLP, "lstm": LSTMSeries, "tr": TransformerSeries}


# Adam (step 0.01), 300 steps on the estimation windows (179; fewer if start > FIRST); every 10 steps, RMSE on the
# validation period (36 windows); we keep the weights of the best step (early stopping). Trained networks stay in memory.
NETS = {}


def train(kind, seed, start=FIRST):
    if (kind, seed, start) in NETS:
        return NETS[(kind, seed, start)]
    Xe, Ye = make_data(kind, Z, range(start, NE)); Xv, Yv = make_data(kind, Z, range(NE, NV))
    m = CLASSES[kind](seed); opt = torch.optim.Adam(m.parameters(), lr=0.01)
    best, trace = (math.inf, 0, None), []
    for k in range(1, 301):
        opt.zero_grad(); loss = torch.mean((m(Xe) - Ye) ** 2); loss.backward(); opt.step()
        if k % 10 == 0:
            with torch.no_grad():
                rv = math.sqrt(torch.mean((m(Xv) - Yv) ** 2).item()) * SD
            trace.append((k, math.sqrt(loss.item()) * SD, rv))
            if rv < best[0]:
                best = (rv, k, {n: p.detach().clone() for n, p in m.state_dict().items()})
    m.load_state_dict(best[2])
    NETS[(kind, seed, start)] = (m, best[1], best[0], trace)
    return NETS[(kind, seed, start)]


# Iterated forecast at h steps from the origin o (history 0 ... o-1); the calendar is known.
def forecast(kind, m, o, h):
    z = list(Z[:o])
    with torch.no_grad():
        for _ in range(h):
            t = len(z); za = np.array(z + [0.0])
            x = torch.tensor((flat(za, t) if kind == "mlp" else seq(za, t))[None])
            z.append(float(m(x)[0]))
    return z[-1] * SD + MU


def errors(name, h):
    org = range(NV, N - h + 1)
    if name == "naive":
        return np.array([pi[o + h - 1] - pi[o - 1] for o in org])
    if name == "constant mean":
        return np.array([pi[o + h - 1] - MU for o in org])
    if name == "seasonal naive":
        return np.array([pi[o + h - 1] - pi[o + h - 13] for o in org])
    if name in ("seasonal AR", "seasonal AR + Ramadan"):
        b = ols(pi, r, name != "seasonal AR", NE)
        return np.array([pi[o + h - 1] - forecast_ar(b, r, name != "seasonal AR", pi[:o], h) for o in org])
    m = train(name, chosen_seed(name))[0]
    return np.array([pi[o + h - 1] - forecast(name, m, o, h) for o in org])


SEEDS = range(3301, 3306)


def chosen_seed(kind):                                # the seed with the lowest validation RMSE
    return min(SEEDS, key=lambda g: train(kind, g)[2])


LABELS = {"mlp": "MLP", "lstm": "LSTM", "tr": "Transformer"}


def part1():
    print("data:", SOURCE, "|", N, "months")
    print("mean and standard deviation of the estimation period:", f(MU), f(SD))
    print("estimation windows, validation windows:", len(range(FIRST, NE)), len(range(NE, NV)))
    X = seq(Z, NE)
    for j in (9, 10, 11):
        show(f"target January 2018, step {j + 1} [z, sin, cos, r of the next month]", X[j])
    show("MLP input for January 2018 (12 values, sin, cos, r_t, r_(t-1))", flat(Z, NE))
    for kind in ("mlp", "lstm", "tr"):
        print(f"{LABELS[kind]}: {sum(p.numel() for p in CLASSES[kind](3301).parameters())} parameters")


def part2():
    m, k, rv, trace = train("mlp", 3301)
    for step, re, v in trace[:5] + trace[9::5]:
        print(f"MLP 3301, step {step:3d}: estimation RMSE {f(re)}, validation RMSE {f(v)}")
    print(f"step kept {k}, validation RMSE {f(rv)}")
    print("March 2024, forecast from February:", f(forecast("mlp", m, 266, 1)), "| actual", f(pi[266]))


def part3():
    for kind in ("lstm", "tr"):
        m, k, rv, trace = train(kind, 3301)
        for step, re, v in trace[1:10:2] + trace[14::5]:
            print(f"{LABELS[kind]} 3301, step {step:3d}: estimation RMSE {f(re)}, validation RMSE {f(v)}")
        print(f"{LABELS[kind]} 3301: step kept {k}, validation RMSE {f(rv)}")
    b = ols(pi, r, True, NE)
    print("seasonal AR + Ramadan: estimation RMSE", f(rmse([pi[t] - forecast_ar(b, r, True, pi[:t], 1) for t in range(3, NE)])), "(189 months)")
    print("seasonal AR + Ramadan: validation RMSE",
          f(rmse([pi[t] - forecast_ar(ols(pi, r, True, NE), r, True, pi[:t], 1) for t in range(NE, NV)])))


def part4():
    for kind in ("mlp", "lstm", "tr"):
        for g in SEEDS:
            m, k, rv, _ = train(kind, g)
            e = np.array([pi[o] - forecast(kind, m, o, 1) for o in range(NV, N)])
            print(f"{LABELS[kind]:11s} seed {g}: step {k:3d}, validation {f(rv)}, test at 1 month {f(rmse(e))}")
        print(f"{LABELS[kind]}: seed chosen on the validation period {chosen_seed(kind)}")


def part5():
    models = ["constant mean", "naive", "seasonal naive", "seasonal AR", "seasonal AR + Ramadan", "mlp", "lstm", "tr"]
    E = {(n, h): errors(n, h) for n in models for h in (1, 3, 12)}
    ram = r[np.arange(NV, N) + 1] > 0
    for n in models:
        print(f"{LABELS.get(n, n):24s} RMSE at 1, 3, 12 months: {' '.join(f(rmse(E[(n, h)])) for h in (1, 3, 12)) }"
              f" | 1 month, Ramadan {f(rmse(E[(n, 1)][ram]))}, others {f(rmse(E[(n, 1)][~ram]))}")
    print("mean error at 1 month (actual - forecast), benchmark, MLP, LSTM, Transformer:", " ".join(f(E[(n, 1)].mean()) for n in models[4:]))
    spreads = [np.std(pi[NV:N] - E[(n, 1)]) for n in models[4:]] + [np.std(pi[NV:N])]
    print("standard deviation of the 60 forecasts at 1 month, same models, then of the 60 actual values:", " ".join(f(x) for x in spreads))
    c = {h: np.mean([E[(n, h)] for n in ("mlp", "lstm", "tr")], axis=0) for h in (1, 3, 12)}
    print(f"{'average of 3 networks':24s} RMSE at 1, 3, 12 months: {' '.join(f(rmse(c[h])) for h in (1, 3, 12))}")


def part6():
    for n in ("mlp", "lstm", "tr", "average"):
        row = []
        for h in (1, 3, 12):
            e = (np.mean([errors(x, h) for x in ("mlp", "lstm", "tr")], axis=0) if n == "average" else errors(n, h))
            s, pv = diebold_mariano(e, errors("seasonal AR + Ramadan", h), h); row.append(f"{f(s, 3)} (p = {f(pv)})")
        print(f"{LABELS.get(n, n)} against seasonal AR + Ramadan, h = 1, 3, 12: " + "; ".join(row))


def part7():                                   # the last 60 estimation windows (2013-2017), or all of them?
    for kind in ("mlp", "lstm", "tr"):
        for start in (NE - 60, FIRST):
            t1 = [rmse([pi[o] - forecast(kind, train(kind, g, start)[0], o, 1) for o in range(NV, N)]) for g in SEEDS]
            v1 = [train(kind, g, start)[2] for g in SEEDS]
            print(f"{LABELS[kind]:11s} {NE - start:3d} windows: mean validation {f(np.mean(v1))} | test at 1 month, five seeds:",
                  " ".join(f(x) for x in t1), "| mean", f(np.mean(t1)))


PARTS = [part1, part2, part3, part4, part5, part6, part7]
if __name__ == "__main__":
    chosen = [int(a) for a in sys.argv[1:]] or range(1, len(PARTS) + 1)
    for k in chosen:
        print(f"--- part {k}")
        PARTS[k - 1]()
