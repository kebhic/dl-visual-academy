# ============================================================================================
#  Module 7, session 7.4 — Learning from few pictures
#  Reuse a network already trained on other items: keep its stages, estimate again only the last layer
#  Part 1: made-up numbers; 2 to 7: REAL pictures (Fashion-MNIST, Zalando, 2017); the movement of the objects is SIMULATED
#  Hicham Kebieche — University of Béjaïa          Python: NumPy
#  python lab_m7s04.py        all parts (a few minutes);   python lab_m7s04.py 3    one part only
# ============================================================================================
import gzip
import math
import sys
import numpy as np


def f(v, k=2):
    v = 0.0 if abs(v) < 0.5 * 10.0**-k else v
    return f"{v:.{k}f}"


# Park and Miller generator: x <- 16807 x mod (2^31 - 1); ten values thrown away. Uniform numbers, then normal ones (Box and Muller).
def uniforms(seed, n):
    x, u = seed, np.empty(n + 10)
    for i in range(n + 10):
        x = x * 16807 % 2147483647
        u[i] = x / 2147483647
    return u[10:]


def normals(seed, n):
    u = uniforms(seed, 2 * n).reshape(n, 2)
    return np.sqrt(-2 * np.log(u[:, 0])) * np.cos(2 * np.pi * u[:, 1])


# The pictures, one per row: 12,000 fashion items, 28 x 28 pixels, from 0 (black) to 1 (white), stored line after line. 6,000 to learn, 2,000 to tune, 4,000 to test.
CLASSES = ("t-shirt", "trousers", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle boot")
bytes = np.frombuffer(gzip.open("articles.gz").read(), np.uint8).reshape(12000, 785)
ITEM, PIXELS = bytes[:, 0].astype(int), bytes[:, 1:] / 255
LEARN, TUNE, TEST = slice(0, 6000), slice(6000, 8000), slice(8000, 12000)


# Three experiments. In each one, the source network has learnt some items; it has never been shown the "target" items.
TARGETS = {"A": [0, 5, 8, 9], "B": [2, 3, 4, 6, 9], "C": [1, 3, 4, 7, 8]}


# Move the objects: each picture is pushed at random, by 0 to 5 pixels, in both directions. Black comes in from the borders.
def push(X, seed, m=5):
    n = len(X)
    d = np.floor((2 * m + 1) * uniforms(seed, 2 * n)).astype(int).reshape(n, 2) - m
    A, S, i = X.reshape(n, 28, 28), np.zeros((n, 28 * 28)), np.arange(28)
    for a in range(-m, m + 1):
        for b in range(-m, m + 1):
            q = np.where((d[:, 0] == a) & (d[:, 1] == b))[0]
            if len(q):
                Z = np.zeros((len(q), 28, 28))
                Z[:, max(a, 0):28 + min(a, 0), max(b, 0):28 + min(b, 0)] = A[q, max(-a, 0):28 + min(-a, 0), max(-b, 0):28 + min(-b, 0)]
                S[q] = Z.reshape(len(q), -1)
    return S


# Where to read in the picture? Picture: c tables of n x n pixels, end to end. One row per position of the filter (or of the 2 x 2 square), one column per pixel read.
def read_conv(n, c, k=3):
    p = np.arange(n - k + 1)
    base = (p[:, None] * n + p).ravel()
    return np.stack([base + t * n * n + a * n + b for t in range(c) for a in range(k) for b in range(k)], 1)


def read_squares(n, c):
    p = np.arange(n // 2) * 2
    base = np.concatenate([(p[:, None] * n + p).ravel() + t * n * n for t in range(c)])
    return np.stack([base, base + 1, base + n, base + n + 1], 1)


# The source network: three stages (16, 32, 64 filters), then the maximum of each of the last 64 tables. A picture becomes 64 features.
PLAN = ((28, 1, 16), (13, 16, 32), (5, 32, 64))  # size of the tables read, how many, number of filters


def trained_network(name):
    with open("sources.csv", encoding="utf-8") as h:
        L = [l.split(",") for l in h.read().split()[1:]]
    M = []
    for j, (n, e, s) in enumerate(PLAN, 1):
        v = np.array([float(p) for r, c, p in L if r == name and c == str(j)])
        M.append((v[:9 * e * s].reshape(s, 9 * e).T, v[9 * e * s:]))
    return M


# The control: the same network, never trained (random weights).
def random_network(seed=7400):
    N, M, i = normals(seed, 25000), [], 0
    for n, e, s in PLAN:
        M.append((N[i:i + 9 * e * s].reshape(s, 9 * e).T * np.sqrt(2 / (9 * e)), np.zeros(s)))
        i += 9 * e * s
    return M


def features(M, X):
    L = []
    for i in range(0, len(X), 500):
        Z = X[i:i + 500]
        for j, (n, e, s) in enumerate(PLAN):
            Z = np.maximum(Z[:, read_conv(n, e)] @ M[j][0] + M[j][1], 0).transpose(0, 2, 1)  # pictures x filters x positions
            Z = Z.reshape(len(Z), -1)[:, read_squares(n - 2, s)].max(2) if j < 2 else Z.max(2)
        L.append(Z)
    return np.vstack(L)


# The last layer: one penalised regression per class (session 7.2). The penalty is chosen by leaving one picture out, each in turn.
def last_layer(Z, y, K, L=10.0**np.arange(-6, 2)):
    n, m, Y = len(Z), Z.mean(0), (y[:, None] == np.arange(K)) * 1.0
    A, q = Z - m, Y.mean(0)
    v, U = np.linalg.eigh(A @ A.T)
    v = np.maximum(v, 0)
    r = []
    for l in L * v.max():
        H = (U * (v / (v + l))) @ U.T + 1 / n  # the "hat" matrix: predictions = H y
        r.append(np.sum(((Y - H @ Y) / (1 - np.diag(H))[:, None])**2))
    l = L[int(np.argmin(r))] * v.max()
    b = A.T @ (U @ ((U.T @ (Y - q)) / (v + l)[:, None]))
    return lambda Q: ((Q - m) @ b + q).argmax(1)


# Twenty draws: k labelled pictures per class, taken at random. Returns a list of picture numbers.
def draws(target, k, seed=7410, times=20):
    y, L = ITEM[:8000], []
    U = uniforms(seed, 8000 * times).reshape(times, 8000)
    for t in range(times):
        shuffle = np.argsort(U[t])
        L.append(np.concatenate([shuffle[y[shuffle] == c][:k] for c in target]))
    return L


# The success rate, for each draw, of a linear model applied to the variables Z.
def trials(Z, name, k, times=20):
    target = TARGETS[name]
    test = np.where(np.isin(ITEM, target) & (np.arange(12000) >= 8000))[0]
    truth, y, r = np.searchsorted(target, ITEM[test]), np.repeat(np.arange(len(target)), k), []
    for i in draws(target, k, times=times):
        r.append(100 * np.mean(last_layer(Z[i], y, len(target))(Z[test]) == truth))
    return np.array(r)


PUSHED = push(PIXELS, 7405)
done = {}


def variables(what, name, X, key):  # compute the features only once
    if what == "pixels":
        return X
    c = (what, name if what == "trained" else "", key)
    if c not in done:
        done[c] = features(trained_network(name) if what == "trained" else random_network(), X)
    return done[c]


def row(v, k=0):
    return " ".join(f(a, k) for a in v)


# A table: three sets of variables, five numbers of labels.
def table_of(X, key, K=(5, 10, 20, 50, 100)):
    print("labels per class: " + " ".join(map(str, K)))
    for what in ("pixels", "random", "trained"):
        r = [trials(variables(what, "A", X, key), "A", k) for k in K]
        print(f"{what}: mean {row([a.mean() for a in r], 1)}; standard deviation {row([a.std() for a in r], 1)}")


def part1():
    z, y = np.array([1, 2, 4, 5.0]), np.array([0, 0, 1, 1.0])
    for l in (0, 5):
        a = z - z.mean()
        p = np.sum(a * (y - y.mean())) / (np.sum(a * a) + l)
        c = y.mean() - p * z.mean()
        print(f"penalty {l}: slope {f(p)}, constant {f(c)}, prediction for z = 3.5: {f(c + p * 3.5)}")
    e, h = 0 - (-0.4 + 0.3 * 1), 1 / 4 + 4 / 10
    print(f"picture 1 left out: ordinary error {f(e)}, weight h {f(h)}, error without it {f(e / (1 - h), 3)}")


def part2():
    M = trained_network("A")
    n = [W.size + b.size for W, b in M]
    print(f"weights kept, per stage: {row(n)}; in all {sum(n)}; features per picture: 64")
    print(f"weights estimated again for 4 classes: {4 * 65}")
    for name, target in TARGETS.items():
        print(f"experiment {name}, new items: " + ", ".join(CLASSES[c] for c in target))


def part3():
    table_of(PIXELS, "centred")


def part4():
    table_of(PUSHED, "pushed")


# Multiply your pictures: four pushed copies of each labelled picture.
def part5():
    M, target = trained_network("A"), TARGETS["A"]
    Z = variables("trained", "A", PUSHED, "pushed")
    test = np.where(np.isin(ITEM, target) & (np.arange(12000) >= 8000))[0]
    truth = np.searchsorted(target, ITEM[test])
    for k in (5, 10, 20):
        r = []
        for t, i in enumerate(draws(target, k)):
            C = features(M, push(PUSHED[np.tile(i, 4)], 7420000 + 1000 * k + 37 * t, 3))
            r.append(100 * np.mean(last_layer(np.vstack([Z[i], C]), np.tile(np.repeat(np.arange(4), k), 5), 4)(Z[test]) == truth))
        print(f"{k} labels per class, with four pushed copies: mean {f(np.mean(r), 1)}, standard deviation {f(np.std(r), 1)}")


def part6():
    for name in "ABC":
        for key, X in (("centred", PIXELS), ("pushed", PUSHED)):
            print(f"experiment {name}, pictures {key}, 20 labels: pixels, random, trained " + row([trials(variables(q, name, X, key), name, 20).mean() for q in ("pixels", "random", "trained")], 1))


def part7():
    for k in (5, 20):
        a, b = (trials(variables(q, "A", PUSHED, "pushed"), "A", k) for q in ("pixels", "trained"))
        print(f"{k} labels, twenty draws: pixels from {f(a.min(), 1)} to {f(a.max(), 1)}, trained from {f(b.min(), 1)} to {f(b.max(), 1)}; trained wins {np.sum(b > a)} times out of 20")


PARTS = [part1, part2, part3, part4, part5, part6, part7]
if __name__ == "__main__":
    chosen = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in chosen:
        print(f"--- part {k}")
        PARTS[k - 1]()
