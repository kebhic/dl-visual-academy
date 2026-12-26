# ============================================================================================
#  Module 7, session 7.2 — Convolution
#  A small filter that slides over the picture: compute it, count its weights, learn it with a regression, then use it to classify
#  Part 1: made-up numbers; 2, 4, 6, 7: REAL pictures (Fashion-MNIST, Zalando, 2017); 3: counting; 5: real pictures, SIMULATED noise
#  Hicham Kebieche — University of Béjaïa          Python: NumPy
#  python lab_m7s02.py        all parts (less than a minute);   python lab_m7s02.py 3    one part only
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


# The pictures: 12,000 fashion items, 28 x 28 pixels, from 0 (black) to 1 (white). 6,000 to learn, 2,000 to tune, 4,000 to test.
CLASSES = ("t-shirt", "trousers", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle boot")
bytes = np.frombuffer(gzip.open("articles.gz").read(), np.uint8).reshape(12000, 785)
ITEM, PICTURES = bytes[:, 0].astype(int), bytes[:, 1:].reshape(12000, 28, 28) / 255
LEARN, TUNE, TEST = slice(0, 6000), slice(6000, 8000), slice(8000, 12000)


# Convolution: put the filter w on each square of the picture, multiply cell by cell, add up. X: pictures x lines x columns.
def convolution(X, w):
    k, l = w.shape
    h, c = X.shape[1] - k + 1, X.shape[2] - l + 1
    S = np.zeros((len(X), h, c))
    for a in range(k):
        for b in range(l):
            S += w[a, b] * X[:, a:a + h, b:b + c]
    return S


# Four edge filters written by hand: vertical, horizontal, and the two diagonals.
VERTICAL = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1.0]])
HORIZONTAL = VERTICAL.T
DIAGONAL = np.array([[0, 1, 1], [-1, 0, 1], [-1, -1, 0.0]])
FILTERS = [VERTICAL, HORIZONTAL, DIAGONAL, DIAGONAL[:, ::-1]]


# Pooling: the mean (or the maximum) of each k x k square. Returns one row per picture.
def pool(S, k, how=np.mean):
    h, c = S.shape[1] // k, S.shape[2] // k
    return how(S[:, :h * k, :c * k].reshape(len(S), h, k, c, k), axis=(2, 4)).reshape(len(S), h * c)


# The features of a picture: each filter, its positive part and its negative part, then the pooling.
def features(X, filters=FILTERS, k=4, how=np.mean):
    L = []
    for w in filters:
        S = convolution(X, w)
        L += [pool(np.maximum(S, 0), k, how), pool(np.maximum(-S, 0), k, how)]
    return np.hstack(L)


def pixels(X):
    return X.reshape(len(X), -1)


def squares(X):
    return pool(X, 4)


# A linear classifier: ten regressions ("is it a bag: 0 or 1?"), with a penalty; we choose the largest of the ten answers.
def classify(Z, y, penalty):
    m, Y = Z.mean(0), (y[:, None] == np.arange(10)) * 1.0
    A = Z - m
    b = np.linalg.solve(A.T @ A + penalty * len(A) * np.eye(A.shape[1]), A.T @ (Y - Y.mean(0)))
    return lambda Q: ((Q - m) @ b + Y.mean(0)).argmax(1)


# The penalty is chosen on the 2,000 tuning pictures, never on the test.
def train(see, X=PICTURES[LEARN], y=ITEM[LEARN]):
    Z, V = see(X), see(PICTURES[TUNE])
    L = [0.0001, 0.001, 0.01, 0.1]
    r = [np.mean(classify(Z, y, a)(V) == ITEM[TUNE]) for a in L]
    a = L[int(np.argmax(r))]
    h = classify(Z, y, a)
    return (lambda X: h(see(X))), Z.shape[1], a


# Push the picture d columns to the right; black comes in on the left.
def shift(X, d):
    S = np.zeros_like(X)
    S[:, :, d:] = X[:, :, :X.shape[2] - d]
    return S


def correct(h, X, y):
    return 100 * np.mean(h(X) == y)


def row(v, k=0):
    return " ".join(f(a, k) for a in v)


def part1():
    x = np.array([[0, 0, 1, 1, 1]] * 5) * 1.0
    for name, w in (("vertical", VERTICAL), ("horizontal", HORIZONTAL)):
        print(f"5 x 5 picture, {name} filter: " + " | ".join(row(l) for l in convolution(x[None], w)[0]))
    for name, l in (("line", [0, 0, 0, 1, 1, 0, 0, 0]), ("shifted line", [0, 0, 0, 0, 1, 1, 0, 0])):
        s = convolution(np.array(l, float).reshape(1, 1, 8), np.array([[-1, 0, 1.0]]))[0, 0]
        print(f"{name}: response {row(s)}; sum of the positives {f(np.maximum(s, 0).sum(), 0)}, maximum {f(s.max(), 0)}")


# Which edges in which items? Share of vertical edges in the energy (sum of squares) of the two responses.
def part2():
    v, h = (np.sum(convolution(PICTURES[LEARN], w)**2, axis=(1, 2)) for w in (VERTICAL, HORIZONTAL))
    for c, name in enumerate(CLASSES):
        i = ITEM[LEARN] == c
        print(f"{name}: {i.sum()} pictures, share of vertical edges {f(100 * np.mean(v[i] / (v[i] + h[i])), 1)}%")


def part3():
    for n, k, p, s in ((5, 3, 0, 1), (28, 3, 0, 1), (28, 3, 1, 1), (28, 5, 2, 1), (28, 3, 1, 2), (28, 2, 0, 2)):
        print(f"picture {n}, filter {k}, padding {p}, stride {s}: output {(n + 2 * p - k) // s + 1}")
    print(f"from 28 x 28 to 26 x 26: dense layer {28 * 28 * 26 * 26 + 26 * 26} weights, one 3 x 3 filter {3 * 3 + 1} weights")


# Shift the picture, or shift the response: it is the same thing. Pictures placed on a black 40 x 40 background, so that nothing is lost.
def part4():
    X = np.zeros((4000, 40, 40))
    X[:, 6:34, 6:34] = PICTURES[TEST]
    S, D = convolution(X, VERTICAL), convolution(shift(X, 3), VERTICAL)
    print(f"filter then shift, shift then filter: largest gap {f(np.abs(shift(S, 3) - D).max(), 6)}")
    print(f"mean of the positive responses: largest gap {f(np.abs(np.maximum(S, 0).mean((1, 2)) - np.maximum(D, 0).mean((1, 2))).max(), 6)}")
    for d in (1, 2, 3, 4):
        print(f"picture and picture shifted by {d}: correlation of the pixels {f(np.mean([np.corrcoef(a.ravel(), b.ravel())[0, 1] for a, b in zip(X, shift(X, d))]))}")


# Learning a filter = a regression. Each 3 x 3 square is an observation, its nine pixels are the variables, the response is y.
def part5():
    for n in (1, 20):
        X = PICTURES[:n]
        Z = np.column_stack([X[:, a:a + 26, b:b + 26].ravel() for a in range(3) for b in range(3)])
        y = convolution(X, VERTICAL).ravel() + 0.5 * normals(7250, 676 * n)
        V = np.linalg.inv(Z.T @ Z)
        w = V @ (Z.T @ y)
        s = np.sqrt(np.sum((y - Z @ w)**2) / (len(y) - 9) * np.diag(V))
        print(f"{n} picture(s), {len(y)} squares: filter " + " | ".join(row(w[j:j + 3], 2) for j in (0, 3, 6)) + f"; standard errors from {f(s.min(), 3)} to {f(s.max(), 3)}")


def part6():
    for name, see in (("raw pixels", pixels), ("means of 4 x 4 squares, no filter", squares), ("four filters, then 4 x 4 means", features)):
        h, p, a = train(see)
        r = h(PICTURES[TEST]) == ITEM[TEST]
        print(f"{name}: {p} variables, penalty {f(a, 4)}, correct on the test {f(100 * r.mean(), 1)}%")
        print("   " + ", ".join(f"{c} {f(100 * r[ITEM[TEST] == j].mean(), 0)}" for j, c in enumerate(CLASSES)))


# The test pictures are pushed to the right. The models do not change.
def part7():
    for name, see in (("raw pixels", pixels), ("filters, 4 x 4 means", features), ("filters, 13 x 13 means", lambda X: features(X, k=13))):
        h = train(see)[0]
        print(f"{name}, shift 0 1 2 3 4: " + row([correct(h, shift(PICTURES[TEST], d), ITEM[TEST]) for d in range(5)], 1))


PARTS = [part1, part2, part3, part4, part5, part6, part7]
if __name__ == "__main__":
    chosen = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in chosen:
        print(f"--- part {k}")
        PARTS[k - 1]()
