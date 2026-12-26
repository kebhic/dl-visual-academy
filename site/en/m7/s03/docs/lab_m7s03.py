# ============================================================================================
#  Module 7, session 7.3 — A network that sees
#  A convolutional network written by hand: the forward pass, backpropagation, training, then a comparison with a logit and a dense network
#  Part 1: made-up numbers; 2: counting; 3 to 7: REAL pictures (Fashion-MNIST, Zalando, 2017)
#  Hicham Kebieche — University of Béjaïa          Python: NumPy
#  python lab_m7s03.py        all parts (a few minutes);   python lab_m7s03.py 3    one part only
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


# Where to read in the picture? Picture: c tables of n x n pixels, end to end. One row per position of the filter (or of the 2 x 2 square), one column per pixel read.
def read_conv(n, c, k=3):
    p = np.arange(n - k + 1)
    base = (p[:, None] * n + p).ravel()
    return np.stack([base + t * n * n + a * n + b for t in range(c) for a in range(k) for b in range(k)], 1)


def read_squares(n, c):
    p = np.arange(n // 2) * 2
    base = np.concatenate([(p[:, None] * n + p).ravel() + t * n * n for t in range(c)])
    return np.stack([base, base + 1, base + n, base + n + 1], 1)


# A layer: its type, where it reads, its weights W (inputs x outputs) and its constants b. Starting weights: normal numbers x square root(2 / inputs).
def build(plan, seed):
    N, M, i = normals(seed, 90000), [], 0
    for name, *q in plan:
        c = {"name": name}
        if name == "conv":
            n, e, s = q
            c["where"], e = read_conv(n, e), 9 * e
        elif name == "max":
            c["where"] = read_squares(*q)
        elif name == "dense":
            e, s = q
        if name in ("conv", "dense"):
            c["W"], c["b"], i = N[i:i + e * s].reshape(s, e).T * np.sqrt(2 / e), np.zeros(s), i + e * s
        M.append(c)
    return M


# The forward pass. Each layer keeps what we will need to come back.
def forward(M, X):
    for c in M:
        if c["name"] == "conv":
            c["P"] = X[:, c["where"]]
            X = (c["P"] @ c["W"] + c["b"]).transpose(0, 2, 1).reshape(len(X), -1)
        elif c["name"] == "relu":
            c["active"] = X > 0
            X = X * c["active"]
        elif c["name"] == "max":
            Q = X[:, c["where"]]
            c["which"], c["size"] = Q.argmax(2), X.shape
            X = Q.max(2)
        else:
            c["P"] = X
            X = X @ c["W"] + c["b"]
    return X


# The backward pass: D is the derivative of the loss with respect to the output of the layer. Record the derivatives of the weights, then go back up.
def backward(M, D):
    for j in reversed(range(len(M))):
        c = M[j]
        if c["name"] == "conv":
            n, p, K = c["P"].shape
            D = D.reshape(n, -1, p).transpose(0, 2, 1).reshape(n * p, -1)
            c["dW"], c["db"] = c["P"].reshape(n * p, K).T @ D, D.sum(0)
            if j > 0:
                Q, D = (D @ c["W"].T).reshape(n, p, K), np.zeros((n, c["where"].max() + 1))
                for k in range(K):
                    D[:, c["where"][:, k]] += Q[:, :, k]
        elif c["name"] == "relu":
            D = D * c["active"]
        elif c["name"] == "max":
            Q, D = D, np.zeros(c["size"])
            for k in range(4):
                D[:, c["where"][:, k]] = Q * (c["which"] == k)
        else:
            c["dW"], c["db"], D = c["P"].T @ D, D.sum(0), D @ c["W"].T


# Ten scores -> ten probabilities (softmax) -> the loss: minus the logarithm of the probability of the right class. Also returns the derivative.
def loss(S, y):
    E = np.exp(S - S.max(1, keepdims=True))
    p = E / E.sum(1, keepdims=True)
    return -np.mean(np.log(p[np.arange(len(y)), y])), (p - (y[:, None] == np.arange(10))) / len(y)


def predict(M, X):
    return np.concatenate([forward(M, X[i:i + 1000]).argmax(1) for i in range(0, len(X), 1000)])


def correct(M, X, rows):
    return 100 * np.mean(predict(M, X[rows]) == ITEM[rows])


# Training: twelve epochs, batches of 100 pictures, Adam optimiser (session 1.5), a step that gets smaller. Returns the network and its history.
def train(plan, X=PIXELS, seed=7300, epochs=12, step=0.01):
    M, h, t = build(plan, seed), [], 0
    A = [(c, a) for c in M if "W" in c for a in ("W", "b")]
    m, v = [np.zeros_like(c[a]) for c, a in A], [np.zeros_like(c[a]) for c, a in A]
    U = uniforms(seed + 730000, 6000 * epochs).reshape(epochs, 6000)
    for e in range(epochs):
        shuffle, L = np.argsort(U[e]), 0
        for i in range(0, 6000, 100):
            q, t = shuffle[i:i + 100], t + 1
            l, D = loss(forward(M, X[q]), ITEM[q])
            backward(M, D)
            L += l / 60
            for k, (c, a) in enumerate(A):
                d = c["d" + a]
                m[k], v[k] = 0.9 * m[k] + 0.1 * d, 0.999 * v[k] + 0.001 * d**2
                c[a] = c[a] - step * (1 - e / epochs) * (m[k] / (1 - 0.9**t)) / (np.sqrt(v[k] / (1 - 0.999**t)) + 1e-8)
        h.append((L, correct(M, X, TUNE)))
    return M, h


# The three networks: a logit (one layer), a dense network (one hidden layer of 100 neurons), a convolutional network.
LOGIT = [("dense", 784, 10)]
DENSE = [("dense", 784, 100), ("relu",), ("dense", 100, 10)]
CONV = [("conv", 28, 1, 8), ("relu",), ("max", 26, 8), ("conv", 13, 8, 16), ("relu",), ("max", 11, 16), ("dense", 400, 10)]
SHUFFLED = np.arange(784) * 295 % 784  # the pixels, shuffled in the same way in all the pictures (session 7.1)
done = {}


def network(name, plan, X=PIXELS):  # train each network only once
    if name not in done:
        done[name] = train(plan, X)
    return done[name]


def count_weights(M):
    return sum(c["W"].size + c["b"].size for c in M if "W" in c)


def shift(X, d):
    S = np.zeros((len(X), 28, 28))
    S[:, :, d:] = X.reshape(-1, 28, 28)[:, :, :28 - d]
    return S.reshape(-1, 784)


def row(v, k=0):
    return " ".join(f(a, k) for a in v)


def part1():
    x, w, v, y = np.array([0, 2, 1.0]), np.array([1, 0.5]), 2.0, 4.0
    for moment in ("start", "after one step"):
        s = np.array([w @ x[:2], w @ x[1:]])
        k = s.argmax()
        r = v * s[k] - y
        print(f"{moment}: responses {row(s, 2)}, maximum {f(s[k])}, output {f(v * s[k])}, loss {f(r**2 / 2, 3)}")
        dw, dv = r * v * x[k:k + 2], r * s[k]
        print(f"   derivatives: filter {row(dw, 2)}, last weight {f(dv)}")
        w, v = w - 0.01 * dw, v - 0.01 * dv


def part2():
    M = build(CONV, 7300)
    X = PIXELS[:1]
    print("input: 1 table of 28 x 28, 784 numbers")
    for c, t in zip(M, ("8 tables of 26 x 26", "", "8 tables of 13 x 13", "16 tables of 11 x 11", "", "16 tables of 5 x 5", "10 scores")):
        X = forward([c], X)
        if t:
            print(f"{c['name']}: {t}, {X.shape[1]} numbers, {count_weights([c])} weights")
    print(f"weights in all: convolutions {count_weights(M)}, logit {count_weights(build(LOGIT, 1))}, dense {count_weights(build(DENSE, 1))}")


# Is the backpropagation right? Move a weight by a hair, and watch the loss move. A really thin hair (one ten-millionth): the maximum has corners.
def part3():
    M, X, y = build(CONV, 7300), PIXELS[:20], ITEM[:20]
    backward(M, loss(forward(M, X), y)[1])
    for j, name in ((0, "first convolution"), (3, "second convolution"), (6, "dense layer")):
        W, r = M[j]["W"], []
        for i in (1, 4, 7):
            d = M[j]["dW"][i, 2]
            W[i, 2] += 1e-7
            up = loss(forward(M, X), y)[0]
            W[i, 2] -= 2e-7
            down = loss(forward(M, X), y)[0]
            W[i, 2] += 1e-7
            r.append((d, (up - down) / 2e-7))
        print(f"{name}: backpropagation {row([a for a, b in r], 5)}; by moving the weight {row([b for a, b in r], 5)}")


def part4():
    M, h = network("conv", CONV)
    for e, (l, r) in enumerate(h, 1):
        print(f"epoch {e}: loss {f(l, 3)}, correct on the tuning set {f(r, 1)}%")
    print(f"correct: learning {f(correct(M, PIXELS, LEARN), 1)}%, test {f(correct(M, PIXELS, TEST), 1)}%")


def part5():
    for name, plan in (("logit", LOGIT), ("dense", DENSE), ("conv", CONV)):
        M, h = network(name, plan)
        print(f"{name}: {count_weights(M)} weights, correct: learning {f(correct(M, PIXELS, LEARN), 1)}%, tuning {f(h[-1][1], 1)}%, test {f(correct(M, PIXELS, TEST), 1)}%")
    r = predict(M, PIXELS[TEST]) == ITEM[TEST]
    print("conv, by class: " + ", ".join(f"{c} {f(100 * np.mean(r[ITEM[TEST] == j]), 0)}" for j, c in enumerate(CLASSES)))


# Two tests: push the test pictures; shuffle the pixels everywhere, then learn everything again.
def part6():
    for name, plan in (("logit", LOGIT), ("dense", DENSE), ("conv", CONV)):
        M = network(name, plan)[0]
        print(f"{name}, shift 0 1 2 3 4: " + row([100 * np.mean(predict(M, shift(PIXELS[TEST], d)) == ITEM[TEST]) for d in range(5)], 1))
    X = PIXELS[:, SHUFFLED]
    for name, plan in (("dense", DENSE), ("conv", CONV)):
        print(f"{name}, shuffled pixels: correct on the test {f(correct(network(name + ' shuffled', plan, X)[0], X, TEST), 1)}%")


# Look at the first eight filters: their nine weights, then what we lose if we switch the filter off.
def part7():
    M = network("conv", CONV)[0]
    W, b, r = M[0]["W"].copy(), M[0]["b"].copy(), correct(M, PIXELS, TEST)
    for j in range(8):
        M[0]["W"], M[0]["b"] = W * (np.arange(8) != j), b * (np.arange(8) != j)
        print(f"filter {j + 1}: " + " | ".join(row(W[k:k + 3, j], 2) for k in (0, 3, 6)) + f"; switched off: {f(correct(M, PIXELS, TEST) - r, 1)} points")
    M[0]["W"], M[0]["b"] = W, b


PARTS = [part1, part2, part3, part4, part5, part6, part7]
if __name__ == "__main__":
    chosen = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in chosen:
        print(f"--- part {k}")
        PARTS[k - 1]()
