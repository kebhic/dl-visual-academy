# ============================================================================================
#  Module 7, session 7.1 — A picture is a table of numbers
#  Read a picture as numbers: mean, contrast, distance, neighbours, resolution, principal components
#  Part 1: made-up numbers; 2, 4, 5, 6, 7: REAL pictures (Fashion-MNIST, Zalando, 2017); 3: counting; 5: SIMULATED lighting
#  Hicham Kebieche — University of Béjaïa          Python: NumPy
#  python lab_m7s01.py        all parts (less than a minute);   python lab_m7s01.py 3    one part only
# ============================================================================================
import gzip
import sys
import numpy as np


def f(v, k=2):
    v = 0.0 if abs(v) < 0.5 * 10.0**-k else v
    return f"{v:.{k}f}"


# The pictures, one per row: 12,000 fashion items, 28 x 28 pixels, from 0 (black) to 1 (white), stored line after line. 6,000 to learn, 2,000 to tune, 4,000 to test.
CLASSES = ("t-shirt", "trousers", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle boot")
data = np.frombuffer(gzip.open("articles.gz").read(), np.uint8).reshape(12000, 785)
ITEM, PIXELS = data[:, 0].astype(int), data[:, 1:] / 255
LEARN, TUNE, TEST = slice(0, 6000), slice(6000, 8000), slice(8000, 12000)


# Mean and contrast (standard deviation of the pixels) of each picture; and the standardised picture.
def brightness(X):
    return X.mean(1)


def contrast(X):
    return np.sqrt(np.mean((X - X.mean(1, keepdims=True))**2, axis=1))


def standardise(X):
    return (X - brightness(X)[:, None]) / contrast(X)[:, None]


# Squared distances between each row of A and each row of B: |a|2 + |b|2 - 2 a.b
def distances(A, B):
    return np.sum(A**2, axis=1)[:, None] + np.sum(B**2, axis=1)[None] - 2 * A @ B.T


# The mean item of each class; a picture gets the class of the nearest mean item.
def mean_items(X, y):
    return np.array([X[y == c].mean(0) for c in range(10)])


def by_mean(X, y, Q):
    return distances(Q, mean_items(X, y)).argmin(1)


# The k nearest neighbours: they vote. If there is a tie, the smallest class wins.
def by_neighbours(X, y, Q, k=5):
    v = y[np.argsort(distances(Q, X), axis=1, kind="stable")[:, :k]]
    return np.array([(v == c).sum(1) for c in range(10)]).argmax(0)


def correct(r, where=TEST):
    return 100 * np.mean(r == ITEM[where])


# Lower the resolution: the mean of each k x k square.
def shrink(X, k):
    n = 28 // k
    return X.reshape(len(X), n, k, n, k).mean((2, 4)).reshape(len(X), n * n)


# Principal components: the directions in which pictures vary the most. Returns the mean, the directions (in columns) and the variances.
def components(X):
    m = X.mean(0)
    v, U = np.linalg.eigh((X - m).T @ (X - m) / len(X))
    return m, U[:, ::-1], v[::-1]


def row(v, k=0):
    return " ".join(f(a, k) for a in v)


def part1():
    A, B, C = np.tile([2, 2, 6, 6.0], 4), np.tile([1, 1, 3, 3.0], 4), np.full(16, 4.0)
    for name, x in (("A", A), ("B, less light", B), ("C, all grey", C)):
        print(f"picture {name}: mean {f(x.mean(), 0)}, contrast {f(contrast(x[None])[0], 0)}")
    print("A standardised, one line: " + row(standardise(A[None])[0, :4]) + "; B standardised, one line: " + row(standardise(B[None])[0, :4]))
    d = lambda a, b: np.sqrt(distances(a[None], b[None])[0, 0])
    print(f"distance from A to B {f(d(A, B))}; from A to C {f(d(A, C))}; from standardised A to standardised B {f(d(standardise(A[None])[0], standardise(B[None])[0]))}")
    for name, c in (("red", (255, 0, 0)), ("green", (0, 255, 0)), ("blue", (0, 0, 255)), ("yellow", (255, 255, 0))):
        print(f"{name}: grey {f(np.dot((0.299, 0.587, 0.114), c), 0)}")


def part2():
    X, y = PIXELS[LEARN], ITEM[LEARN]
    for c, name in enumerate(CLASSES):
        Z = X[y == c]
        print(f"{name}: mean {f(brightness(Z).mean())}, contrast {f(contrast(Z).mean())}, black pixels {f(100 * np.mean(Z == 0), 0)}%")


def part3():
    for name, h, l, c in (("fashion item", 28, 28, 1), ("colour thumbnail", 224, 224, 3), ("phone photo", 3000, 4000, 3)):
        print(f"{name}: {h} x {l} pixels, {c} table(s), {h * l * c} numbers, {f(h * l * c / 1e6, 3)} MB")


def part4():
    X, y = PIXELS[LEARN], ITEM[LEARN]
    print(f"nearest mean item: correct on the test {f(correct(by_mean(X, y, PIXELS[TEST])), 1)}%")
    L = (1, 3, 5, 10, 20)
    r = [correct(by_neighbours(X, y, PIXELS[TUNE], k), TUNE) for k in L]
    print("neighbours 1 3 5 10 20, correct on the tuning set: " + row(r, 1) + f"; choice {L[int(np.argmax(r))]}")
    k = L[int(np.argmax(r))]
    r = by_neighbours(X, y, PIXELS[TEST], k)
    print(f"{k} neighbours: correct on the test {f(correct(r), 1)}%")
    print("   " + ", ".join(f"{c} {f(100 * np.mean(r[ITEM[TEST] == j] == j), 0)}" for j, c in enumerate(CLASSES)))


# Another lighting: each pixel is multiplied by a, then b is added. Only the test pictures change.
def part5():
    X, y = PIXELS[LEARN], ITEM[LEARN]
    for a, b in ((1, 0), (0.5, 0), (0.25, 0), (0.5, 0.5)):
        Q = a * PIXELS[TEST] + b
        r = [by_neighbours(X, y, Q), by_neighbours(standardise(X), y, standardise(Q))]
        print(f"pixel x {f(a)} + {f(b)}: raw pixels {f(correct(r[0]), 1)}%; standardised pictures {f(correct(r[1]), 1)}%")


def part6():
    X, y = PIXELS[LEARN], ITEM[LEARN]
    for k in (1, 2, 4, 7, 14, 28):
        print(f"{28 // k} x {28 // k} pixels, {(28 // k)**2} numbers: correct on the test {f(correct(by_neighbours(shrink(X, k), y, shrink(PIXELS[TEST], k))), 1)}%")


def part7():
    X, y = PIXELS[LEARN], ITEM[LEARN]
    m, U, v = components(X)
    p = 100 * np.cumsum(v) / v.sum()
    print("components for 50 80 90 95 % of the variance: " + " ".join(str(int(np.sum(p < s)) + 1) for s in (50, 80, 90, 95)))
    for q in (2, 5, 10, 20, 50, 100):
        Z = [(A - m) @ U[:, :q] for A in (X, PIXELS[TEST])]
        print(f"{q} components: {f(p[q - 1], 1)}% of the variance, correct on the test {f(correct(by_neighbours(Z[0], y, Z[1])), 1)}%")


PARTS = [part1, part2, part3, part4, part5, part6, part7]
if __name__ == "__main__":
    for k in [int(a) for a in sys.argv[1:]] or range(1, 8):
        print(f"--- part {k}")
        PARTS[k - 1]()
