# ============================================================================================
#  Module 9, séance 9.1 — Résumer sans perdre
#  Quelques nombres pour une image de 196 points : composantes principales ou autoencodeur ? Et pour 36 années d'inflation ?
#  Partie 1 : nombres inventés ; 2 à 5 et 7 : images RÉELLES (Fashion-MNIST) ; 6 : données RÉELLES (Banque mondiale)
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m9s01.py        toutes les parties (une demi-minute) ;   python tp_m9s01.py 3    une seule partie
# ============================================================================================
import csv
import gzip
import sys
import numpy as np


def f(v, k=2):
    v = 0.0 if abs(v) < 0.5 * 10.0**-k else v
    return f"{v:.{k}f}"


def ligne(v, k=2):
    return " ".join(f(a, k) for a in v)


# Générateur de Park et Miller, puis nombres « normaux » par Box et Muller (deux nombres par paire).
def uniformes(graine, n):
    x, u = graine, [0.0] * (n + 10)
    for i in range(n + 10):
        x = x * 16807 % 2147483647
        u[i] = x / 2147483647
    return np.array(u[10:])


def normales(u):
    r, a = np.sqrt(-2 * np.log(u[0::2])), 2 * np.pi * u[1::2]
    return np.column_stack([r * np.cos(a), r * np.sin(a)]).ravel()


# Les images de la séance 7.1 : 12 000 articles de mode. On réduit 28 x 28 points à 14 x 14, en faisant la moyenne de quatre points voisins.
octets = np.frombuffer(gzip.open("articles.gz").read(), np.uint8).reshape(12000, 785)
ARTICLE, GRAND = octets[:, 0].astype(int), octets[:, 1:] / 255
IMAGES = GRAND.reshape(12000, 14, 2, 14, 2).mean((2, 4)).reshape(12000, 196)
APP, TEST = IMAGES[:6000], IMAGES[8000:]  # 6 000 images pour apprendre, 4 000 jamais vues


# La part gardée : 1 moins l'erreur de reconstruction, divisée par la dispersion autour de l'image moyenne.
def part(X, R, m):
    return 1 - np.sum((X - R)**2) / np.sum((X - m)**2)


# Les composantes principales : les d directions qui gardent le plus. Résumer : projeter ; reconstruire : revenir.
def composantes(A, d):
    m = A.mean(0)
    C = (A - m).T @ (A - m)
    return m, np.linalg.eigh(C)[1][:, ::-1][:, :d]


def projeter(X, m, V):
    return m + (X - m) @ V @ V.T


# L'autoencodeur : p nombres -> H neurones -> d nombres (le code) -> H neurones -> p nombres. Sans couche courbe si H = 0.
def coder(X, m, W):
    h = X - m
    return h @ W[0] + W[1] if len(W) == 4 else np.tanh(h @ W[0] + W[1]) @ W[2] + W[3]


def decoder(z, m, W):
    return m + (z @ W[2] + W[3] if len(W) == 4 else np.tanh(z @ W[4] + W[5]) @ W[6] + W[7])


# Apprendre : montrer des images, comparer la copie à l'original, corriger les poids (Adam, pas décroissant).
def autoencodeur(A, d, graine, H=64, tours=4000, lot=64, pas=0.005, m=None):
    m = A.mean(0) if m is None else m
    n, p = A.shape
    tailles = [(p, d), (d, p)] if H == 0 else [(p, H), (H, d), (d, H), (H, p)]
    g, W = normales(uniformes(graine, sum(a * b + a * b % 2 for a, b in tailles))), []
    for a, b in tailles:
        W += [g[:a * b].reshape(a, b) / np.sqrt(a), np.zeros(b)]
        g = g[a * b + a * b % 2:]
    U = np.floor(n * uniformes(graine + 500000, lot * tours)).astype(int).reshape(tours, lot)
    M, V = [0 * w for w in W], [0 * w for w in W]
    for i in range(tours):
        couches = [A[U[i]] - m]
        for j in range(len(W) // 2):
            s = couches[-1] @ W[2 * j] + W[2 * j + 1]
            couches.append(np.tanh(s) if H > 0 and j in (0, 2) else s)
        e, G = 2 * (couches[-1] - couches[0]) / lot, [None] * len(W)
        for j in range(len(W) // 2 - 1, -1, -1):  # la rétropropagation, de la sortie vers l'entrée
            G[2 * j], G[2 * j + 1] = couches[j].T @ e, e.sum(0)
            e = e @ W[2 * j].T
            if H > 0 and j in (1, 3):
                e = e * (1 - couches[j]**2)
        for j in range(len(W)):
            M[j], V[j] = 0.9 * M[j] + 0.1 * G[j], 0.999 * V[j] + 0.001 * G[j]**2
            W[j] = W[j] - pas * (1 - i / tours) * (M[j] / (1 - 0.9**(i + 1))) / (np.sqrt(V[j] / (1 - 0.999**(i + 1))) + 1e-8)
    return m, W


MEMOIRE = {}


def reseau(d, n=6000):  # un autoencodeur entraîné sur n images, gardé en mémoire pour les parties suivantes
    if (d, n) not in MEMOIRE:
        MEMOIRE[(d, n)] = autoencodeur(APP[:n], d, 910000 + 7919 * d + 13 * n)
    return MEMOIRE[(d, n)]


def copier(X, r):
    return decoder(coder(X, *r), *r)


def partie1():
    X = np.array([[2.0, 1], [1, 2]])
    for v in ((0.8, 0.6), (np.sqrt(0.5), np.sqrt(0.5))):
        z = X @ v
        R = np.outer(z, v)
        print(f"direction {ligne(v)} : codes {ligne(z)} ; copies {ligne(R[0])} et {ligne(R[1])} ; erreur {f(np.sum((X - R)**2))} ; part gardée {f(100 * (1 - np.sum((X - R)**2) / np.sum(X**2)), 1)} %")
    X = np.array([[-1.0, 1], [0, 0], [1, 1]])
    m, V = composantes(X, 1)
    print(f"trois points sur une courbe : droite {f(100 * part(X, projeter(X, m, V), m), 1)} % ; code z = x, copie (z, z au carré) : {f(100 * part(X, np.column_stack([X[:, 0], X[:, 0]**2]), m), 1)} %")


def partie2():
    print(f"une image : {APP.shape[1]} nombres ; 6000 images pour apprendre, 4000 jamais vues")
    for d in (1, 2, 4, 8, 16, 32, 64):
        m, V = composantes(APP, d)
        print(f"{d} nombres : composantes principales, part gardée {f(100 * part(TEST, projeter(TEST, m, V), m), 1)} %")


# Un autoencodeur sans courbe : deux multiplications de matrices, apprises par l'erreur. Que trouve-t-il ?
def partie3():
    for d in (1, 2):
        m, V = composantes(APP, d)
        r = autoencodeur(APP, d, 913000 + d, H=0, pas=0.01)
        Q = np.linalg.qr(r[1][2].T)[0]  # les directions du réseau, rendues perpendiculaires
        print(f"{d} nombres : composantes {f(100 * part(TEST, projeter(TEST, m, V), m), 1)} %, autoencodeur droit {f(100 * part(TEST, copier(TEST, r), m), 1)} % ; accord des directions {f(np.sum((V.T @ Q)**2) / d, 3)}")


def partie4():
    print(f"autoencodeur courbe, 2 nombres : {sum(w.size for w in reseau(2)[1])} poids")
    for d in (1, 2, 4, 8):
        m, V = composantes(APP, d)
        r = reseau(d)
        print(f"{d} nombres : composantes {f(100 * part(TEST, projeter(TEST, m, V), m), 1)} %, autoencodeur {f(100 * part(TEST, copier(TEST, r), m), 1)} % (images apprises : {f(100 * part(APP, copier(APP, r), m), 1)} %)")


# Le code dit-il quel est l'article ? On ne l'a jamais dit au réseau. On devine d'après les 15 images apprises au code le plus proche.
def deviner(Z, X):
    juste = 0
    for x, a in zip(X, ARTICLE[8000:8000 + len(X)]):
        v = ARTICLE[np.argsort(np.sum((Z - x)**2, 1), kind="stable")[:15]]
        juste += np.argmax(np.bincount(v, minlength=10)) == a
    return 100 * juste / len(X)


def partie5():
    for d in (2, 8):
        m, V = composantes(APP, d)
        r = reseau(d)
        print(f"{d} nombres, article deviné : composantes {f(deviner((APP - m) @ V, (TEST[:1000] - m) @ V), 1)} %, autoencodeur {f(deviner(coder(APP, *r), coder(TEST[:1000], *r)), 1)} %")
    print(f"196 nombres, article deviné : {f(deviner(APP, TEST[:1000]), 1)} %")


# L'inflation : chaque pays est une ligne de 36 années, réduite comme à la séance 8.5. On cache 20 pays, on apprend avec 69 ; dix fois.
def partie6():
    with open("inflation_pays.csv", encoding="utf-8") as h:
        M = np.array([[float(v) for v in l[2:]] for l in list(csv.reader(h))[1:] if max(float(v) for v in l[2:]) < 40])
    M = (M - M.mean(1, keepdims=True)) / np.sqrt(((M - M.mean(1, keepdims=True))**2).mean(1, keepdims=True))
    zero = np.zeros(36)
    U = uniformes(916001, 890).reshape(10, 89)
    for d in (1, 2, 4):
        s = np.zeros((10, 4))
        for k in range(10):
            o = np.argsort(U[k])
            A, B = M[o[:69]], M[o[69:]]
            V = np.linalg.eigh(A.T @ A)[1][:, ::-1][:, :d]
            r = autoencodeur(A, d, 916100 + 1009 * k + 97 * d, H=16, tours=1500, lot=32, pas=0.005, m=zero)
            s[k] = [part(A, A @ V @ V.T, 0), part(B, B @ V @ V.T, 0), part(A, copier(A, r), 0), part(B, copier(B, r), 0)]
        print(f"{d} nombres : pays appris, composantes {f(100 * s[:, 0].mean(), 1)} %, autoencodeur {f(100 * s[:, 2].mean(), 1)} % ; pays jamais vus, {f(100 * s[:, 1].mean(), 1)} % et {f(100 * s[:, 3].mean(), 1)} % ; composantes meilleures {np.sum(s[:, 1] > s[:, 3])} fois sur 10")


# Combien d'images faut-il à l'autoencodeur pour dépasser les composantes principales ?
def partie7():
    for n in (50, 200, 1000, 6000):
        m, V = composantes(APP[:n], 2)
        r = reseau(2, n)
        t = TEST.mean(0)
        print(f"{n} images : composantes {f(100 * part(TEST, projeter(TEST, m, V), t), 1)} %, autoencodeur {f(100 * part(TEST, copier(TEST, r), t), 1)} % ; sur les images apprises {f(100 * part(APP[:n], copier(APP[:n], r), m), 1)} %")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
