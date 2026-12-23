"""Module 0, séance 0.3 — Dérivées, gradient et règle de chaîne.
TP en Python (NumPy seul). Aucune donnée : la séance travaille sur des fonctions.

    python tp_m0s03.py        exécute les six parties
    python tp_m0s03.py 3      exécute seulement la partie 3
"""
import sys
import numpy as np


def f(v, k=4):
    """Un nombre écrit avec k décimales (même affichage qu'en R)."""
    return f"{v:.{k}f}"


def montrer(nom, v, k=4):
    """Affiche "nom : v1 v2 ..." avec k décimales."""
    v = np.ravel(np.asarray(v, dtype=float))
    v = np.where(np.abs(v) < 0.5 * 10**-k, 0.0, v)  # évite l affichage -0.0000
    print(f"{nom} : " + " ".join(f(a, k) for a in v))


def derivee(fn, x, h=1e-5):
    """Dérivée numérique par différence centrée."""
    return (fn(x + h) - fn(x - h)) / (2 * h)


def gradient(fn, x, h=1e-5):
    """Gradient numérique : une différence centrée par coordonnée."""
    x = np.asarray(x, dtype=float)
    g = np.zeros(len(x))
    for j in range(len(x)):
        e = np.zeros(len(x))
        e[j] = h
        g[j] = (fn(x + e) - fn(x - e)) / (2 * h)
    return g


def sigma(z):
    """Fonction logistique (sigmoïde)."""
    return 1 / (1 + np.exp(-z))


def partie1():
    perte = lambda w: (w - 1) ** 2
    h = np.array([1, 0.1, 0.01, 0.001])
    montrer("pentes des sécantes en 4, h = 1 0,1 0,01 0,001", (perte(4 + h) - perte(4)) / h)
    montrer("dérivée exacte 2(w - 1) en 4", 2 * (4 - 1))
    montrer("différence centrée en 4", derivee(perte, 4))


def partie2():
    montrer("(3x^2 + 2x)' en 1 : exacte, numérique", [6 * 1 + 2, derivee(lambda x: 3 * x**2 + 2 * x, 1)])
    montrer("(e^x)' en 0 : exacte, numérique", [np.exp(0), derivee(np.exp, 0.0)])
    montrer("(ln x)' en 2 : exacte, numérique", [1 / 2, derivee(np.log, 2.0)])
    z = np.array([0, 2, 4])
    montrer("sigma'(z) = sigma(1 - sigma), z = 0 2 4", sigma(z) * (1 - sigma(z)))
    montrer("sigma'(z) numérique, z = 0 2 4", [derivee(sigma, float(a)) for a in z])


def partie3():
    x, y, w = 2, 3, 1
    perte = lambda w: 0.5 * (w * x - y) ** 2
    u = w * x - y
    montrer("u = wx - y ; dl/du = u ; du/dw = x", [u, u, x])
    montrer("dl/dw par la chaîne, puis numérique", [u * x, derivee(perte, w)])
    montrer("(e^(-2x))' en 0 : chaîne, numérique", [-2 * np.exp(0), derivee(lambda x: np.exp(-2 * x), 0.0)])


def partie4():
    fab = lambda p: p[0] ** 2 * p[1]
    montrer("gradient de a^2 b en (1 ; 2) : exact", [2 * 1 * 2, 1**2])
    montrer("gradient de a^2 b en (1 ; 2) : numérique", gradient(fab, [1, 2]))
    g = lambda p: p[0] ** 2 + 3 * p[1] ** 2
    p = np.array([2.0, 1.0])
    p1 = p - 0.1 * np.array([2 * p[0], 6 * p[1]])
    montrer("un pas sur a^2 + 3b^2 depuis (2 ; 1)", p1)
    montrer("g avant, g après", [g(p), g(p1)])


def partie5():
    x = np.array([1, 2, 3, 4])
    y = np.array([2, 4, 5, 7])
    X = np.column_stack([np.ones(4), x])
    scr = lambda b: np.sum((y - X @ b) ** 2)
    grad = lambda b: -2 * X.T @ (y - X @ b)
    for b in (np.array([0.0, 0.0]), np.array([0.5, 1.6])):
        montrer(f"en ({f(b[0], 1)} ; {f(b[1], 1)}) : gradient exact, numérique, SCR", np.concatenate([grad(b), gradient(scr, b), [scr(b)]]))
    b = np.array([0.0, 0.0])
    b = b - 0.01 * grad(b)
    montrer("un pas, eta = 0,01 : beta, puis SCR", np.concatenate([b, [scr(b)]]))
    for _ in range(999):
        b = b - 0.01 * grad(b)
    montrer("après 1000 pas : beta", b)


def partie6():
    w = 1.0
    u, v = 2 * w, w**2
    chemin_u, chemin_v = v * 2, u * 2 * w
    montrer("chemin par u, chemin par v, somme", [chemin_u, chemin_v, chemin_u + chemin_v])
    montrer("dérivée de 2w^3 en 1 : numérique", derivee(lambda w: 2 * w**3, 1.0))
    montrer("e^x en 0, différence avant h = 0,001", (np.exp(0.001) - 1) / 0.001, 7)
    montrer("e^x en 0, différence centrée h = 0,001", (np.exp(0.001) - np.exp(-0.001)) / 0.002, 7)
    montrer("e^x en 0, différence avant h = 1e-12", (np.exp(1e-12) - 1) / 1e-12, 7)


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6]

if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, len(PARTIES) + 1)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
