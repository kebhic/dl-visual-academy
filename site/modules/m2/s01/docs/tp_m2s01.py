"""Module 2, séance 2.1 — Des séries temporelles aux séquences.
TP en Python (NumPy seul).

    python tp_m2s01.py        exécute les six parties
    python tp_m2s01.py 3      exécute seulement la partie 3

Données : serie_ar1_simulee.csv, 300 valeurs SIMULÉES (simuler_series.py) d'un AR(1) :
y_t = 0,7 y_(t-1) + e_t. Aucune valeur ne décrit une économie réelle.
Découpage chronologique : estimation t <= 200, validation 201 à 250, test 251 à 300.
"""
import sys
import numpy as np

M = 2147483647


def f(v, k=4):
    """Un nombre écrit avec k décimales (même affichage qu'en R)."""
    return f"{v:.{k}f}"


def montrer(nom, v, k=4):
    """Affiche "nom : v1 v2 ..." avec k décimales."""
    v = np.ravel(np.asarray(v, dtype=float))
    v = np.where(np.abs(v) < 0.5 * 10**-k, 0.0, v)  # évite l affichage -0.0000
    print(f"{nom} : " + " ".join(f(a, k) for a in v))


class ParkMiller:
    """Générateur de Park et Miller : s <- 16807 s mod (2^31 - 1) ; dix valeurs jetées."""
    def __init__(self, graine):
        self.s = graine
        self.uniformes(10)

    def uniformes(self, n):
        u = np.empty(n)
        for i in range(n):
            self.s = (16807 * self.s) % M
            u[i] = self.s / M
        return u


def fenetres(y, p):
    """Fenêtres glissantes : ligne t = (y_(t-p), ..., y_(t-1)), pour t = p+1, ..., n."""
    return np.array([y[t - p:t] for t in range(p, len(y))])


def rmse(a, b):
    """Racine de l'erreur quadratique moyenne."""
    return np.sqrt(np.mean((a - b) ** 2))


def mco(X, y):
    """Moindres carrés avec constante : (a, b_1, ..., b_p)."""
    A = np.column_stack([np.ones(len(y)), X])
    return np.linalg.solve(A.T @ A, A.T @ y)


def prevoir(b, X):
    """Prévision d'un modèle linéaire estimé par mco."""
    return b[0] + X @ b[1:]


def mlp(X, y, H=4, pas=0.05, etapes=5000, graine=31):
    """MLP à une couche cachée de H neurones tanh, sortie linéaire, perte quadratique moyenne,
    descente de gradient ; poids de départ uniformes sur [-0,5 ; 0,5] (Park-Miller)."""
    g = ParkMiller(graine)
    p, m = X.shape[1], len(y)
    W1 = (g.uniformes(H * p) - 0.5).reshape(H, p)
    w2 = g.uniformes(H) - 0.5
    b1, b2 = np.zeros(H), 0.0
    for _ in range(etapes):
        A = np.tanh(X @ W1.T + b1)
        g_s = 2 * (A @ w2 + b2 - y) / m          # dérivée de la perte par rapport aux sorties
        g_z = np.outer(g_s, w2) * (1 - A ** 2)    # rétropropagation dans la couche cachée
        W1 -= pas * g_z.T @ X
        b1 -= pas * g_z.sum(axis=0)
        w2 -= pas * A.T @ g_s
        b2 -= pas * g_s.sum()
    return lambda Z: np.tanh(Z @ W1.T + b1) @ w2 + b2


def lire(fichier="serie_ar1_simulee.csv"):
    """La série simulée, dans l'ordre des dates."""
    return np.loadtxt(fichier, delimiter=",", skiprows=1)[:, 1]


def autocorr(y, k=1):
    """Autocorrélation d'ordre k (même définition que acf de R)."""
    d = y - y.mean()
    return np.sum(d[k:] * d[:-k]) / np.sum(d * d)


def partie1():
    y = lire()
    montrer("y_1 à y_4", y[:4])
    montrer("moyenne, écart-type", [y.mean(), y.std(ddof=1)], 3)
    montrer("autocorrélations, retards 1 à 3", [autocorr(y, k) for k in (1, 2, 3)], 3)
    ordre = np.argsort(ParkMiller(5).uniformes(300))
    montrer("autocorrélation 1, dates mélangées", autocorr(y[ordre]), 3)


def partie2():
    y = lire()
    X, cible = fenetres(y[:8], 3), y[3:8]
    for i in range(5):
        montrer(f"fenêtre {i + 1} -> cible", np.append(X[i], cible[i]), 2)
    X = fenetres(y, 3)
    t = np.arange(4, 301)                         # date de chaque cible
    print("dimensions de X :", X.shape[0], X.shape[1])
    print("fenêtres d'estimation, validation, test :", np.sum(t <= 200), np.sum((t > 200) & (t <= 250)), np.sum(t > 250))


def partie3():
    y = lire()
    va, te = np.arange(200, 250), np.arange(250, 300)  # indices Python des dates 201-250 et 251-300
    montrer("moyenne d'estimation", y[:200].mean())
    montrer("naïve : validation, test", [rmse(y[va], y[va - 1]), rmse(y[te], y[te - 1])])
    montrer("moyenne : validation, test", [rmse(y[va], y[:200].mean()), rmse(y[te], y[:200].mean())])


def partie4():
    y = lire()
    val = []
    for p in range(1, 13):
        X, cible, t = fenetres(y, p), y[p:], np.arange(p + 1, 301)
        b = mco(X[t <= 200], cible[t <= 200])
        e = (t > 200) & (t <= 250)
        val.append(rmse(cible[e], prevoir(b, X[e])))
        if p == 1:
            montrer("AR(1) : a, b_1", b)
        if p in (1, 12):
            montrer(f"AR({p}) : RMSE de test", rmse(cible[t > 250], prevoir(b, X[t > 250])))
    montrer("RMSE de validation, p = 1 à 6", val[:6])
    montrer("RMSE de validation, p = 7 à 12", val[6:])
    print("p retenu :", int(np.argmin(val)) + 1)


def partie5():
    y = lire()
    x, cible = y[:199], y[1:200]                  # neurone linéaire, p = 1, dates 2 à 200
    b, w = 0.0, 0.0
    for k in range(1, 101):
        r = b + w * x - cible
        b, w = b - 0.1 * 2 * np.mean(r), w - 0.1 * 2 * np.mean(r * x)
        if k in (1, 10, 100):
            montrer(f"neurone linéaire, pas {k} : b, w, perte", [b, w, np.mean((b + w * x - cible) ** 2)])
    for p in (1, 3):
        X, c, t = fenetres(y, p), y[p:], np.arange(p + 1, 301)
        reseau = mlp(X[t <= 200], c[t <= 200])
        montrer(f"MLP p = {p} : RMSE estimation, test", [rmse(c[t <= 200], reseau(X[t <= 200])), rmse(c[t > 250], reseau(X[t > 250]))])


def partie6():
    y = lire()
    z = 0.05 * np.arange(1, 301) + y               # série en niveau, avec une tendance
    X, c, t = fenetres(z, 3), z[3:], np.arange(4, 301)
    ordre = np.argsort(ParkMiller(77).uniformes(len(c)))
    decoupages = {"aléatoire": (np.sort(ordre[50:]), np.sort(ordre[:50])),
                  "chronologique": (np.where(t <= 250)[0], np.where(t > 250)[0])}
    for nom, (e, s) in decoupages.items():
        mu, sd = X[e].mean(), X[e].std()           # centrer-réduire avec l'estimation seule
        reseau = mlp((X[e] - mu) / sd, (c[e] - mu) / sd)
        prev = reseau((X[s] - mu) / sd) * sd + mu
        montrer(f"{nom} : RMSE de test MLP, AR(3)", [rmse(c[s], prev), rmse(c[s], prevoir(mco(X[e], c[e]), X[s]))])
        montrer(f"{nom} : plus haut niveau vu à l'estimation", c[e].max(), 2)
    d = np.diff(z)                                 # d[i] = z_(i+2) - z_(i+1)
    Xd, cd, td = fenetres(d, 3), d[3:], np.arange(5, 301)
    e, s = td <= 250, td > 250
    mu, sd = Xd[e].mean(), Xd[e].std()
    reseau = mlp((Xd[e] - mu) / sd, (cd[e] - mu) / sd)
    niveau = z[td[s] - 2] + reseau((Xd[s] - mu) / sd) * sd + mu   # dernier niveau connu + variation prévue
    montrer("différences, chronologique : RMSE de test MLP", rmse(z[td[s] - 1], niveau))


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6]

if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, len(PARTIES) + 1)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
