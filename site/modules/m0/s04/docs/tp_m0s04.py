"""Module 0, séance 0.4 — Espérance, variance, covariance.
TP en Python (NumPy seul).

    python tp_m0s04.py        exécute les six parties
    python tp_m0s04.py 4      exécute seulement la partie 4

Les tirages viennent du générateur de Park et Miller, le même qu'en R et qu'au module 1 :
les deux programmes produisent exactement les mêmes nombres.
Données de la partie 6 : menages_fictifs.csv, 600 ménages FICTIFS (simulés par
simuler_donnees.py). Aucune valeur ne décrit une économie réelle.
"""
import sys
import numpy as np

ETAT = [1]


def f(v, k=4):
    """Un nombre écrit avec k décimales (même affichage qu'en R)."""
    return f"{v:.{k}f}"


def montrer(nom, v, k=4):
    """Affiche "nom : v1 v2 ..." avec k décimales."""
    v = np.ravel(np.asarray(v, dtype=float))
    v = np.where(np.abs(v) < 0.5 * 10**-k, 0.0, v)  # évite l affichage -0.0000
    print(f"{nom} : " + " ".join(f(a, k) for a in v))


def graine(s):
    """Fixe l'état du générateur ; les dix premières valeurs sont jetées."""
    ETAT[0] = s
    alea(10)


def alea(k):
    """k nombres uniformes sur ]0 ; 1[ : s <- 16807 s modulo (2^31 - 1)."""
    out = np.empty(k)
    s = ETAT[0]
    for i in range(k):
        s = (16807 * s) % 2147483647
        out[i] = s / 2147483647
    ETAT[0] = s
    return out


def variance(v):
    """Variance avec division par n."""
    return np.mean((v - np.mean(v)) ** 2)


def covariance(a, b):
    """Covariance avec division par n."""
    return np.mean((a - np.mean(a)) * (b - np.mean(b)))


def correlation(a, b):
    """Corrélation : covariance divisée par les deux écarts-types."""
    return covariance(a, b) / np.sqrt(variance(a) * variance(b))


def lire(fichier="menages_fictifs.csv"):
    """Lit les ménages : R, T, A, C et le jeu de chaque ménage."""
    brut = np.genfromtxt(fichier, delimiter=",", names=True, dtype=None, encoding="utf-8")
    return brut["R"], brut["T"].astype(float), brut["A"], brut["C"], np.array(brut["jeu"])


def partie1():
    x = np.array([-10, 5, 15])
    p = np.array([0.2, 0.5, 0.3])
    e = np.sum(p * x)
    montrer("espérance du rendement", e, 2)
    montrer("Var : E[(X - mu)^2], puis E[X^2] - mu^2", [np.sum(p * (x - e) ** 2), np.sum(p * x**2) - e**2], 2)
    montrer("écart-type", np.sqrt(np.sum(p * (x - e) ** 2)), 2)
    montrer("2X - 3 : espérance, variance, écart-type", [2 * e - 3, 4 * 75, 2 * np.sqrt(75)], 2)


def partie2():
    graine(1)
    u = alea(10000)
    montrer("trois premiers tirages (graine 1)", u[:3])
    montrer("moyenne de n tirages, n = 10 100 1000 10000", [np.mean(u[:n]) for n in (10, 100, 1000, 10000)])
    montrer("variance de u (théorie 1/12 = 0,0833)", variance(u))


def partie3():
    graine(2)
    un = 2 * alea(10000) - 1
    graine(2)
    s4 = (2 * alea(40000) - 1).reshape(10000, 4).sum(axis=1)
    graine(2)
    s50 = (2 * alea(500000) - 1).reshape(10000, 50).sum(axis=1)
    montrer("variances simulées : 1, 4 et 50 termes", [variance(un), variance(s4), variance(s50)])
    montrer("variances théoriques : 1/3, 4/3, 50/3", [1 / 3, 4 / 3, 50 / 3])
    montrer("écart-type de la somme de 50 (théorie 4,0825)", np.sqrt(variance(s50)))
    montrer("variance de la moyenne de 50 (théorie 1/150)", variance(s50 / 50), 5)


def partie4():
    graine(3)
    z = alea(120000).reshape(10000, 12).sum(axis=1) - 6
    montrer("12 uniformes - 6 : moyenne, variance", [np.mean(z), variance(z)])
    montrer("part de |z| < 1 et de |z| < 2", [np.mean(np.abs(z) < 1), np.mean(np.abs(z) < 2)])


def partie5():
    x = np.array([1, 2, 3, 4])
    y = np.array([2, 4, 5, 7])
    montrer("Cov(x, y), Var(x), Var(y)", [covariance(x, y), variance(x), variance(y)])
    montrer("corrélation, puis son carré", [correlation(x, y), correlation(x, y) ** 2])
    montrer("pente Cov/Var(x)", covariance(x, y) / variance(x))
    v = np.array([2, 4, 6, 8])
    montrer("valeurs réduites (division par n)", (v - np.mean(v)) / np.sqrt(variance(v)))
    montrer("écart-type : division par n, puis par n - 1", [np.sqrt(variance(v)), np.std(v, ddof=1)])


def partie6():
    R, T, A, C, jeu = lire()
    e = jeu == "entrainement"
    R, T, A, C = R[e], T[e], A[e], C[e]
    montrer("moyennes de R et C", [np.mean(R), np.mean(C)], 2)
    montrer("écarts-types de R et C", [np.sqrt(variance(R)), np.sqrt(variance(C))], 2)
    montrer("corrélations de C avec R, T, A", [correlation(R, C), correlation(T, C), correlation(A, C)], 3)
    montrer("corrélation de C avec (A - 50)^2", correlation((A - 50) ** 2, C), 3)
    X = np.column_stack([np.ones(len(R)), R, T])
    r = C - X @ np.linalg.solve(X.T @ X, X.T @ C)  # résidu de C après R et T
    montrer("résidu après R et T : corrélation avec A, puis (A - 50)^2", [correlation(A, r), correlation((A - 50) ** 2, r)], 3)


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6]

if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, len(PARTIES) + 1)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
