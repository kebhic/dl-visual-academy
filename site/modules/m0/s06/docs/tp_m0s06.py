"""Module 0, séance 0.6 — Le logit : probabilité, vraisemblance, prévision.
TP en Python (NumPy seul).

    python tp_m0s06.py        exécute les six parties
    python tp_m0s06.py 3      exécute seulement la partie 3

Données : menages_fictifs.csv, 600 ménages FICTIFS (simulés par simuler_donnees.py).
Aucune valeur ne décrit une économie réelle. La variable à expliquer vaut 1 si la consommation
dépasse 84,10, la médiane des 360 ménages d'estimation.
"""
import sys
import numpy as np

MEDIANE = 84.09509


def f(v, k=4):
    """Un nombre écrit avec k décimales (même affichage qu'en R)."""
    return f"{v:.{k}f}"


def montrer(nom, v, k=4):
    """Affiche "nom : v1 v2 ..." avec k décimales."""
    v = np.ravel(np.asarray(v, dtype=float))
    v = np.where(np.abs(v) < 0.5 * 10**-k, 0.0, v)  # évite l affichage -0.0000
    print(f"{nom} : " + " ".join(f(a, k) for a in v))


def sigma(z):
    """Fonction logistique (sigmoïde)."""
    return 1 / (1 + np.exp(-z))


def entropie(b, X, y):
    """Entropie croisée moyenne : -(1/n) ln L."""
    p = sigma(X @ b)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def newton(X, y, etapes=8):
    """Algorithme de Newton : b <- b + (X'WX)^(-1) X'(y - p), W = p(1 - p)."""
    b = np.zeros(X.shape[1])
    for _ in range(etapes):
        p = sigma(X @ b)
        W = p * (1 - p)
        b = b + np.linalg.solve(X.T @ (W[:, None] * X), X.T @ (y - p))
    return b


def lire(jeu, fichier="menages_fictifs.csv"):
    """Matrice X = (1 ; R/10) et variable y d'un jeu de ménages."""
    brut = np.genfromtxt(fichier, delimiter=",", names=True, dtype=None, encoding="utf-8")
    e = np.array(brut["jeu"]) == jeu
    R, T, C = brut["R"][e], brut["T"][e].astype(float), brut["C"][e]
    return np.column_stack([np.ones(e.sum()), R / 10]), (C > MEDIANE).astype(float), T


def partie1():
    X, y, T = lire("entrainement")
    Xt, yt, Tt = lire("test")
    montrer("nombre de 1 : estimation, test", [y.sum(), yt.sum()], 0)
    b = np.linalg.solve(X.T @ X, X.T @ y)
    q = X @ b
    montrer("probabilité linéaire : b0, b1", b)
    montrer("prévision pour R = 200", np.array([1, 20]) @ b, 3)
    montrer("part des prévisions hors de [0 ; 1] (%)", 100 * np.mean((q < 0) | (q > 1)), 1)


def partie2():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.2, 0.4, 0.6, 0.8])
    proba = np.where(y == 1, p, 1 - p)
    montrer("probabilité de ce qui est arrivé", proba, 1)
    montrer("logarithmes", np.log(proba))
    montrer("L, ln L, entropie croisée", [np.prod(proba), np.sum(np.log(proba)), -np.mean(np.log(proba))])


def partie3():
    X, y, T = lire("entrainement")
    b = np.zeros(2)
    montrer("étape 0 : b0, b1, entropie", np.append(b, entropie(b, X, y)))
    for k in range(1, 8):
        p = sigma(X @ b)
        W = p * (1 - p)
        b = b + np.linalg.solve(X.T @ (W[:, None] * X), X.T @ (y - p))
        montrer(f"étape {k} : b0, b1, entropie", np.append(b, entropie(b, X, y)))
    montrer("gradient final X'(y - p)", X.T @ (y - sigma(X @ b)), 8)


def partie4():
    X, y, T = lire("entrainement")
    b = np.zeros(2)
    for k in range(1, 100001):
        p = sigma(X @ b)
        b = b - 0.05 * X.T @ (p - y) / len(y)
        if k in (10, 100, 1000, 10000, 100000):
            montrer(f"descente, {k} pas : b0, b1, entropie", np.append(b, entropie(b, X, y)))


def partie5():
    X, y, T = lire("entrainement")
    b = newton(X, y)
    p = sigma(X @ b)
    V = np.linalg.inv(X.T @ ((p * (1 - p))[:, None] * X))
    se = np.sqrt(np.diag(V))
    montrer("coefficients", b)
    montrer("erreurs types", se)
    montrer("rapports z", b / se, 2)
    montrer("rapport de cotes pour +10 de revenu", np.exp(b[1]), 3)
    montrer("revenu où p = 0,5", -b[0] / b[1] * 10, 2)
    for R in (40, 65.6, 80, 100):
        q = sigma(b[0] + b[1] * R / 10)
        montrer(f"R = {R} : p, effet marginal", [q, b[1] * q * (1 - q)], 4)


def partie6():
    X, y, T = lire("entrainement")
    Xt, yt, Tt = lire("test")
    b = newton(X, y)
    pt = sigma(Xt @ b)
    prev = (pt > 0.5).astype(float)
    montrer("confusion : (0,0) (0,1) (1,0) (1,1)", [np.sum((prev == a) & (yt == c)) for a in (0, 1) for c in (0, 1)], 0)
    montrer("bonnes prévisions sur le test (%)", 100 * np.mean(prev == yt), 1)
    montrer("entropie : estimation, test", [entropie(b, X, y), entropie(b, Xt, yt)])
    montrer("pseudo-R2 de McFadden", 1 - entropie(b, X, y) / np.log(2), 3)
    X2, Xt2 = np.column_stack([X, T]), np.column_stack([Xt, Tt])
    b2 = newton(X2, y, 10)
    montrer("avec la taille T : coefficients", b2, 3)
    montrer("avec T : bonnes prévisions sur le test (%)", 100 * np.mean((sigma(Xt2 @ b2) > 0.5) == yt), 1)


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6]

if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, len(PARTIES) + 1)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
