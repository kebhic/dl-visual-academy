"""Module 0, séance 0.2 — Exponentielle, logarithme, logistique, suites géométriques.
TP en Python (NumPy seul).

    python tp_m0s02.py        exécute les six parties
    python tp_m0s02.py 6      exécute seulement la partie 6

Données de la partie 6 : menages_fictifs.csv, 600 ménages FICTIFS (simulés par
simuler_donnees.py). Aucune valeur ne décrit une économie réelle.
"""
import sys
import numpy as np


def f(v, k=4):
    """Un nombre écrit avec k décimales (même affichage qu'en R)."""
    return f"{v:.{k}f}"


def montrer(nom, v, k=4):
    """Affiche "nom : v1 v2 ..." avec k décimales."""
    v = np.ravel(np.asarray(v, dtype=float))
    v = np.where(np.abs(v) < 1e-12, 0.0, v)
    print(f"{nom} : " + " ".join(f(a, k) for a in v))


def sigma(z):
    """Fonction logistique (sigmoïde)."""
    return 1 / (1 + np.exp(-z))


def logit(p):
    """Réciproque de la sigmoïde : ln(p / (1 - p)), pour 0 < p < 1."""
    return np.log(p / (1 - p))


def lire(fichier="menages_fictifs.csv"):
    """Lit les ménages : R, T, A, C et le jeu de chaque ménage."""
    brut = np.genfromtxt(fichier, delimiter=",", names=True, dtype=None, encoding="utf-8")
    return brut["R"], brut["T"].astype(float), brut["A"], brut["C"], np.array(brut["jeu"])


def partie1():
    k = np.array([0, 1, 2, 3, 10])
    montrer("capital 100 x 1,05^k, k = 0 1 2 3 10", 100 * 1.05 ** k, 2)
    n = np.array([1, 2, 12, 365])
    montrer("(1 + 1/n)^n, n = 1 2 12 365", (1 + 1 / n) ** n)
    montrer("e", np.exp(1), 5)
    montrer("croissance continue 100 e^0,5", 100 * np.exp(0.5), 2)


def partie2():
    montrer("e^-1, e^0, e^1, e^2", np.exp([-1, 0, 1, 2]))
    a, b = 1, 1
    montrer("e^(a+b), e^a e^b, e^a + e^b", [np.exp(a + b), np.exp(a) * np.exp(b), np.exp(a) + np.exp(b)])
    montrer("ln 0,5 ; ln 1 ; ln 2 ; ln 10", np.log([0.5, 1, 2, 10]))
    montrer("ln(6) et ln 2 + ln 3", [np.log(6), np.log(2) + np.log(3)])
    montrer("temps de doublement à 5 %", np.log(2) / np.log(1.05), 2)
    montrer("ln 105 - ln 100", np.log(105) - np.log(100))


def partie3():
    z = np.array([-4, -2, 0, 2, 4])
    montrer("sigma(z), z = -4 -2 0 2 4", sigma(z))
    ecart = np.max(np.abs(sigma(-z) - (1 - sigma(z))))
    montrer("plus grand écart entre sigma(-z) et 1 - sigma(z)", ecart, 12)
    montrer("logit(0,8), puis sigma(logit(0,8))", [logit(0.8), sigma(logit(0.8))])


def partie4():
    p = np.array([0.99, 0.8, 0.2, 0.01])
    montrer("-ln p, p = 0,99 0,8 0,2 0,01", -np.log(p))
    y = np.array([1, 1, 0])
    q = np.array([0.8, 0.6, 0.3])
    cout = -(y * np.log(q) + (1 - y) * np.log(1 - q))
    montrer("coûts des trois prévisions", cout)
    montrer("entropie croisée moyenne", cout.mean())


def partie5():
    montrer("0,8^k, k = 0 à 10", 0.8 ** np.arange(11))
    montrer("1,2^10", 1.2 ** 10)
    montrer("(-0,8)^k, k = 0 à 4", (-0.8) ** np.arange(5))
    vagues = 100 * 0.8 ** np.arange(10)
    montrer("multiplicateur : 10 tours, puis la limite", [vagues.sum(), 100 / (1 - 0.8)], 2)
    k = int(np.floor(np.log(0.01 / 3) / np.log(0.8))) + 1
    montrer("pas pour que 3 x 0,8^k < 0,01", k, 0)


def partie6():
    R, T, A, C, jeu = lire()
    e = jeu == "entrainement"
    X = np.column_stack([np.ones(e.sum()), np.log(R[e]), T[e], A[e]])
    b = np.linalg.solve(X.T @ X, X.T @ np.log(C[e]))
    montrer("ln C = b0 + b1 ln R + b2 T + b3 A", b)
    montrer("une personne de plus : variation de C en %", 100 * (np.exp(b[2]) - 1), 2)
    montrer("élasticité vraie au point moyen", 4.5 * np.sqrt(R[e].mean()) / C[e].mean())


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6]

if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, len(PARTIES) + 1)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
