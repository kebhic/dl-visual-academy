"""Module 0, séance 0.5 — Les moindres carrés. TP en Python (NumPy seul).

    python tp_m0s05.py        exécute les six parties
    python tp_m0s05.py 4      exécute seulement la partie 4

Données des parties 4 et 5 : menages_fictifs.csv, 600 ménages FICTIFS (simulés par
simuler_donnees.py). Aucune valeur ne décrit une économie réelle.
"""
import sys
import numpy as np


def f(v, k=4):
    """Un nombre écrit avec k décimales (même affichage qu'en R)."""
    return f"{v:.{k}f}"


def montrer(nom, v, k=4):
    """Affiche "nom : v1 v2 ..." avec k décimales."""
    v = np.where(np.abs(np.atleast_1d(v)) < 1e-12, 0.0, np.atleast_1d(v))
    print(f"{nom} : " + " ".join(f(a, k) for a in v))


def t_critique_2ddl(p=0.975):
    """Quantile de la loi de Student à 2 degrés de liberté (formule exacte pour 2 ddl)."""
    u = 2 * p - 1
    return u * np.sqrt(2 / (1 - u ** 2))


def mco(X, y):
    """Moindres carrés : X contient déjà la colonne de 1. Résout X'X b = X'y."""
    XtX = X.T @ X
    b = np.linalg.solve(XtX, X.T @ y)
    e = y - X @ b
    n, k = X.shape
    s2 = (e @ e) / (n - k)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(XtX)))
    r2 = 1 - (e @ e) / ((y - y.mean()) ** 2).sum()
    return b, se, r2, e


def lire(fichier="menages_fictifs.csv"):
    """Lit les ménages : R, T, A, C et le jeu de chaque ménage."""
    brut = np.genfromtxt(fichier, delimiter=",", names=True, dtype=None, encoding="utf-8")
    jeu = np.array(brut["jeu"])
    return brut["R"], brut["T"].astype(float), brut["A"], brut["C"], jeu


def rmse(y, yh):
    """Racine de la moyenne des erreurs au carré."""
    return np.sqrt(np.mean((y - yh) ** 2))


x = np.array([1.0, 2, 3, 4])
y = np.array([2.0, 4, 5, 7])


def partie1():
    xb, yb = x.mean(), y.mean()
    sxy = ((x - xb) * (y - yb)).sum()
    sxx = ((x - xb) ** 2).sum()
    b1 = sxy / sxx
    b0 = yb - b1 * xb
    e = y - (b0 + b1 * x)
    montrer("moyennes x, y", [xb, yb], 2)
    montrer("Sxy, Sxx", [sxy, sxx], 2)
    montrer("b0, b1", [b0, b1])
    montrer("résidus", e)
    montrer("somme e, somme x*e", [e.sum(), (x * e).sum()])
    montrer("SCR", (e ** 2).sum())


def partie2():
    X = np.column_stack([np.ones(4), x])
    XtX = X.T @ X
    montrer("X'X, ligne 1", XtX[0], 0)
    montrer("X'X, ligne 2", XtX[1], 0)
    montrer("X'y", X.T @ y, 0)
    montrer("déterminant de X'X", np.linalg.det(X.T @ X), 2)
    b = np.linalg.solve(X.T @ X, X.T @ y)
    montrer("b par la formule", b)
    b_lstsq = np.linalg.lstsq(X, y, rcond=None)[0]
    montrer("b par lstsq()", b_lstsq)


def partie3():
    X = np.column_stack([np.ones(4), x])
    b, se, r2, e = mco(X, y)
    sct = ((y - y.mean()) ** 2).sum()
    scr = (e ** 2).sum()
    montrer("SCT, SCE, SCR", [sct, sct - scr, scr])
    montrer("R2", r2)
    montrer("erreurs types", se)
    montrer("t", b / se)
    tc = t_critique_2ddl()
    montrer("t critique (2 ddl, 5 %)", tc)
    montrer("IC 95 % de b1", [b[1] - tc * se[1], b[1] + tc * se[1]])


def partie4():
    R, T, A, C, jeu = lire()
    e = jeu == "entrainement"
    print("ménages :", len(C), "| estimation :", e.sum(), "| test :", (jeu == "test").sum())
    X = np.column_stack([np.ones(e.sum()), R[e], T[e], A[e]])
    b, se, r2, _ = mco(X, C[e])
    montrer("coefficients", b)
    montrer("erreurs types", se)
    montrer("t", b / se, 2)
    montrer("R2", r2)


def partie5():
    R, T, A, C, jeu = lire()
    e, t = jeu == "entrainement", jeu == "test"
    Z1 = np.column_stack([np.ones(len(C)), R, T, A])
    Z2 = np.column_stack([np.ones(len(C)), np.sqrt(R), T, (A - 50) ** 2])
    b1, _, _, res = mco(Z1[e], C[e])
    Re = R[e]
    tranches = [Re < 50, (Re >= 50) & (Re < 120), Re >= 120]
    montrer("résidus moyens par tranche", [res[k].mean() for k in tranches], 2)
    montrer("effectifs", [k.sum() for k in tranches], 0)
    b2, se2, _, _ = mco(Z2[e], C[e])
    montrer("bien spécifié : coefficients", b2)
    montrer("bien spécifié : t", b2 / se2, 2)
    vraie = 5 + 9 * np.sqrt(R[t]) + 2.5 * T[t] - 0.008 * (A[t] - 50) ** 2
    montrer("RMSE test : linéaire, bien spécifié, vraie", [rmse(C[t], Z1[t] @ b1), rmse(C[t], Z2[t] @ b2), rmse(C[t], vraie)], 3)


def partie6():
    b, suite = 0.0, []
    for k in range(30):
        b = b - 0.05 * (10 * b - 16)
        suite.append(b)
    montrer("cinq premiers pas", suite[:5])
    montrer("écart à 1,6 après 5, 10, 30 pas", [1.6 - suite[4], 1.6 - suite[9], 1.6 - suite[29]], 6)


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6]

if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, len(PARTIES) + 1)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
