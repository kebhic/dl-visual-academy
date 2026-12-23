"""Module 0, séance 0.1 — Vecteurs et matrices. TP en Python (NumPy seul).

    python tp_m0s01.py        exécute les six parties
    python tp_m0s01.py 5      exécute seulement la partie 5

Données des parties 5 et 6 : menages_fictifs.csv, 600 ménages FICTIFS (simulés par
simuler_donnees.py). Aucune valeur ne décrit une économie réelle.
"""
import sys
import numpy as np


def f(v, k=2):
    """Un nombre écrit avec k décimales (même affichage qu'en R)."""
    return f"{v:.{k}f}"


def montrer(nom, v, k=2):
    """Affiche "nom : v1 v2 ..." avec k décimales."""
    v = np.ravel(np.asarray(v, dtype=float))
    v = np.where(np.abs(v) < 1e-12, 0.0, v)
    print(f"{nom} : " + " ".join(f(a, k) for a in v))


def montrer_matrice(nom, A, k=0):
    """Affiche une matrice ligne par ligne, avec sa dimension."""
    A = np.atleast_2d(A)
    print(f"{nom} ({A.shape[0]} x {A.shape[1]})")
    for ligne in A:
        ligne = np.where(np.abs(ligne) < 1e-12, 0.0, ligne)
        print("  " + " ".join(f(x, k) for x in ligne))


def produit_possible(A, B):
    """"oui" si le produit A B existe : colonnes de A = lignes de B."""
    return "oui" if np.atleast_2d(A).shape[1] == np.atleast_2d(B).shape[0] else "non"


def lire(fichier="menages_fictifs.csv"):
    """Lit les ménages : R, T, A, C et le jeu de chaque ménage."""
    brut = np.genfromtxt(fichier, delimiter=",", names=True, dtype=None, encoding="utf-8")
    return brut["R"], brut["T"].astype(float), brut["A"], brut["C"], np.array(brut["jeu"])


def partie1():
    a = np.array([3, 4])
    b = np.array([1, 2])
    montrer("a + b", a + b, 0)
    montrer("2 a", 2 * a, 0)
    montrer("norme de a", np.sqrt(a @ a))
    q1, q2 = np.array([2, 3]), np.array([1, 1])
    montrer("panier commun q1 + q2", q1 + q2, 0)


def partie2():
    p = np.array([5, 10])
    q1, q2 = np.array([2, 3]), np.array([1, 1])
    montrer("dépenses p'q1, p'q2, p'(q1 + q2)", [p @ q1, p @ q2, p @ (q1 + q2)], 0)
    x, w, b = np.array([1, 2]), np.array([0.5, -1]), 1
    montrer("somme pondérée w'x + b", w @ x + b)
    u, v = np.array([1, 2]), np.array([3, 4])
    montrer("terme à terme u * v", u * v, 0)
    montrer("produit scalaire u'v", u @ v, 0)


def partie3():
    Q = np.array([[2, 3], [1, 1], [4, 0]])
    montrer_matrice("Q", Q)
    montrer_matrice("transposée de Q", Q.T)
    print("(Q')' égale Q :", "oui" if (Q.T.T == Q).all() else "non")
    montrer("Q[3, 1] : ménage 3, bien 1", Q[2, 0], 0)


def partie4():
    Q = np.array([[2, 3], [1, 1], [4, 0]])
    p = np.array([5, 10])
    montrer("Q p", Q @ p, 0)
    X = np.array([[1, 2], [1, 4], [1, 6]])
    beta = np.array([1, 0.5])
    montrer("X beta", X @ beta)
    montrer_matrice("X'X", X.T @ X)
    A, B = np.array([[1, 2], [3, 4]]), np.array([[0, 1], [1, 0]])
    montrer_matrice("A B", A @ B)
    montrer_matrice("B A", B @ A)
    print("Q Q possible :", produit_possible(Q, Q), "| Q' Q possible :", produit_possible(Q.T, Q))


def partie5():
    R, T, A, C, jeu = lire()
    X = np.column_stack([np.ones(len(C)), R, T, A])
    print("dimension de X :", X.shape[0], "x", X.shape[1])
    montrer_matrice("trois premières lignes de X", X[:3], 2)
    e = jeu == "entrainement"
    G = X[e].T @ X[e]
    montrer_matrice("X'X sur les ménages d'estimation", G, 1)


def partie6():
    R, T, A, C, jeu = lire()
    X = np.column_stack([np.ones(len(C)), R, T, A])
    e = jeu == "entrainement"
    beta = np.linalg.solve(X[e].T @ X[e], X[e].T @ C[e])
    montrer("coefficients (séance 0.5)", beta, 4)
    prevu = X[:3] @ beta
    montrer("prévu, ménages 1 à 3", prevu)
    montrer("observé", C[:3])
    montrer("écart", C[:3] - prevu)


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6]

if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, len(PARTIES) + 1)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
