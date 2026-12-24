# ============================================================================================
#  Module 8, séance 8.3 — Apprendre des autres
#  Prévoir l'inflation de l'an prochain : un modèle par pays, un seul modèle pour tous, ou un mélange des deux
#  Partie 1 : nombres inventés ; 2 à 7 : données RÉELLES (Banque mondiale, inflation annuelle, 1990-2025)
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m8s03.py        toutes les parties (quelques secondes) ;   python tp_m8s03.py 3    une seule partie
# ============================================================================================
import csv
import sys
import numpy as np


def f(v, k=2):
    v = 0.0 if abs(v) < 0.5 * 10.0**-k else v
    return f"{v:.{k}f}"


def ligne(v, k=2):
    return " ".join(f(a, k) for a in v)


# Les données : une ligne par pays, une colonne par année (inflation en %). On garde les pays qui n'ont jamais dépassé 40 %.
with open("inflation_pays.csv", encoding="utf-8") as h:
    LU = list(csv.reader(h))[1:]
TOUS = np.array([[float(v) for v in l[2:]] for l in LU])
garde = TOUS.max(1) < 40
CODE, NOM, M = [l[0] for l, g in zip(LU, garde) if g], [l[1] for l, g in zip(LU, garde) if g], TOUS[garde]
ANNEES, ALG = np.arange(1990, 2026), CODE.index("DZA")


# Cinq sommes suffisent pour une droite : n, somme de x, de y, de x2, de xy. Ici x = une année, y = la suivante ; h dernières paires avant l'année t.
def sommes(M, t, h=99):
    X, Y = M[:, max(0, t - 1 - h):t - 1], M[:, max(1, t - h):t]
    return np.array([np.full(len(M), X.shape[1]), X.sum(1), Y.sum(1), (X * X).sum(1), (X * Y).sum(1)], float)


# La droite y = a + b x tirée de ces sommes.
def droite(s):
    b = (s[0] * s[4] - s[1] * s[2]) / (s[0] * s[3] - s[1]**2)
    return (s[2] - b * s[1]) / s[0], b


# Le mélange : aux années du pays, on ajoute k années fictives, tirées du modèle commun. k = 0 : le pays seul ; k infini : le modèle commun.
def melange(propre, commun, k):
    m = commun / commun[0]  # une année moyenne de l'ensemble
    a, b = droite(commun)
    ajout = np.array([1 + 0 * a, m[1], a + b * m[1], m[3], a * m[1] + b * m[3]])
    return droite(propre + k * (ajout[:, None] if ajout.ndim == 1 else ajout))


# Prévoir l'année t (numéro de colonne) pour tous les pays, avec les seules années d'avant.
def prevoir(M, t, k, h=99):
    s = sommes(M, t).sum(1)
    if np.isinf(k):
        a, b = droite(s)
    else:
        a, b = melange(sommes(M, t, h), s, k)
    return a + b * M[:, t - 1]


# Les erreurs absolues : une ligne par année prévue, une colonne par pays. k est choisi chaque année d'après les années déjà passées.
KS = (1, 3, 10, 30, 100, 300)
DEBUT, PREMIERE = 1998 - 1990, 2006 - 1990


def erreurs(M, h=99, fin=36):
    P = {k: np.array([np.abs(prevoir(M, t, k, h) - M[:, t]) for t in range(DEBUT, fin)]) for k in KS}
    choix = [KS[int(np.argmin([P[k][:t - DEBUT].mean() for k in KS]))] for t in range(PREMIERE, fin)]
    A = range(PREMIERE, fin)
    E = {"répéter l'an dernier": np.array([np.abs(M[:, t - 1] - M[:, t]) for t in A]),
         "moyenne du pays": np.array([np.abs(M[:, :t].mean(1) - M[:, t]) for t in A]),
         "un modèle par pays": np.array([np.abs(prevoir(M, t, 0, h) - M[:, t]) for t in A]),
         "un modèle pour tous": np.array([np.abs(prevoir(M, t, np.inf) - M[:, t]) for t in A]),
         "le mélange": np.array([P[k][t - DEBUT] for k, t in zip(choix, A)])}
    return E, choix


# Générateur de Park et Miller : x <- 16807 x mod (2^31 - 1) ; dix valeurs jetées.
def uniformes(graine, n):
    x, u = graine, np.empty(n + 10)
    for i in range(n + 10):
        x = x * 16807 % 2147483647
        u[i] = x / 2147483647
    return u[10:]


def partie1():
    n, m, m0 = 4, 8.0, 4.0
    for k in (0, 4, 12):
        print(f"moyenne du pays {f(m, 1)} sur {n} ans, moyenne des autres {f(m0, 1)}, k = {k} : poids du pays {f(n / (n + k))}, mélange {f((n * m + k * m0) / (n + k), 1)}")
    print(f"k = variance d'une année / variance entre pays = 16 / 4 = {f(16 / 4, 0)}")
    x, y = np.array([2.0, 4, 6]), np.array([4.0, 4, 7])
    a, b = droite(np.array([3, x.sum(), y.sum(), (x * x).sum(), (x * y).sum()]))
    print(f"droite du pays : constante {f(a)}, pente {f(b)}, prévision après 6 % : {f(a + 6 * b)}")
    print(f"droite commune : constante 2.00, pente 0.50, prévision après 6 % : {f(2 + 6 * 0.5)}")


def partie2():
    print(f"{len(TOUS)} pays complets, {len(M)} gardés, {M.shape[1]} années, {M.size} observations")
    m, v = M.mean(1), M.var(1, ddof=1)
    print(f"Algérie : moyenne {f(m[ALG])}, écart type {f(np.sqrt(v[ALG]))}, maximum {f(M[ALG].max())} en {ANNEES[M[ALG].argmax()]}, 2025 : {f(M[ALG, -1])}")
    print(f"tous : moyenne {f(m.mean())}, variance dans le temps {f(v.mean())}, variance des moyennes entre pays {f(m.var(ddof=1))}")
    entre = m.var(ddof=1) - v.mean() / 36
    print(f"variance entre pays, sans le hasard des années : {f(entre)} ; k = {f(v.mean() / entre, 1)}")
    for a in (1992, 2008, 2020, 2022, 2025):
        print(f"{a} : médiane des pays {f(np.median(M[:, a - 1990]))}, Algérie {f(M[ALG, a - 1990])}")


def partie3():
    t, z = 35, M[ALG, 34]
    c = sommes(M, t).sum(1)
    print(f"prévoir 2025 pour l'Algérie ; 2024 : {f(z)} ; vrai 2025 : {f(M[ALG, 35])}")
    for h in (99, 5):
        s = sommes(M, t, h)[:, [ALG]]
        for nom, (a, b) in (("seule", droite(s)), ("k = 10", melange(s, c, 10)), ("commun", tuple(np.atleast_1d(q) for q in droite(c)))):
            print(f"{int(s[0, 0])} paires, {nom} : constante {f(a[0])}, pente {f(b[0], 3)}, prévision {f(a[0] + b[0] * z)}")


def partie4():
    E, choix = erreurs(M)
    for q, e in E.items():
        print(f"{q} : {len(M)} pays {f(e.mean(), 3)}, Algérie {f(e[:, ALG].mean())}")
    print("k choisi, de 2006 à 2025 : " + " ".join(map(str, choix)))


def partie5():
    print("années d'histoire du pays : 5 8 12 toutes")
    R = [erreurs(M, h)[0] for h in (5, 8, 12, 99)]
    for q in R[0]:
        print(f"{q} : {ligne([r[q].mean() for r in R])} ; Algérie {ligne([r[q][:, ALG].mean() for r in R])}")


def partie6():
    for h in (5, 99):
        E, _ = erreurs(M, h)
        for q in ("un modèle par pays", "répéter l'an dernier"):
            d = E[q] - E["le mélange"]
            a, p = d.mean(1), d.mean(0)
            print(f"histoire {h if h < 99 else 'entière'}, gain du mélange sur « {q} » : {f(d.mean(), 3)} (erreur type {f(a.std(ddof=1) / np.sqrt(len(a)), 3)}), {np.sum(a > 0)} années sur {len(a)}, {np.sum(p > 0)} pays sur {len(p)}")
    e = erreurs(M)[0]["le mélange"].mean(1)
    print("erreur du mélange : " + ", ".join(f"{a} {f(e[a - 2006], 1)}" for a in (2008, 2009, 2015, 2021, 2022, 2023, 2025)))


# Combien d'autres pays faut-il ? Pour chaque pays, J autres pris au hasard (dix tirages) ; le pays lui-même n'y est jamais.
def partie7():
    n, U = len(M), uniformes(830417, 10 * len(M)**2).reshape(10, len(M), len(M))
    for i in range(n):
        U[:, i, i] = 2  # jamais lui-même
    rang = U.argsort(2)
    A = range(PREMIERE, 36)
    S = [sommes(M, t) for t in A]
    for J in (1, 2, 5, 10, 30, n - 1):
        E = []
        for d in range(10 if J < n - 1 else 1):
            for t, s in zip(A, S):
                a, b = droite(s[:, rang[d][:, :J]].sum(2))
                E.append(np.abs(a + b * M[:, t - 1] - M[:, t]))
        print(f"autres pays : {J} ; erreur {f(np.mean(E))} ; Algérie {f(np.mean(E, 0)[ALG])}")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
