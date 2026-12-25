# ============================================================================================
#  Module 10, séance 10.2 — Combien d'essais avant celui-ci ?
#  Choisir le meilleur de beaucoup d'essais, c'est aussi choisir le plus chanceux : mesurer cette chance, et la corriger
#  Partie 1 : nombres inventés ; 2 et 3 : tirages au HASARD ; 3 à 7 : prix RÉELS d'Alger, 2002-2026 ; 4 : dollar, euro et monnaie RÉELS
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m10s02.py        toutes les parties (quelques secondes) ;   python tp_m10s02.py 3    une seule partie
# ============================================================================================
import csv
import math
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


# L'inflation mensuelle d'Alger, en % ; MOIS donne le mois de l'année ; le premier est février 2002.
with open("ipc_alger_2002_2026.csv", encoding="utf-8") as h:
    INF = 100 * np.diff(np.log([float(l["indice"]) for l in csv.DictReader(h)]))
MOIS = (np.arange(len(INF)) + 1) % 12


# La règle simple : la moyenne passée du même mois. ECART : ce que cette règle n'a pas prévu, à partir de février 2004.
def saison(t):
    return INF[:t][MOIS[:t] == MOIS[t]].mean()


DATES = np.arange(24, len(INF))
ECART = np.array([INF[t] - saison(t) for t in DATES])


def lien(X, y):
    A, b = X - X.mean(1, keepdims=True), y - y.mean()
    return A @ b / np.sqrt(np.sum(A**2, 1) * np.sum(b**2))


# La chance qu'un lien aussi fort apparaisse par hasard, pour UN essai (loi normale).
def chance_seule(r, n):
    return math.erfc(abs(r) * math.sqrt((n - 2) / (1 - r**2)) / math.sqrt(2))


# Les 72 indicateurs : hausse du dollar, de l'euro ou de M2 en 1, 3, 6 ou 12 mois, vue avec 1 à 12 mois de retard.
def indicateurs():
    with open("monnaie_change_2001_2026.csv", encoding="utf-8") as h:
        L = list(csv.DictReader(h))
    noms, C = [], []
    for k, nom in (("usd", "dollar"), ("eur", "euro"), ("m2", "monnaie")):
        s = np.log([float(l[k]) if l[k] else np.nan for l in L])
        for g in (1, 3, 6, 12):
            for r in (1, 2, 3, 6, 9, 12):
                j = 13 + DATES - r  # le fichier commence en janvier 2001
                C.append(100 * (s[j] - s[j - g]))
                noms.append(f"{nom}, hausse sur {g} mois, {r} mois avant")
    C = np.array(C)
    bon = ~np.isnan(C).any(0)
    return noms, C[:, bon], ECART[bon]


# Les 144 modèles : retards x saison x moyenne des douze derniers mois x mois appris x prudence.
MODELES = [(p, s, a, w, c) for p in (0, 1, 2, 3, 6, 12) for s in (0, 1) for a in (0, 1) for w in (60, 120, 999) for c in (0.001, 20)]
DEBUT = 120


# Les erreurs de chaque modèle, mois par mois, à partir de février 2012, en n'apprenant que le passé.
def erreurs():
    n, E = len(INF), []
    i = np.arange(12, n)
    for p, s, a, w, c in MODELES:
        X = [np.ones(len(i))] + [INF[i - k] for k in range(1, p + 1)]
        X += [np.array([INF[j - 12:j].mean() for j in i])] if a else []
        X += [1.0 * (MOIS[i] == m) for m in range(11)] if s else []
        X, y = np.column_stack(X), INF[12:]
        K = np.diag(np.r_[1e-6, np.full(X.shape[1] - 1, float(c))])
        e = []
        for t in range(DEBUT - 12, n - 12):
            A, b = X[max(0, t - w):t], y[max(0, t - w):t]
            e.append(y[t] - X[t] @ np.linalg.solve(A.T @ A + K, A.T @ b))
        E.append(e)
    return np.array(E)


MEMOIRE = {}


def tableau():
    if "E" not in MEMOIRE:
        t = np.arange(DEBUT, len(INF))
        MEMOIRE["E"] = erreurs(), np.array([INF[k] - saison(k) for k in t]), np.array([INF[k] - INF[:k].mean() for k in t])
    return MEMOIRE["E"]


def nommer(m):
    p, s, a, w, c = m
    return f"{p} retard(s), {'avec' if s else 'sans'} saison, {'avec' if a else 'sans'} moyenne annuelle, {'tout le passé' if w == 999 else str(w) + ' mois'}, prudence {'forte' if c == 20 else 'nulle'}"


def partie1():
    print(f"le plus grand de deux dés : {f(sum(max(a, b) for a in range(1, 7) for b in range(1, 7)) / 36)} en moyenne, au lieu de 3.50")
    p = sum(math.comb(10, k) for k in (8, 9, 10)) / 2**10
    for m in (1, 20, 100):
        print(f"{m} personne(s) devinent 10 pièces : au moins une en réussit 8 ou plus : {f(100 * (1 - (1 - p)**m), 1)} %")


# Des devins au hasard : 60 mois pour choisir le meilleur, puis 60 mois nouveaux.
def partie2():
    for m in (1, 10, 100, 1000):
        a, b = [], []
        for i in range(50):
            u = uniformes(980000 + 1013 * i + m, 120 * m).reshape(m, 120) < 0.5
            s = u[:, :60].mean(1)
            k = np.argmax(s)
            a.append(s[k])
            b.append(u[k, 60:].mean())
        print(f"le meilleur de {m} devin(s) : {f(100 * np.mean(a), 0)} % sur 60 mois, puis {f(100 * np.mean(b), 0)} % sur les 60 suivants")


# Des indicateurs tirés au sort, pour prévoir ECART : on garde le plus lié dans la première moitié, puis on l'essaie dans la seconde.
def partie3():
    n = len(ECART)
    h = n // 2
    y1, y2 = ECART[:h], ECART[h:]
    for m in (1, 10, 50, 200):
        v = []
        for i in range(20):
            X = normales(uniformes(981000 + 1013 * i + m, m * n + m * n % 2))[:m * n].reshape(m, n)
            r = lien(X[:, :h], y1)
            k = np.argmax(np.abs(r))
            x = X[k]
            b = np.sum((x[:h] - x[:h].mean()) * (y1 - y1.mean())) / np.sum((x[:h] - x[:h].mean())**2)
            g = lambda e, u: 100 * (1 - np.sum((e - y1.mean() - b * (u - x[:h].mean()))**2) / np.sum((e - y1.mean())**2))
            v.append((g(y1, x[:h]), g(y2, x[h:]), 100 * (chance_seule(r[k], h) < 0.05)))
        v = np.mean(v, 0)
        print(f"{m} indicateur(s) au hasard : le meilleur explique {f(v[0], 1)} %, puis {f(v[1], 1)} % ; il semble significatif {f(v[2], 0)} fois sur 100")


# De vrais indicateurs. La correction : décaler ECART dans le temps casse le lien, mais garde les 72 essais et leur ressemblance.
def partie4():
    noms, C, y = indicateurs()
    n = len(y)
    r = lien(C, y)
    p = np.array([chance_seule(a, n) for a in r])
    o = np.argsort(p, kind="stable")
    print(f"{len(noms)} essais, {n} mois ; {np.sum(p < 0.05)} semblent significatifs à 5 % ; attendus par hasard : {f(0.05 * len(noms), 1)}")
    for k in o[:3]:
        print(f"   {noms[k]} : lien {f(r[k])}, chance d'un seul essai {f(p[k], 4)}")
    M = np.array([np.max(np.abs(lien(C, np.roll(y, d)))) for d in range(13, n - 12)])
    print(f"le meilleur, corrigé : Bonferroni {f(min(1, len(p) * p[o[0]]))} ; décalages {f(np.mean(M >= np.max(np.abs(r))))}")
    h = n // 2
    a, b = lien(C[:, :h], y[:h]), lien(C[:, h:], y[h:])
    k = np.argmax(np.abs(a))
    print(f"choisi sur la première moitié : {noms[k]} ; lien {f(a[k])}, puis {f(b[k])}")


# Choisir un modèle parmi 144 sur une période, le juger sur la suivante.
def partie5():
    E, s, m = tableau()
    A = np.abs(E)
    h = A.shape[1] // 2
    v, w = A[:, :h].mean(1), A[:, h:].mean(1)
    k = np.argmin(v)
    print(f"{len(MODELES)} modèles ; {h} mois pour choisir, {A.shape[1] - h} mois pour juger")
    print(f"choisi : {nommer(MODELES[k])}")
    print(f"erreur moyenne : {f(v[k], 3)}, puis {f(w[k], 3)} ({np.sum(w < w[k]) + 1}e sur {len(w)})")
    print(f"la règle simple : {f(np.abs(s[:h]).mean(), 3)}, puis {f(np.abs(s[h:]).mean(), 3)} ; moyenne du passé, sans saison : {f(np.abs(m[:h]).mean(), 3)}, puis {f(np.abs(m[h:]).mean(), 3)}")
    print(f"modèle du milieu : {f(np.sort(v)[71:73].mean(), 3)}, puis {f(np.sort(w)[71:73].mean(), 3)} ; le pire : {f(v.max(), 3)}, puis {f(w.max(), 3)}")


# Le contrôle de White (2000) : retirer au sort des blocs de six mois, et regarder le meilleur gain qu'aurait donné la chance.
def partie6():
    E, s, m = tableau()
    n = E.shape[1]
    b = int(np.ceil(n / 6))
    D = np.floor(n * uniformes(982001, 2000 * b)).astype(int).reshape(2000, b)
    for nom, ref in (("la moyenne du passé, sans saison", m), ("la règle simple", s)):
        G = np.abs(ref) - np.abs(E)
        g = G.mean(1)
        k = np.argmax(g)
        W = np.array([G[:, ((d[:, None] + np.arange(6)) % n).ravel()[:n]].mean(1) - g for d in D])
        print(f"contre {nom} : meilleur gain {f(g[k], 3)} ; chance d'un seul essai {f(np.mean(W[:, k] >= g[k]), 3)} ; avec les {len(g)} essais {f(np.mean(W.max(1) >= g[k]), 3)}")


# Trois façons honnêtes de se servir de 144 modèles, mois après mois, avec deux ans pour commencer.
def partie7():
    E, s, m = tableau()
    A = np.abs(E)
    T = range(24, A.shape[1])
    print(f"choisir chaque mois le meilleur du passé : {f(np.mean([A[np.argmin(A[:, :t].mean(1)), t] for t in T]), 3)}")
    print(f"faire la moyenne des 144 prévisions : {f(np.abs(E.mean(0))[24:].mean(), 3)}")
    v = [np.abs(E[np.argsort(A[:, :t].mean(1), kind="stable")[:10], t].mean()) for t in T]
    print(f"faire la moyenne des dix meilleurs du passé : {f(np.mean(v), 3)}")
    print(f"la règle simple, sans rien choisir : {f(np.abs(s)[24:].mean(), 3)}")
    print(f"le meilleur, connu après coup : {f(A[:, 24:].mean(1).min(), 3)}")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
