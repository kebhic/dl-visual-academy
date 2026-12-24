# ============================================================================================
#  Module 6, séance 6.4 — Ouvrir la boîte
#  Importance par permutation, effets partiels et valeurs de Shapley, écrits à la main, sur le boosting et le réseau des séances 6.2 et 6.3
#  Partie 1 : nombres inventés ; 2 à 6 : données RÉELLES (Current Population Survey, États-Unis, mars 1988) ; 7 : SIMULATION
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m6s04.py        toutes les parties (environ une minute) ;   python tp_m6s04.py 3    une seule partie
# ============================================================================================
import csv
import math
import sys
import numpy as np


def f(v, k=2):
    v = 0.0 if abs(v) < 0.5 * 10.0**-k else v
    return f"{v:.{k}f}"


# Générateur de Park et Miller : x <- 16807 x mod (2^31 - 1) ; dix valeurs jetées. Uniformes, puis normales (Box et Muller).
def uniformes(graine, n):
    x, u = graine, np.empty(n + 10)
    for i in range(n + 10):
        x = x * 16807 % 2147483647
        u[i] = x / 2147483647
    return u[10:]


def normales(graine, n):
    u = uniformes(graine, 2 * n).reshape(n, 2)
    return np.sqrt(-2 * np.log(u[:, 0])) * np.cos(2 * np.pi * u[:, 1])


# Les données de la séance 6.2, avec le même partage : 16 000 hommes pour apprendre, 4 000 hommes nouveaux pour expliquer. Le test ne sert pas.
with open("cps1988.csv", encoding="utf-8") as h:
    L = list(csv.DictReader(h))
y = np.log([float(l["wage"]) for l in L])
VARIABLES = (("noir", "ethnicity", "afam"), ("ville", "smsa", "yes"), ("temps partiel", "parttime", "yes"), ("midwest", "region", "midwest"), ("sud", "region", "south"), ("ouest", "region", "west"))
X = np.array([[int(l["education"]), int(l["experience"])] + [int(l[k] == v) for _, k, v in VARIABLES] for l in L])
HASARD = np.argsort(uniformes(6200, len(y)))
AJU, VAL = HASARD[:16000], HASARD[16000:20000]


def rmse(e):
    return math.sqrt(np.mean(e**2))


# Un arbre : à chaque niveau, chaque groupe cherche la question « variable <= seuil ? » qui réduit le plus la somme des carrés.
# X : entiers ; w : poids ; prof : profondeur ; feuille : effectif minimal.
def arbre(X, t, w, prof, feuille):
    bas = X.min(0)
    taille = X.max(0) - bas + 1
    variable, seuil, valeur = np.full(2**(prof + 1), -1), np.zeros(2**(prof + 1), int), np.zeros(2**(prof + 1))
    noeud, wt = np.ones(len(t), int), w * t
    for d in range(prof + 1):
        a = 2**d
        i = np.where(noeud >= a)[0]
        k = noeud[i] - a
        N, S = np.bincount(k, w[i], a), np.bincount(k, wt[i], a)
        valeur[a:2 * a] = np.where(N > 0, S / np.maximum(N, 1), 0)
        if d == prof:
            break
        meilleur, v, c = np.full(a, 1e-9), np.full(a, -1), np.zeros(a, int)
        for j in np.where(taille > 1)[0]:
            cle, b = k * taille[j] + X[i, j] - bas[j], (a, taille[j])
            nl = np.cumsum(np.bincount(cle, w[i], a * taille[j]).reshape(b), 1)[:, :-1]
            sl = np.cumsum(np.bincount(cle, wt[i], a * taille[j]).reshape(b), 1)[:, :-1]
            nr, sr = N[:, None] - nl, S[:, None] - sl
            gain = sl**2 / np.maximum(nl, 1) + sr**2 / np.maximum(nr, 1) - (S**2 / np.maximum(N, 1))[:, None]
            gain = np.where((nl >= feuille) & (nr >= feuille), gain, -1)
            e = gain.max(1)
            q = e > meilleur + 1e-9
            meilleur[q], v[q], c[q] = e[q], j, np.argmax(gain >= e[:, None] - 1e-9, 1)[q] + bas[j]
        variable[a:2 * a], seuil[a:2 * a] = v, c
        coupe = v[k] >= 0
        z = i[coupe]
        n = noeud[z]
        noeud[i[~coupe]], noeud[z] = 0, 2 * n + (X[z, variable[n]] > seuil[n])
    return variable, seuil, valeur, prof


def suivre(A, X):
    variable, seuil, valeur, prof = A
    n = np.ones(len(X), int)
    for _ in range(prof):
        z = np.where(variable[n] >= 0)[0]
        n[z] = 2 * n[z] + (X[z, variable[n[z]]] > seuil[n[z]])
    return valeur[n]


# Le boosting de la séance 6.3 : cent arbres de profondeur 3, pas de 0,1. Il rend une fonction : la boîte.
def boosting(X, t, B=100, prof=3, pas=0.1, feuille=20):
    F, un, arbres = np.full(len(t), t.mean()), np.ones(len(t)), []
    for _ in range(B):
        arbres.append(arbre(X, t - F, un, prof, feuille))
        F = F + pas * suivre(arbres[-1], X)
    return lambda P: t.mean() + pas * sum(suivre(A, P) for A in arbres)


# Le réseau de la séance 6.2 : une couche tanh, pénalité, Adam. Il rend une fonction : la boîte.
def reseau(X, t, h=8, lam=10, graine=6201, tours=300, pas=0.02):
    n, d = X.shape
    m, e, mt, et = X.mean(0), X.std(0), t.mean(), t.std()
    R, s, z = (X - m) / e, ((t - mt) / et)[:, None], 0.3 * normales(graine, (d + 1) * h)
    p = {"W": z[:d * h].reshape(h, d).T, "a": np.zeros((1, h)), "v": z[d * h:, None], "b": np.zeros((1, 1))}
    u, r = ({w: np.zeros_like(p[w]) for w in p} for _ in range(2))
    for k in range(1, tours + 1):
        H = np.tanh(R @ p["W"] + p["a"])
        q = 2 * (H @ p["v"] + p["b"] - s) / n
        g = (1 - H**2) * (q @ p["v"].T)
        G = {"W": R.T @ g, "a": g.sum(0, keepdims=True), "v": H.T @ q, "b": q.sum(0, keepdims=True)}
        for w in p:
            c = G[w] + 2 * lam / n * p[w]
            u[w], r[w] = 0.9 * u[w] + 0.1 * c, 0.999 * r[w] + 0.001 * c**2
            p[w] = p[w] - pas * (u[w] / (1 - 0.9**k)) / (np.sqrt(r[w] / (1 - 0.999**k)) + 1e-8)
    return lambda P: mt + et * (np.tanh((P - m) / e @ p["W"] + p["a"]) @ p["v"] + p["b"])[:, 0]


def trois(X, t):
    r = [reseau(X, t, graine=g) for g in (6201, 6202, 6203)]
    return lambda P: sum(f(P) for f in r) / 3


# Six « joueurs » : la région compte pour un seul, car ses trois colonnes vont ensemble.
JOUEURS = {"études": [0], "expérience": [1], "noir": [2], "ville": [3], "temps partiel": [4], "région": [5, 6, 7]}


# Importance par permutation : on mélange une variable entre les hommes, et l'on regarde combien l'erreur monte (moyenne de cinq mélanges).
def importance(boite, X, t, joueurs=JOUEURS, graine=6400, K=5):
    base, u, sortie = rmse(t - boite(X)), uniformes(graine, K * len(joueurs) * len(t)).reshape(len(joueurs), K, -1), {}
    for (nom, c), h in zip(joueurs.items(), u):
        e = []
        for v in h:
            Z = X.copy()
            Z[:, c] = X[np.argsort(v)][:, c]
            e.append(rmse(t - boite(Z)))
        sortie[nom] = np.mean(e) - base
    return base, sortie


# Effet partiel : on donne la même valeur à tous les hommes, et l'on fait la moyenne des prévisions.
def partiel(boite, X, j, valeurs):
    sortie = []
    for v in valeurs:
        Z = X.copy()
        Z[:, j] = v
        sortie.append(boite(Z))
    return np.array(sortie)


# Valeurs de Shapley exactes. Une coalition = les variables connues de l'homme x ; les autres viennent des hommes de référence R.
def shapley(boite, x, R, joueurs=JOUEURS):
    c, p, m = list(joueurs.values()), len(joueurs), len(R)
    Z = np.tile(R, (2**p, 1))
    for s in range(2**p):
        for j in range(p):
            if s >> j & 1:
                Z[s * m:(s + 1) * m, c[j]] = x[c[j]]
    v = boite(Z).reshape(2**p, m).mean(1)
    phi = np.zeros(p)
    for s in range(2**p):
        k = bin(s).count("1")
        for j in range(p):
            if not s >> j & 1:
                phi[j] += math.factorial(k) * math.factorial(p - k - 1) / math.factorial(p) * (v[s | 1 << j] - v[s])
    return v[0], phi, v[-1]


# Deux boîtes, apprises une seule fois. Trois hommes types : études, expérience, noir, ville, temps partiel, midwest, sud, ouest.
memoire = {}


def boites():
    if not memoire:
        memoire.update({"boosting": boosting(X[AJU], y[AJU]), "réseau": trois(X[AJU], y[AJU])})
    return memoire


HOMMES = {"l'ingénieur": (18, 20, 0, 1, 0, 0, 0, 0), "le débutant": (12, 1, 0, 1, 1, 0, 1, 0), "l'ancien": (8, 40, 0, 0, 0, 0, 1, 0)}


def liste(v, k=1):
    return " ; ".join(f"{n} {f(a, k)}" for n, a in v.items())


def partie1():
    t, p = np.array([3, 4, 8, 9.0]), lambda s: np.where(np.array(s) <= 12, 3.5, 8.5)
    c = lambda s: np.mean((t - p(s))**2)
    print(f"permutation : erreur {f(c([8, 8, 16, 16]))}, puis {f(c([16, 8, 16, 8]))} après le mélange ; importance {f(c([16, 8, 16, 8]) - c([8, 8, 16, 16]))}")
    g = lambda s, x: 4 + 0.14 * s + 0.06 * x - 0.001 * s * x
    print("effet partiel, de 0 à 10 ans d'expérience : " + " ; ".join(f"{n} {f(b - a)}" for n, a, b in (("8 ans d'études", g(8, 0), g(8, 10)), ("16 ans", g(16, 0), g(16, 10)), ("moyenne", (g(8, 0) + g(16, 0)) / 2, (g(8, 10) + g(16, 10)) / 2))))
    a, b = ((600 - 500) + (700 - 540)) / 2, ((540 - 500) + (700 - 600)) / 2
    print(f"Shapley : études {f(a, 0)}, ville {f(b, 0)}, somme {f(a + b, 0)} = 700 - 500")


def partie2():
    for n, b in boites().items():
        base, r = importance(b, X[VAL], y[VAL])
        print(f"{n} : RMSE {f(base, 4)} ; hausse (x 1000) : {liste({k: 1000 * v for k, v in r.items()})}")


def partie3():
    for n, b in boites().items():
        for j, nom, v in ((1, "expérience", (0, 5, 10, 20, 30, 40)), (0, "études", (8, 10, 12, 14, 16, 18))):
            print(f"{n}, {nom} {', '.join(map(str, v))} : salaire " + ", ".join(f(math.exp(m), 0) for m in partiel(b, X[VAL], j, v).mean(1)))
        d = partiel(b, X[VAL], 0, (12, 16))
        d = np.sort(100 * (d[1] - d[0]) / 4)
        print(f"{n}, une année d'études de plus (12 à 16), homme par homme : moyenne {f(d.mean(), 1)} % ; un homme sur dix sous {f(d[399], 1)}, un sur dix au-dessus de {f(d[3599], 1)}")


def partie4():
    R = X[AJU[:500]]
    for h, x in HOMMES.items():
        for n, b in boites().items():
            v0, phi, v1 = shapley(b, np.array(x), R)
            print(f"{h}, {n} : référence {f(math.exp(v0), 0)}, prévision {f(math.exp(v1), 0)} ; {liste(dict(zip(JOUEURS, 100 * phi)))} ; somme {f(100 * phi.sum(), 1)}")


def partie5():
    S = {n: np.array([shapley(b, X[i], X[AJU[:100]])[1] for i in VAL[:100]]) for n, b in boites().items()}
    for n, s in S.items():
        print(f"{n} : taille moyenne (x 100) : {liste(dict(zip(JOUEURS, 100 * np.abs(s).mean(0))))}")
    a, b = S.values()
    print("accord des deux boîtes, homme par homme (corrélation) : " + liste({n: np.corrcoef(a[:, j], b[:, j])[0, 1] for j, n in enumerate(JOUEURS)}, 2))


# Un piège : ajouter l'âge, qui vaut exactement études + expérience + 6.
def partie6():
    A = np.column_stack([X, X[:, 0] + X[:, 1] + 6])
    J = JOUEURS | {"âge": [8]}
    b = boosting(A[AJU], y[AJU])
    base, r = importance(b, A[VAL], y[VAL], J)
    print(f"avec l'âge : RMSE {f(base, 4)} ; hausse (x 1000) : {liste({k: 1000 * v for k, v in r.items()})}")
    base, r = importance(b, A[VAL], y[VAL], {"études": [0], "expérience et âge ensemble": [1, 8]})
    print(f"mélangés ensemble : {liste({k: 1000 * v for k, v in r.items()})}")


# Un autre piège, simulé : la famille agit sur les études et sur le salaire ; les études n'ont AUCUN effet.
def partie7():
    n = 8000
    F, V = np.floor(10 * uniformes(6470, n)), np.floor(2 * uniformes(6471, n))
    s = np.round(8 + 0.8 * F + 1.5 * normales(6472, n))
    t = 5 + 0.08 * F + 0.1 * V + 0.4 * normales(6473, n)
    Z, a, c = np.column_stack([s, V, F]).astype(int), slice(0, 4000), slice(4000, n)
    for nom, k in (("sans la famille", {"études": [0], "ville": [1]}), ("avec la famille", {"études": [0], "ville": [1], "famille": [2]})):
        W = Z[:, :len(k)]
        b = boosting(W[a], t[a])
        base, r = importance(b, W[c], t[c], k, 6480)
        d = partiel(b, W[c], 0, (10, 14)).mean(1)
        print(f"{nom} : RMSE {f(base, 3)} ; hausse (x 1000) : {liste({k: 1000 * v for k, v in r.items()})} ; « une année d'études » : {f(100 * (d[1] - d[0]) / 4, 1)} %")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
