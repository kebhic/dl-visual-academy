# ============================================================================================
#  Module 6, séance 6.6 — Prévoir n'est pas expliquer
#  Mesurer l'effet d'une formation : une expérience, une comparaison naïve, une régression, puis le « double machine learning »
#  Partie 1 : nombres inventés ; 2, 3, 5, 6 : données RÉELLES (National Supported Work, États-Unis, 1975-1978) ; 4 : SIMULATION ; 7 : données RÉELLES (CPS 1988)
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m6s06.py        toutes les parties (environ une minute) ;   python tp_m6s06.py 3    une seule partie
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


# L'expérience : 185 chômeurs formés et 260 témoins, tirés au sort. L'enquête : 15 992 hommes, non formés, pris dans la population.
VARIABLES = ("age", "educ", "black", "hisp", "marr", "nodegree", "re74", "re75")  # âge, études, noir, hispanique, marié, sans diplôme, gains 1974 et 1975


def lire(nom):
    with open(nom, encoding="utf-8") as h:
        L = list(csv.DictReader(h))
    return np.array([[float(l[k]) for k in VARIABLES] for l in L]), np.array([float(l["treat"]) for l in L]), np.array([float(l["re78"]) for l in L])


XE, DE, YE = lire("experience.csv")
XQ, DQ, YQ = lire("enquete.csv")
# Le « faux groupe témoin » : les 185 formés de l'expérience, comparés aux hommes de l'enquête.
X, D, Y = np.vstack([XE[DE == 1], XQ]), np.concatenate([DE[DE == 1], DQ]), np.concatenate([YE[DE == 1], YQ])


def expit(z):
    return 1 / (1 + np.exp(-z))


# Régression : effet de la première colonne, erreur type robuste (White), R2.
def regression(A, y):
    Z = np.column_stack([np.ones(len(A)), A])
    V = np.linalg.inv(Z.T @ Z)
    b = V @ (Z.T @ y)
    e = y - Z @ b
    return b[1], math.sqrt((V @ (Z.T @ (Z * e[:, None]**2)) @ V)[1, 1]), 1 - np.mean(e**2) / y.var()


# Variables d'un modèle linéaire : âge au carré, et indicatrices « aucun gain » (gains : colonnes 6 et 7, si elles sont là).
def enrichir(A):
    return np.column_stack([A, A[:, 0]**2] + [(A[:, j] == 0) * 1.0 for j in range(6, A.shape[1])])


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


# Le boosting : B petits arbres sur des variables coupées en 32 classes au plus. Il rend une fonction. binaire = True : une probabilité (pas de Newton).
def boosting(X, y, B=100, prof=2, pas=0.1, feuille=10, binaire=False):
    c = [np.unique(np.sort(X[:, j])[len(X) * np.arange(1, 32) // 32]) for j in range(X.shape[1])]
    classes = lambda A: np.column_stack([np.searchsorted(c[j], A[:, j]) for j in range(len(c))])
    Z, m, L = classes(X), y.mean(), []
    b = math.log(m / (1 - m)) if binaire else m
    F, w = np.full(len(y), b), np.ones(len(y))
    for _ in range(B):
        if binaire:
            w = expit(F) * (1 - expit(F))
        L.append(arbre(Z, (y - expit(F)) / w if binaire else y - F, w, prof, feuille))
        F = F + pas * suivre(L[-1], Z)

    def prevoir(A):
        Q = classes(A)
        v = b + pas * sum(suivre(a, Q) for a in L)
        return expit(v) if binaire else v
    return prevoir


def logit(X, y):
    m, s = X.mean(0), X.std(0)
    Z, b = np.column_stack([np.ones(len(X)), (X - m) / s]), np.zeros(X.shape[1] + 1)
    for _ in range(25):
        p = expit(Z @ b)
        b = b + np.linalg.solve(Z.T @ (Z * (p * (1 - p))[:, None]), Z.T @ (y - p))
    return lambda A: expit(np.column_stack([np.ones(len(A)), (A - m) / s]) @ b)


def lineaire(X, y):
    Z = np.column_stack([np.ones(len(X)), X])
    b = np.linalg.solve(Z.T @ Z, Z.T @ y)
    return lambda A: np.column_stack([np.ones(len(A)), A]) @ b


# Croiser : chaque personne est prévue par un modèle qui ne l'a jamais vue.
def plis(n, K, graine):
    r = np.empty(n, int)
    r[np.argsort(uniformes(graine, n))] = np.arange(n) % K
    return r


def croiser(apprendre, X, y, k, garder=None):
    p, garder = np.empty(len(y)), np.ones(len(y), bool) if garder is None else garder
    for j in np.unique(k):
        p[k == j] = apprendre(X[(k != j) & garder], y[(k != j) & garder])(X[k == j])
    return p


# Double machine learning, modèle partiellement linéaire : on retire de y et de d ce que x prévoit, puis on compare les restes.
def double(y, d, x, k, apprendre):
    u, v = y - croiser(apprendre, x, y, k), d - croiser(apprendre, x, d, k)
    t = np.sum(u * v) / np.sum(v**2)
    return t, math.sqrt(np.sum((u - t * v)**2 * v**2)) / np.sum(v**2)


# Effet moyen sur les formés, doublement robuste. m : gain prévu sans formation ; e : probabilité d'être formé. On écarte e < bas et e > 0,9.
def effet_formes(X, D, Y, methode, graine=6600, K=5, bas=0.01):
    k = plis(len(Y), K, graine)
    if methode == "linéaire":
        m, e = croiser(lineaire, enrichir(X), Y, k, D == 0), croiser(logit, enrichir(X), D, k)
    else:
        m, e = croiser(lambda A, y: boosting(A, y, prof=3, feuille=20), X, Y, k, D == 0), croiser(lambda A, y: boosting(A, y, feuille=5, binaire=True), X, D, k)
    g = (e >= bas) & (e <= 0.9)
    d, r, o = D[g], (Y - m)[g], (e / (1 - e))[g] * (1 - D[g])
    a, b = np.sum(d * r) / d.sum(), np.sum(o * r) / o.sum()
    s = d * (r - a) / d.mean() - o * (r - b) / o.mean()
    return a - b, math.sqrt(np.mean(s**2) / len(d)), int(d.sum()), int(len(d) - d.sum())


def montre(t, s):
    return f"{f(t, 0)} (erreur type {f(s, 0)})"


# Un monde simulé où l'effet vrai est 0,5. x agit sur d et sur y, par des courbes. Trente échantillons de 1 000 personnes.
def monde(graine, n=1000):
    x = uniformes(graine, 5 * n).reshape(5, n).T
    e = normales(graine + 50, 2 * n).reshape(2, n)
    d = np.sin(math.pi * x[:, 0]) + (x[:, 1] > 0.5) + 0.7 * e[0]
    return x, d, 0.5 * d + 2 * np.sin(math.pi * x[:, 0]) + 2 * (x[:, 1] > 0.5) + x[:, 2] + e[1]


def partie1():
    n, m = np.array([[80, 20], [20, 80]]), np.array([[6, 5], [11, 10.0]])
    a = (n * m).sum(0) / n.sum(0)
    print(f"formés {f(a[0], 0)}, non formés {f(a[1], 0)} : écart brut {f(a[0] - a[1], 0)} ; dans chaque groupe : {f(m[0, 0] - m[0, 1], 0)} et {f(m[1, 0] - m[1, 1], 0)}")
    v, u = np.array([-1, 1, -1, 1.0]), np.array([-1.5, 2.5, -2.5, 1.5])
    print(f"restes : somme des produits {f(np.sum(u * v), 0)}, somme des carrés {f(np.sum(v * v), 0)}, effet {f(np.sum(u * v) / np.sum(v * v), 0)}")


def partie2():
    a, b = YE[DE == 1], YE[DE == 0]
    t, s = a.mean() - b.mean(), math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    print(f"expérience : formés {f(a.mean(), 0)} ({len(a)}), témoins {f(b.mean(), 0)} ({len(b)}) ; effet {montre(t, s)} ; de {f(t - 1.96 * s, 0)} à {f(t + 1.96 * s, 0)}")
    u = uniformes(6620, 2000 * len(YE)).reshape(2000, -1)
    h = np.array([YE[o[:185]].mean() - YE[o[185:]].mean() for o in np.argsort(u, 1)])
    print(f"2000 faux tirages au sort : écart aussi grand {f(100 * np.mean(np.abs(h) >= abs(t) - 1e-9), 1)} % du temps")
    t, s, r = regression(np.column_stack([DE, enrichir(XE)]), YE)
    print(f"expérience, avec contrôles : {montre(t, s)}")


def partie3():
    for j, nom in enumerate(("âge", "études", "noirs (%)", "hispaniques (%)", "mariés (%)", "sans diplôme (%)", "gains 1974", "gains 1975")):
        c, q = (100, 0) if "%" in nom else (1, 0 if "gains" in nom else 1)
        print(f"{nom} : formés {f(c * XE[DE == 1, j].mean(), q)} ; témoins tirés au sort {f(c * XE[DE == 0, j].mean(), q)} ; enquête {f(c * XQ[:, j].mean(), q)}")
    print(f"formés contre enquête, écart brut : {f(Y[D == 1].mean() - Y[D == 0].mean(), 0)}")
    for nom, A in (("régression, sans les gains passés", np.column_stack([D, enrichir(X[:, :6])])), ("régression, avec les gains passés", np.column_stack([D, enrichir(X)]))):
        t, s, r = regression(A, Y)
        print(f"{nom} : {montre(t, s)} ; R2 {f(r)}")


def partie4():
    r = []
    for g in range(6630, 6660):
        x, d, y = monde(g)
        b, q = boosting(np.column_stack([d, x]), y), np.sort(d)[[249, 749]]
        h = [b(np.column_stack([np.full(1000, v), x])).mean() for v in q]
        t, s = double(y, d, x, plis(1000, 5, g + 100), boosting)
        r.append((regression(d[:, None], y)[0], regression(np.column_stack([d, x]), y)[0], (h[1] - h[0]) / (q[1] - q[0]), t, abs(t - 0.5) <= 1.96 * s))
    r = np.array(r)
    for j, nom in enumerate(("écart brut", "régression linéaire", "boosting, effet partiel de d", "double machine learning")):
        print(f"{nom} : moyenne {f(r[:, j].mean())}, écart type {f(r[:, j].std())}")
    print(f"intervalles à 95 % du double machine learning qui contiennent 0.5 : {int(r[:, 4].sum())} sur 30")


def partie5():
    for nom, c in (("toutes les variables", 8), ("sans les gains passés", 6)):
        for m in ("linéaire", "boosting"):
            t, s, a, b = effet_formes(X[:, :c], D, Y, m)
            print(f"{nom}, {m} : effet {montre(t, s)} ; {a} formés, {b} hommes de l'enquête gardés")


# Un faux effet : les gains de 1975 précèdent la formation ; elle ne peut pas les avoir changés.
def partie6():
    t, s, r = regression(np.column_stack([DE, enrichir(XE[:, :7])]), XE[:, 7])
    print(f"gains de 1975, expérience : {montre(t, s)}")
    for m in ("linéaire", "boosting"):
        t, s, a, b = effet_formes(X[:, :7], D, X[:, 7], m)
        print(f"gains de 1975, formés contre enquête, {m} : {montre(t, s)}")


# Retour au salaire (séance 6.2) : 16 000 hommes, une année d'études de plus.
def partie7():
    with open("cps1988.csv", encoding="utf-8") as h:
        L = list(csv.DictReader(h))
    i = np.argsort(uniformes(6200, len(L)))[:16000]
    y, s = np.log([float(l["wage"]) for l in L])[i], np.array([float(l["education"]) for l in L])[i]
    x = np.array([[float(l["experience"])] + [float(l[k] == v) for k, v in (("ethnicity", "afam"), ("smsa", "yes"), ("parttime", "yes"), ("region", "midwest"), ("region", "south"), ("region", "west"))] for l in L])[i]
    t, e, r = regression(np.column_stack([s, x, x[:, 0]**2]), y)
    print(f"une année d'études : régression {f(100 * t)} % (erreur type {f(100 * e)})")
    t, e = double(y, s, x, plis(16000, 5, 6670), lambda A, z: boosting(A, z, prof=3, feuille=20))
    print(f"une année d'études : double machine learning {f(100 * t)} % (erreur type {f(100 * e)})")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
