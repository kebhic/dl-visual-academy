# ============================================================================================
#  Module 6, séance 6.3 — Arbres, forêts ou réseaux ?
#  Un arbre de régression, une forêt et un boosting écrits à la main, face à la régression et au réseau de la séance 6.2
#  Partie 1 : nombres inventés ; 2 à 5 et 7 : données RÉELLES (Current Population Survey, États-Unis, mars 1988) ; 6 : SIMULATION
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m6s03.py        toutes les parties (environ une minute) ;   python tp_m6s03.py 3    une seule partie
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


# Les données de la séance 6.2, avec le même partage : 16 000 hommes pour ajuster, 4 000 pour choisir, 8 155 pour le test.
with open("cps1988.csv", encoding="utf-8") as h:
    L = list(csv.DictReader(h))
y = np.log([float(l["wage"]) for l in L])
VARIABLES = (("noir", "ethnicity", "afam"), ("ville", "smsa", "yes"), ("temps partiel", "parttime", "yes"), ("midwest", "region", "midwest"), ("sud", "region", "south"), ("ouest", "region", "west"))
X = np.array([[int(l["education"]), int(l["experience"])] + [int(l[k] == v) for _, k, v in VARIABLES] for l in L])
NOMS = ("études", "expérience") + tuple(v[0] for v in VARIABLES)
HASARD = np.argsort(uniformes(6200, len(y)))
APP, TEST = HASARD[:20000], HASARD[20000:]
AJU, VAL = APP[:16000], APP[16000:]


def rmse(e):
    return math.sqrt(np.mean(e**2))


# Un arbre : à chaque niveau, chaque groupe cherche la question « variable <= seuil ? » qui réduit le plus la somme des carrés.
# X : entiers ; w : poids ; prof : profondeur ; feuille : effectif minimal ; u, m : variables permises, tirées au hasard (forêt).
def arbre(X, t, w, prof, feuille, u=None, m=None):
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
        permis = np.ones((a, X.shape[1]), bool) if u is None else np.argsort(np.argsort(u[a - 1:2 * a - 1], 1), 1) < m
        for j in np.where(taille > 1)[0]:
            cle, b = k * taille[j] + X[i, j] - bas[j], (a, taille[j])
            nl = np.cumsum(np.bincount(cle, w[i], a * taille[j]).reshape(b), 1)[:, :-1]
            sl = np.cumsum(np.bincount(cle, wt[i], a * taille[j]).reshape(b), 1)[:, :-1]
            nr, sr = N[:, None] - nl, S[:, None] - sl
            gain = sl**2 / np.maximum(nl, 1) + sr**2 / np.maximum(nr, 1) - (S**2 / np.maximum(N, 1))[:, None]
            gain = np.where((nl >= feuille) & (nr >= feuille), gain, -1)
            e = gain.max(1)
            q = permis[:, j] & (e > meilleur + 1e-9)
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


# La forêt : B arbres, chacun sur un tirage avec remise ; à chaque question, m variables tirées au hasard. On fait la moyenne.
# Un seul long tirage, coupé en B tranches : des graines voisines donneraient des arbres trop semblables.
def tranches(graine, B, k):
    return uniformes(graine, B * k).reshape(B, k)


def foret(X, t, P, B=100, prof=10, feuille=20, m=3, graine=6300, etapes=None):
    (n, p), s, sortie = X.shape, 0, {}
    for b, u in enumerate(tranches(graine, B, n + 2**prof * p), 1):
        w = np.bincount((n * u[:n]).astype(int), minlength=n).astype(float)
        s = s + suivre(arbre(X, t, w, prof, feuille, u[n:].reshape(-1, p), m), P)
        if etapes and b in etapes:
            sortie[b] = s / b
    return sortie if etapes else s / B


# Le boosting : de petits arbres, l'un après l'autre ; chacun apprend ce qui reste d'erreur, et l'on n'en ajoute qu'une part.
def boosting(X, t, P, B, prof=3, pas=0.1, feuille=20, etapes=None):
    F, G, un, sortie = np.full(len(t), t.mean()), np.full(len(P), t.mean()), np.ones(len(t)), {}
    for b in range(1, B + 1):
        A = arbre(X, t - F, un, prof, feuille)
        F, G = F + pas * suivre(A, X), G + pas * suivre(A, P)
        if etapes and b in etapes:
            sortie[b] = G
    return sortie if etapes else G


# Le réseau de la séance 6.2 : une couche tanh, pénalité, Adam. La régression enrichie : 17 coefficients.
def reseau(X, t, P, h, lam, graine, tours=300, pas=0.02):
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
    return mt + et * (np.tanh((P - m) / e @ p["W"] + p["a"]) @ p["v"] + p["b"])[:, 0]


def trois(X, t, P):
    return sum(reseau(X, t, P, 8, 10, g) for g in (6201, 6202, 6203)) / 3


def colonnes(X):
    s, x, p = X[:, 0], X[:, 1] / 40, X[:, 4]
    return np.column_stack([np.ones(len(X)), s, x, x**2, x**3, x**4, X[:, 2:], s**2, s * x, p * s, p * x, p * x**2])


def regression(X, t, P, c=colonnes):
    A = c(X)
    return c(P) @ np.linalg.solve(A.T @ A, A.T @ t)


# Les cinq modèles, avec des réglages fixés avant d'ouvrir le test (validation, et usages : 3 variables). Ce test a déjà servi à la séance 6.2.
def modeles(i, P):
    return {"regression": regression(X[i], y[i], P), "reseau": trois(X[i], y[i], P), "arbre": suivre(arbre(X[i], y[i], np.ones(len(i)), 10, 50), P), "foret": foret(X[i], y[i], P), "boosting": boosting(X[i], y[i], P, 100)}


# Simulation : deux mondes, l'un lisse, l'autre fait de paliers ; avec ou sans vingt variables inutiles. 1 000 observations ; cinq essais.
MONDES = {"lisse": lambda x: 2 * x[:, 0] + np.sin(2 * np.pi * x[:, 1]) + 2 * x[:, 0] * x[:, 2],
          "paliers": lambda x: 1.0 * (x[:, 0] > 0.37) + 2 * ((x[:, 1] > 0.62) & (x[:, 2] > 0.5)) - (x[:, 1] < 0.2)}


def essai(monde, inutiles, graine):
    d = 3 + inutiles
    K = np.floor(64 * uniformes(graine, 4000 * d)).astype(int).reshape(4000, d)
    v = monde(K / 64)
    t = v + 0.5 * normales(graine + 500, 4000)
    A, P, E, ta, tc, ve = K[:1000], K[1000:], K[2000:], t[:1000], t[1000:2000], v[2000:]
    choisir = lambda L: min(L, key=lambda p: rmse(p[:1000] - tc))[1000:]
    return {"regression": rmse(regression(A, ta, E, lambda B: np.column_stack([np.ones(len(B)), B])) - ve),
            "reseau": rmse(choisir([reseau(A, ta, P, 16, l, graine + 900, 600) for l in (1, 10)]) - ve),
            "foret": rmse(foret(A, ta, E, 50, 8, 5, max(1, d // 3), graine + 700) - ve),
            "boosting": rmse(choisir(list(boosting(A, ta, P, 200, feuille=10, etapes=(25, 50, 100, 200)).values())) - ve)}


def partie1():
    s, t = np.array([8, 10, 12, 12, 16, 16]), np.array([3, 4, 5, 4, 8, 9.0])
    sc = lambda v: np.sum((v - v.mean())**2)
    print(f"six personnes, moyenne {f(t.mean())}, somme des carrés {f(sc(t))}")
    for c in (8, 10, 12):
        a, b = t[s <= c], t[s > c]
        print(f"études <= {c} : moyennes {f(a.mean())} et {f(b.mean())} ; somme des carrés {f(sc(a) + sc(b))}")
    print(f"boosting, pas 0.5 : la prévision pour 16 ans passe de {f(t.mean())} à {f(t.mean() + 0.5 * (t[s > 12].mean() - t.mean()))}")
    v = lambda r, B: r * 4 + (1 - r) * 4 / B
    print(f"moyenne de 100 arbres de variance 4 : corrélation 0.6 -> {f(v(0.6, 100))} ; corrélation 0.2 -> {f(v(0.2, 100))} ; corrélation 0 -> {f(v(0, 100))}")


def partie2():
    un, A = np.ones(16000), arbre(X[AJU], y[AJU], np.ones(16000), 2, 50)
    for n, nom in enumerate(("question 1", "   si oui", "   si non"), 1):
        print(f"{nom} : {NOMS[A[0][n]]} <= {A[1][n]} ?")
    print("quatre groupes, salaire typique : " + ", ".join(f(math.exp(v), 0) for v in A[2][4:8]))
    for p in (2, 4, 6, 8, 10, 12):
        T = [arbre(X[AJU], y[AJU], un, p, k) for k in (5, 50)]
        a, b = (" et ".join(f(rmse(y[i] - suivre(A, X[i])), 4) for A in T) for i in (AJU, VAL))
        print(f"profondeur {p} : RMSE d'ajustement {a} ; de validation {b} (5, puis 50 hommes par feuille)")


def partie3():
    for m in (8, 3):
        r = foret(X[AJU], y[AJU], X[VAL], m=m, etapes=(1, 10, 30, 100))
        print(f"{m} variables par question : " + " ; ".join(f"{b} arbre{'s' if b > 1 else ''} {f(rmse(y[VAL] - p), 4)}" for b, p in r.items()))


def partie4():
    for q in (1, 3, 5):
        r = boosting(X[AJU], y[AJU], X[VAL], 400, prof=q, etapes=(25, 50, 100, 200, 400))
        print(f"arbres de profondeur {q} : " + " ; ".join(f"{b} arbres {f(rmse(y[VAL] - p), 4)}" for b, p in r.items()))


def partie5():
    M = modeles(APP, X[TEST])
    M["moyenne"] = (M["regression"] + M["reseau"] + M["boosting"]) / 3
    e = {n: y[TEST] - p for n, p in M.items()}
    for n in e:
        d = e[n]**2 - e["regression"]**2
        print(f"{n} : RMSE {f(rmse(e[n]), 4)}" + ("" if n == "regression" else f" ; contre la régression, z = {f(d.mean() / math.sqrt(d.var() / len(d)))}"))
    c = lambda a, b: f(np.corrcoef(e[a], e[b])[0, 1], 3)
    print(f"corrélation des erreurs : réseau et boosting {c('reseau', 'boosting')} ; régression et forêt {c('regression', 'foret')}")


def partie6():
    for n, monde in MONDES.items():
        for k in (0, 20):
            r = [essai(monde, k, 6400 + g) for g in range(1, 6)]
            print(f"monde {n}, {k} variables inutiles : " + " ; ".join(f"{m} {f(np.mean([q[m] for q in r]))}" for m in r[0]))


# Hors des données : on n'apprend que sur les hommes de 30 ans d'expérience au plus, et l'on prévoit les autres.
def partie7():
    i, j = AJU[X[AJU, 1] <= 30], VAL[X[VAL, 1] > 30]
    print(f"{len(i)} hommes pour apprendre (expérience <= 30), {len(j)} à prévoir (> 30)")
    for n, p in modeles(i, X[j]).items():
        print(f"{n} : RMSE {f(rmse(y[j] - p), 4)} ; erreur moyenne {f(np.mean(y[j] - p), 3)}")
    print("les mêmes hommes, prévus par des modèles qui ont vu tous les âges : " + " ; ".join(f"{n} {f(rmse(y[j] - p), 4)}" for n, p in modeles(AJU, X[j]).items()))


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
