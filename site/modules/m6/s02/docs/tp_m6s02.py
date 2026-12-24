# ============================================================================================
#  Module 6, séance 6.2 — Le salaire et l'école
#  L'équation de Mincer face à un petit réseau de neurones : que gagne-t-on, et que voit-on ?
#  Partie 1 : nombres inventés ; 2 à 7 : données RÉELLES (Current Population Survey, États-Unis, mars 1988 ; jeu CPS1988 du paquet R « AER »)
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m6s02.py        toutes les parties (environ une minute) ;   python tp_m6s02.py 3    une seule partie
# ============================================================================================
import csv
import functools
import math
import sys
import numpy as np


def f(v, k=2):
    v = 0.0 if abs(v) < 0.5 * 10.0**-k else v
    return f"{v:.{k}f}"


def liste(v, k=2):
    return ", ".join(f(a, k) for a in v)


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


# Les données : 28 155 hommes salariés. y : logarithme du salaire par semaine. Z : huit variables. x : expérience, en unités de 40 ans.
with open("cps1988.csv", encoding="utf-8") as h:
    L = list(csv.DictReader(h))
salaire, s, annees = (np.array([float(l[k]) for l in L]) for k in ("wage", "education", "experience"))
y, x = np.log(salaire), annees / 40
VARIABLES = (("noir", "ethnicity", "afam"), ("ville", "smsa", "yes"), ("partiel", "parttime", "yes"), ("midwest", "region", "midwest"), ("sud", "region", "south"), ("ouest", "region", "west"))
Z = np.column_stack([s, annees] + [[float(l[k] == v) for l in L] for _, k, v in VARIABLES])
HASARD = np.argsort(uniformes(6200, len(y)))
APP, TEST = HASARD[:20000], HASARD[20000:]
AJU, VAL = APP[:16000], APP[16000:]

# Quatre régressions, de la plus simple à la plus riche. « enrichie » a été écrite après avoir regardé le réseau (partie 5).
o, C, p_ = np.ones(len(y)), Z[:, 2:], Z[:, 4]
COLONNES = {"mincer": np.column_stack([o, s, x, x**2]), "controles": np.column_stack([o, s, x, x**2, C]), "souple": np.column_stack([o, s, x, x**2, x**3, x**4, C]),
            "enrichie": np.column_stack([o, s, x, x**2, x**3, x**4, C, s**2, s * x, p_ * s, p_ * x, p_ * x**2])}


def mco(A, y):
    return np.linalg.solve(A.T @ A, A.T @ y)


def regression(nom, i):
    b = mco(COLONNES[nom][i], y[i])
    return lambda j: COLONNES[nom][j] @ b


def quantile(v, p):
    return np.sort(v)[math.ceil(p * len(v)) - 1]


def rmse(e):
    return math.sqrt(np.mean(e**2))


# Le réseau : une couche cachée de h neurones tanh. Variables et salaire centrés et réduits ; pénalité lambda / n x somme des carrés des poids ; Adam.
def reseau(i, h, lam, graine, tours=300, pas=0.02):
    m, e, my, ey, n = Z[i].mean(0), Z[i].std(0), y[i].mean(), y[i].std(), len(i)
    X, t, z = (Z[i] - m) / e, ((y[i] - my) / ey)[:, None], 0.3 * normales(graine, 9 * h)
    p = {"W": z[:8 * h].reshape(h, 8).T, "a": np.zeros((1, h)), "v": z[8 * h:, None], "b": np.zeros((1, 1))}
    u, r = ({w: np.zeros_like(p[w]) for w in p} for _ in range(2))
    for k in range(1, tours + 1):
        H = np.tanh(X @ p["W"] + p["a"])
        d = 2 * (H @ p["v"] + p["b"] - t) / n
        g = (1 - H**2) * (d @ p["v"].T)
        G = {"W": X.T @ g, "a": g.sum(0, keepdims=True), "v": H.T @ d, "b": d.sum(0, keepdims=True)}
        for w in p:
            q = G[w] + 2 * lam / n * p[w]
            u[w], r[w] = 0.9 * u[w] + 0.1 * q, 0.999 * r[w] + 0.001 * q**2
            p[w] = p[w] - pas * (u[w] / (1 - 0.9**k)) / (np.sqrt(r[w] / (1 - 0.999**k)) + 1e-8)
    return lambda A: my + ey * (np.tanh((A - m) / e @ p["W"] + p["a"]) @ p["v"] + p["b"])[:, 0]


# On garde la moyenne de trois réseaux, appris depuis trois départs différents.
def trois(i, h=8, lam=10):
    N = [reseau(i, h, lam, g) for g in (6201, 6202, 6203)]
    return lambda A: sum(p(A) for p in N) / 3


@functools.lru_cache(None)
def final():
    return trois(APP)


# Un homme type : blanc, en ville, dans le Sud, à temps plein, sauf indication contraire.
def homme(etudes, experience, partiel=0):
    a, b = np.broadcast_arrays(np.atleast_1d(np.asarray(etudes, float)), np.atleast_1d(np.asarray(experience, float)))
    A = np.zeros((len(a), 8))
    A[:, 0], A[:, 1], A[:, 3], A[:, 4], A[:, 6] = a, b, 1, partiel, 1
    return A


def partie1():
    l = lambda s, x: 4 + 0.10 * s + 0.08 * x - 0.002 * x**2
    print(f"12 ans d'études, 10 ans d'expérience : ln(salaire) = {f(l(12, 10))} ; salaire {f(math.exp(l(12, 10)), 0)}")
    print(f"une année d'études de plus : salaire {f(math.exp(l(13, 10)), 0)} ; hausse de {f(100 * (math.exp(0.10) - 1), 1)} %")
    print(f"sommet de l'expérience : 0.08 / (2 x 0.002) = {f(0.08 / 0.004, 0)} ans")
    print(f"un neurone : 5.5 + 1.2 x tanh(0.5) = {f(5.5 + 1.2 * math.tanh(0.5), 3)} ; pente au même point : {f(1.2 * (1 - math.tanh(0.5)**2), 3)}")


def partie2():
    q = ", ".join(f"{n} {f(quantile(salaire, p), 0)}" for n, p in (("décile bas", 0.1), ("médiane", 0.5), ("décile haut", 0.9)))
    print(f"{len(y)} hommes ; salaire par semaine : {q} ; moyenne {f(salaire.mean(), 0)}")
    print(f"études : médiane {quantile(s, 0.5):.0f} ans ; expérience : médiane {quantile(annees, 0.5):.0f} ans, de {annees.min():.0f} à {annees.max():.0f}")
    for a, b in ((0, 11), (12, 12), (13, 15), (16, 16), (17, 18)):
        i = APP[(s[APP] >= a) & (s[APP] <= b)]
        print(f"études {a}{f' à {b}' if b > a else ''} ans : {len(i)} hommes, salaire médian {f(quantile(salaire[i], 0.5), 0)}")
    print(f"apprentissage {len(APP)} (dont {len(VAL)} pour choisir) ; test {len(TEST)}")


# Mincer : coefficients, erreurs types classiques, puis robustes à l'hétéroscédasticité (White).
def partie3():
    for nom in ("mincer", "controles"):
        A = COLONNES[nom][APP]
        b = mco(A, y[APP])
        e, V = y[APP] - A @ b, np.linalg.inv(A.T @ A)
        et = np.sqrt(np.diag(V) * np.sum(e**2) / (len(A) - A.shape[1]))
        er = np.sqrt(np.diag(V @ ((A * e[:, None]).T @ (A * e[:, None])) @ V))
        r2 = 1 - np.sum(e**2) / np.sum((y[APP] - y[APP].mean())**2)
        print(f"{nom} : études {f(b[1], 4)} (erreur type {f(et[1], 4)}, robuste {f(er[1], 4)}) ; expérience {f(b[2] / 40, 4)} ; carré {f(b[3] / 1600, 5)} ; sommet à {f(-40 * b[2] / (2 * b[3]), 0)} ans ; R2 {f(r2, 3)}")
        if nom == "controles":
            print("   " + ", ".join(f"{v[0]} {f(c, 3)}" for v, c in zip(VARIABLES, b[4:])))


# Choisir la taille et la pénalité : 16 000 hommes pour ajuster, 4 000 pour comparer. Le test reste fermé.
def partie4():
    for nom in ("mincer", "controles", "souple"):
        print(f"régression {nom}, {COLONNES[nom].shape[1]} coefficients : RMSE {f(rmse(y[VAL] - regression(nom, AJU)(VAL)), 4)}")
    for h in (4, 8, 16):
        print(f"réseau de {h} neurones, {10 * h + 1} paramètres : " + " ; ".join(f"lambda {l} : {f(rmse(y[VAL] - reseau(AJU, h, l, 6201)(Z[VAL])), 4)}" for l in (1, 10, 100)))


# Que voit le réseau ? On fait varier une chose à la fois, pour un homme type. Puis on écrit la régression « enrichie ».
def partie5():
    g = lambda *a: final()(homme(*a))
    k = np.array([0, 5, 10, 20, 30, 40, 50])
    for p, nom in enumerate(("temps plein", "temps partiel")):
        print(f"{nom}, 12 ans d'études, salaire à {', '.join(map(str, k))} ans d'expérience : {liste(np.exp(g(12, k, p)), 0)}")
    k = np.array([2, 10, 20, 30, 40])
    print(f"une année d'études de plus, entre 12 et 16, à {', '.join(map(str, k))} ans d'expérience : {liste(100 * (g(16, k) - g(12, k)) / 4, 1)} %")
    k = np.array([6, 8, 10, 12, 14, 16])
    print(f"une année d'études de plus à partir de {', '.join(map(str, k))} ans, à 20 ans d'expérience : {liste(100 * (g(k + 1, 20) - g(k, 20)), 1)} %")
    print(f"régression enrichie, {COLONNES['enrichie'].shape[1]} coefficients : RMSE de validation {f(rmse(y[VAL] - regression('enrichie', AJU)(VAL)), 4)}")
    print(f"trois réseaux : RMSE de validation {f(rmse(y[VAL] - trois(AJU)(Z[VAL])), 4)}")


# Le test, une seule fois : 8 155 hommes. Comparaison de deux modèles : différence moyenne des carrés, divisée par son erreur type.
def partie6():
    E = {"moyenne": y[TEST] - y[APP].mean()} | {n: y[TEST] - regression(n, APP)(TEST) for n in COLONNES} | {"reseau": y[TEST] - final()(Z[TEST])}
    for n, e in E.items():
        r2 = 1 - np.sum(e**2) / np.sum((y[TEST] - y[TEST].mean())**2)
        print(f"{n} : RMSE {f(rmse(e), 4)} ; R2 {f(r2, 3)} ; erreur typique : un facteur {f(math.exp(rmse(e)))}")
    for n in ("controles", "enrichie"):
        d = E[n]**2 - E["reseau"]**2
        print(f"réseau contre {n} : RMSE {f(100 * (1 - rmse(E['reseau']) / rmse(E[n])))} % plus basse ; z = {f(d.mean() / math.sqrt(d.var() / len(d)))}")


# Combien d'hommes faut-il au réseau ? Dix tirages par taille ; un seul départ ; RMSE sur les 4 000 de validation.
def partie7():
    for n in (100, 300, 1000, 3000, 10000):
        r = []
        for k in range(1, 11):
            i = AJU[np.argsort(uniformes(6210 + k, 16000))[:n]]
            r.append([rmse(y[VAL] - regression("controles", i)(VAL)), rmse(y[VAL] - reseau(i, 8, 10, 6201)(Z[VAL]))])
        r = np.array(r)
        print(f"{n} hommes : régression avec contrôles {f(r[:, 0].mean(), 4)} ; réseau {f(r[:, 1].mean(), 4)} ; le réseau gagne {np.sum(r[:, 1] < r[:, 0])} fois sur 10")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
