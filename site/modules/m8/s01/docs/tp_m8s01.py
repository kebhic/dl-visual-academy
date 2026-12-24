# ============================================================================================
#  Module 8, séance 8.1 — Un tableau à deux entrées
#  Des pays en lignes, des années en colonnes : compare-t-on des pays, ou des années ?
#  Partie 1 : nombres inventés ; 2 à 7 : données RÉELLES (PIB et CO2 par habitant, 162 pays, 1990-2022, Our World in Data)
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m8s01.py        toutes les parties (quelques secondes) ;   python tp_m8s01.py 3    une seule partie
# ============================================================================================
import csv
import sys
import numpy as np


def f(v, k=2):
    v = 0.0 if abs(v) < 0.5 * 10.0**-k else v
    return f"{v:.{k}f}"


def ligne(v, k=2):
    return " ".join(f(a, k) for a in v)


# Les données : un pays par ligne, une année par colonne. PIB (dollars de 2011, à pouvoir d'achat égal) et CO2 (tonnes), par habitant.
with open("panel_pays.csv", encoding="utf-8") as h:
    LU = list(csv.reader(h))[1:]
ANNEES = np.arange(1990, 2023)
CODE = [l[0] for l in LU[::33]]
PIB, CO2 = (np.array([float(l[j]) for l in LU]).reshape(-1, 33) for j in (3, 4))
X, Y = np.log(PIB), np.log(CO2)
ALG = CODE.index("DZA")


# Le partage : chaque case = moyenne générale + écart du pays + écart de l'année + reste.
def partage(Z):
    g = Z.mean()
    pays, annee = Z.mean(1) - g, Z.mean(0) - g
    return g, pays, annee, Z - g - pays[:, None] - annee


# Les trois morceaux de la variation totale : entre pays, entre années, reste (sommes de carrés).
def morceaux(Z):
    g, p, a, r = partage(Z)
    return np.array([Z.shape[1] * np.sum(p**2), Z.shape[0] * np.sum(a**2), np.sum(r**2)])


# Une pente : écarts de x fois écarts de y, divisé par les écarts de x au carré.
def pente(u, v):
    return np.sum(u * v) / max(np.sum(u * u), 1e-300)


# Cinq pentes tirées du même tableau.
def pentes(X, Y):
    (g, p, a, r), (h, q, b, s) = partage(X), partage(Y)
    return {"tout mélangé": pente(X - g, Y - h),
            "entre pays": pente(p, q),
            "dans les pays": pente(X - g - p[:, None], Y - h - q[:, None]),
            "entre années": pente(a, b),
            "dans les pays, sans l'effet des années": pente(r, s)}


# Générateur de Park et Miller : x <- 16807 x mod (2^31 - 1) ; dix valeurs jetées.
def uniformes(graine, n):
    x, u = graine, np.empty(n + 10)
    for i in range(n + 10):
        x = x * 16807 % 2147483647
        u[i] = x / 2147483647
    return u[10:]


def partie1():
    Z = np.array([[1, 2, 3], [4, 5, 9], [7, 11, 12.0]])
    g, p, a, r = partage(Z)
    print(f"moyenne générale {f(g, 0)} ; écarts des pays {ligne(p, 0)} ; écarts des années {ligne(a, 0)}")
    print("reste : " + " | ".join(ligne(l, 0) for l in r))
    m = morceaux(Z)
    print(f"entre pays {f(m[0], 0)}, entre années {f(m[1], 0)}, reste {f(m[2], 0)}, total {f(np.sum((Z - g)**2), 0)} ; parts {ligne(100 * m / m.sum(), 1)} %")
    U, V = np.array([[1, 2, 3], [5, 6, 7.0]]), np.array([[1.5, 2, 2.5], [9.5, 10, 10.5]])
    q, e = pentes(U, V), morceaux(U)
    t = e[0] / e.sum()
    print(f"pentes : entre pays {f(q['entre pays'])}, dans les pays {f(q['dans les pays'])}, tout mélangé {f(q['tout mélangé'], 3)}")
    print(f"part de x entre pays {f(t, 3)} ; {f(t, 3)} x 2 + {f(1 - t, 3)} x 0.5 = {f(t * 2 + (1 - t) * 0.5, 3)}")


def partie2():
    print(f"{len(X)} pays, {X.shape[1]} années, {X.size} cases")
    for nom, c in (("Algérie", "DZA"), ("France", "FRA"), ("Chine", "CHN"), ("Royaume-Uni", "GBR")):
        i = CODE.index(c)
        print(f"{nom} : PIB {ligne(PIB[i, [0, -1]], 0)} dollars ; CO2 {ligne(CO2[i, [0, -1]], 2)} tonnes")
    print(f"pays médian : PIB {ligne(np.median(PIB, 0)[[0, -1]], 0)} ; CO2 {ligne(np.median(CO2, 0)[[0, -1]], 2)}")


def partie3():
    for nom, Z in (("PIB par habitant (log)", X), ("CO2 par habitant (log)", Y)):
        m = morceaux(Z)
        print(f"{nom} : entre pays {f(100 * m[0] / m.sum(), 1)} %, entre années {f(100 * m[1] / m.sum(), 1)} %, reste {f(100 * m[2] / m.sum(), 1)} %")
    for nom, Z in (("PIB", X), ("CO2", Y)):
        g, p, a, r = partage(Z)
        print(f"Algérie en 2022, {nom} : moyenne {f(g)} + pays {f(p[ALG])} + année {f(a[-1])} + reste {f(r[ALG, -1])} = {f(Z[ALG, -1])}")


def partie4():
    q, e = pentes(X, Y), morceaux(X)
    for k, v in q.items():
        print(f"{k} : {f(v, 3)}")
    t = e[0] / e.sum()
    print(f"vérification : {f(t, 3)} x {f(q['entre pays'], 3)} + {f(1 - t, 3)} x {f(q['dans les pays'], 3)} = {f(t * q['entre pays'] + (1 - t) * q['dans les pays'], 3)}")


def partie5():
    b = np.array([pente(x - x.mean(), y - y.mean()) for x, y in zip(X, Y)])
    print(f"une pente par pays : {np.sum(b < 0)} négatives sur {len(b)} ; quartiles {ligne(np.percentile(b, [25, 50, 75]))}")
    for nom, c in (("Algérie", "DZA"), ("Maroc", "MAR"), ("Tunisie", "TUN"), ("Chine", "CHN"), ("France", "FRA"), ("Royaume-Uni", "GBR")):
        print(f"{nom} : {f(b[CODE.index(c)])}")


# L'épreuve : on estime les pentes sur 1990-2006, puis on prévoit pour chaque pays la variation du CO2 de 2006 à 2022, en connaissant celle du PIB.
def partie6():
    q, dx, dy = pentes(X[:, :17], Y[:, :17]), X[:, 32] - X[:, 16], Y[:, 32] - Y[:, 16]
    print(f"rien ne change : erreur {f(np.mean(np.abs(dy)), 3)}")
    for k in ("tout mélangé", "entre pays", "dans les pays"):
        e = np.abs(q[k] * dx - dy)
        print(f"pente « {k} » {f(q[k], 3)} : erreur {f(e.mean(), 3)}, meilleure que « rien ne change » dans {np.sum(e < np.abs(dy))} pays ; Algérie prévue {f(100 * (np.exp(q[k] * dx[ALG]) - 1), 0)} %")
    print(f"Algérie, 2006 à 2022 : PIB {f(100 * (np.exp(dx[ALG]) - 1), 0)} %, CO2 {f(100 * (np.exp(dy[ALG]) - 1), 0)} %")


# La précision : on retire au hasard 162 pays, avec remise, et l'on recommence 1 000 fois. On tire des pays entiers, jamais des cases.
def partie7():
    n = len(X)
    U = np.floor(n * uniformes(810147, 1000 * n)).astype(int).reshape(1000, n)
    B = np.array([[q["entre pays"], q["dans les pays"]] for q in (pentes(X[i], Y[i]) for i in U)])
    for nom, b in (("entre pays", B[:, 0]), ("dans les pays", B[:, 1]), ("différence", B[:, 0] - B[:, 1])):
        b = np.sort(b)
        print(f"{nom} : de {f(b[24])} à {f(b[975])} (95 % des tirages)")
    for a in (1990, 2000, 2010, 2022):
        x, y = X[:, a - 1990], Y[:, a - 1990]
        print(f"une seule année, {a} : pente {f(pente(x - x.mean(), y - y.mean()), 3)}")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
