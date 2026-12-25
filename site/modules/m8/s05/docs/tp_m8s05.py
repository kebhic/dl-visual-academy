# ============================================================================================
#  Module 8, séance 8.5 — Le monde ou l'Algérie ?
#  Un facteur commun à l'inflation de 89 pays : ce qui vient du monde, ce qui vient du pays, et le prix du pétrole
#  Partie 1 : nombres inventés ; 2, 4, 5, 6 : données RÉELLES (Banque mondiale ; EIA) ; 3 : hasard ; 7 : SIMULATION
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m8s05.py        toutes les parties (quelques secondes) ;   python tp_m8s05.py 3    une seule partie
# ============================================================================================
import csv
import sys
import numpy as np


def f(v, k=2):
    v = 0.0 if abs(v) < 0.5 * 10.0**-k else v
    return f"{v:.{k}f}"


def ligne(v, k=2):
    return " ".join(f(a, k) for a in v)


# Les données : inflation annuelle (89 pays qui n'ont jamais dépassé 40 %, 1990 à 2025) et prix moyen du Brent (dollars, 1989 à 2025).
with open("inflation_pays.csv", encoding="utf-8") as h:
    LU = [l for l in list(csv.reader(h))[1:] if max(float(v) for v in l[2:]) < 40]
CODE, M = [l[0] for l in LU], np.array([[float(v) for v in l[2:]] for l in LU])
with open("brent.csv", encoding="utf-8") as h:
    BRENT = np.array([float(l[1]) for l in list(csv.reader(h))[1:]])
ALG = CODE.index("DZA")
# Trois regards : le niveau depuis 1990, le niveau depuis 2000, la variation d'une année à la suivante (depuis 1991).
REGARDS = {"niveau, 1990-2025": M, "niveau, 2000-2025": M[:, 10:], "variation, 1991-2025": M[:, 1:] - M[:, :-1]}


# Réduire : chaque pays a une moyenne de 0 et un écart type de 1. Sinon, les pays agités commanderaient.
def reduire(Z):
    Z = Z - Z.mean(1, keepdims=True)
    return Z / np.sqrt(np.mean(Z * Z, 1, keepdims=True))


# Le facteur commun : une moyenne pondérée des pays. Le poids d'un pays est son lien avec le facteur ; on recommence jusqu'à ce que rien ne bouge.
def facteur(Z, tours=300):
    p = np.ones(len(Z))
    for _ in range(tours):
        F = p @ Z
        F = F / np.sqrt(np.mean(F * F))
        p = Z @ F / len(F)
    return F, p


# La part du facteur : la moyenne des R2 (le carré du lien de chaque pays avec le facteur).
def part(Z):
    return np.mean(facteur(Z)[1]**2)


def lien(u, v):
    u, v = u - u.mean(), v - v.mean()
    return np.sum(u * v) / np.sqrt(np.sum(u * u) * np.sum(v * v))


# Le lien d'un pays avec le monde, le monde étant calculé SANS ce pays.
def lien_monde(D, i):
    return lien(D[i], facteur(reduire(np.delete(D, i, 0)))[0])


# Générateur de Park et Miller, puis nombres « normaux » par la méthode de Box et Muller.
def uniformes(graine, n):
    x, u = graine, np.empty(n + 10)
    for i in range(n + 10):
        x = x * 16807 % 2147483647
        u[i] = x / 2147483647
    return u[10:]


def normales(graine, n):
    u = uniformes(graine, 2 * n)
    return np.sqrt(-2 * np.log(u[::2])) * np.cos(2 * np.pi * u[1::2])


def partie1():
    Z = np.array([[1, -1, 1, -1], [1, -1, 1, -1], [1, 1, -1, -1.0]])
    m = Z.mean(0)
    print(f"moyenne simple : {ligne(m)} ; R2 des trois pays : {ligne([lien(z, m)**2 for z in Z], 1)}")
    R, p = Z @ Z.T / 4, np.ones(3)
    for k in (1, 2, 3):
        p = R @ p
        print(f"tour {k} : poids {ligne(p, 0)}")
    F, p = facteur(Z)
    print(f"facteur : {ligne(F, 0)} ; R2 : {ligne(p**2, 1)} ; part {f(100 * np.mean(p**2), 1)} %")


def partie2():
    print(f"{len(M)} pays, {M.shape[1]} années")
    F, p = facteur(reduire(M))
    print(f"part du facteur : {f(100 * np.mean(p**2), 1)} % ; lien avec la moyenne simple des pays réduits : {f(lien(F, reduire(M).mean(0)), 3)}")
    print("le facteur, années fortes et faibles : " + ", ".join(f"{a} {f(F[a - 1990], 1)}" for a in (1990, 1999, 2008, 2009, 2015, 2020, 2022, 2025)))


# Le hasard fait-il aussi bien ? On décale chaque pays d'un nombre d'années au hasard (en cercle) : son histoire reste, le lien avec les autres disparaît.
def partie3():
    U = uniformes(850521, 600 * len(M)).reshape(3, 200, len(M))
    for k, (nom, D) in enumerate(REGARDS.items()):
        Z, T = reduire(D), D.shape[1]
        h = []
        for u in U[k]:
            d = np.floor(T * u).astype(int)
            h.append(part(Z[np.arange(len(Z))[:, None], (np.arange(T) + d[:, None]) % T]))
        print(f"{nom} : part du facteur {f(100 * part(Z), 1)} % ; hasard : {f(100 * np.mean(h), 1)} % en moyenne, {f(100 * np.max(h), 1)} % au plus")


def partie4():
    print("R2 du monde (calculé sans le pays) : " + " | ".join(REGARDS))
    for nom, c in (("Italie", "ITA"), ("France", "FRA"), ("Japon", "JPN"), ("Maroc", "MAR"), ("Tunisie", "TUN"), ("Algérie", "DZA"), ("Égypte", "EGY"), ("Inde", "IND")):
        print(f"{nom} : {ligne([100 * lien_monde(D, CODE.index(c))**2 for D in REGARDS.values()], 0)} %")
    print(f"pays médian : {ligne([100 * np.median([lien_monde(D, i)**2 for i in range(len(M))]) for D in REGARDS.values()], 0)} %")
    r = np.array([lien_monde(REGARDS['variation, 1991-2025'], i)**2 for i in range(len(M))])
    print(f"rang de l'Algérie, en variation : {np.sum(r > r[ALG]) + 1} sur {len(M)}")


# Une année en Algérie = moyenne du pays + part du monde + part propre (niveau depuis 2000, monde calculé sans l'Algérie).
def partie5():
    D = REGARDS["niveau, 2000-2025"]
    F, x = facteur(reduire(np.delete(D, ALG, 0)))[0], D[ALG]
    b = np.mean((x - x.mean()) * F)
    print(f"Algérie depuis 2000 : moyenne {f(x.mean())} ; quand le facteur monte de 1, l'inflation monte de {f(b)} point")
    for a in (2000, 2008, 2012, 2015, 2022, 2025):
        t = a - 2000
        print(f"{a} : {f(x[t])} = {f(x.mean())} + monde {f(b * F[t])} + propre {f(x[t] - x.mean() - b * F[t])}")


# Le pétrole : variation du Brent (en logarithme) et variation de l'inflation.
def partie6():
    D = REGARDS["variation, 1991-2025"]
    d = np.log(BRENT[1:]) - np.log(BRENT[:-1])
    m = np.median(M[:, 1:], 0) - np.median(M[:, :-1], 0)
    series = {"facteur commun": facteur(reduire(D))[0], "inflation médiane": m, "France": D[CODE.index("FRA")], "Maroc": D[CODE.index("MAR")], "Algérie": D[ALG]}
    for nom, y in series.items():
        r, x = lien(y, d[1:]), d[1:] - d[1:].mean()
        z, e = np.arctanh(r), 1.96 / np.sqrt(len(y) - 3)
        fin = "" if nom == "facteur commun" else f" ; Brent +10 % : {f(np.sum(x * y) / np.sum(x * x) * np.log(1.1))} point"
        print(f"{nom} : lien avec le Brent de l'année {f(r)} (de {f(np.tanh(z - e))} à {f(np.tanh(z + e))}), de l'année d'avant {f(lien(y, d[:-1]))}{fin}")


# Simulation : 89 pays SANS aucun lien. Chacun a sa propre baisse lente de l'inflation, et son propre hasard.
def partie7():
    n, T = 89, 36
    z = normales(857713, n * (T + 1))
    pente, e = np.abs(z[:n]), z[n:].reshape(n, T)
    D = -pente[:, None] * (np.arange(T) - 17.5) / 10 + e
    for nom, Q in (("niveau", D), ("variation", D[:, 1:] - D[:, :-1])):
        print(f"pays sans lien, {nom} : part du facteur {f(100 * part(reduire(Q)), 1)} %")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
