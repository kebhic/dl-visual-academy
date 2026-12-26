# ============================================================================================
#  Module 7, séance 7.6 — La lumière mesure-t-elle l'activité ?
#  La lumière de la nuit, comparée au PIB, à l'électricité, au gaz brûlé et aux habitants
#  Partie 1 : nombres inventés ; 2 à 7 : données RÉELLES (NASA et data-dz, Banque mondiale, Ember, Global Carbon Budget, WorldPop, recensement de 2008)
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m7s06.py        toutes les parties (une seconde) ;   python tp_m7s06.py 5    une seule partie
# ============================================================================================
import csv
import sys
import numpy as np


def f(v, k=2):
    v = 0.0 if abs(v) < 0.5 * 10.0**-k else v
    return f"{v:.{k}f}"


def ligne(v, k=2):
    return " ".join(f(a, k) for a in v)


# Les données : HAB et VIDE (lumière des 69 wilayas, zones habitées et zones sans habitants), P (le pays, par année), W (les habitants).
def lire(nom):
    L = list(csv.DictReader(open(nom, encoding="utf-8")))
    return {c: [l[c] if c == "wilaya" else np.nan if l[c] == "NA" else float(l[c]) for l in L] for c in L[0]}


D, P, W = lire("lumieres_wilayas.csv"), lire("pays.csv"), lire("habitants.csv")
NOM, AN = W["wilaya"], np.arange(2012, 2026)
PIB, ELEC, TORCHE, POP, RECENS = (np.array(v) for v in (P["pib"], P["electricite"], P["torchage"], W["population_2025"], W["recensement_2008"]))
HAB, VIDE = (np.array(D[k]).reshape(14, 69).T for k in ("habitee", "vide"))
LUM = HAB.sum(0) / 1000


# La croissance annuelle, en % (différence des logarithmes) ; et l'intervalle à 95 % d'une corrélation (formule de Fisher).
def croit(x):
    return 100 * np.diff(np.log(x))


def cor(x, y):
    return np.corrcoef(x, y)[0, 1]


def corr(nom, x, y):
    r, n = cor(x, y), len(x)
    i = [np.tanh(np.arctanh(r) + s / np.sqrt(n - 3)) for s in (-1.96, 1.96)]
    print(f"{nom} : corrélation {f(r)} ; intervalle {f(i[0])} à {f(i[1])} ({n} points)")


# Une droite : constante, pente, erreur type robuste de la pente, R2.
def droite(x, y):
    d, n = x - np.mean(x), len(x)
    b = np.sum(d * y) / np.sum(d**2)
    a = np.mean(y) - b * np.mean(x)
    return a, b, np.sqrt(np.sum(d**2 * (y - a - b * x)**2) * n / (n - 2)) / np.sum(d**2), cor(x, y)**2


# À la main : une corrélation de trois points ; puis deux mesures bruitées de la même croissance, et leur meilleure moyenne.
def partie1():
    g, l = np.array([1.0, 2, 3]), np.array([2.0, 3, 7])
    print(f"PIB 1 2 3, lumière 2 3 7 : somme des produits {f(np.sum((g - 2) * (l - 4)), 0)}, corrélation {f(cor(g, l), 3)}, pente {f(droite(g, l)[1], 1)}")
    v = np.array([1.0, 4])
    w = (1 / v) / np.sum(1 / v)
    print(f"deux mesures, 3 et 5, de variances 1 et 4 : poids {ligne(w, 1)} ; moyenne {f(np.sum(w * [3, 5]), 1)} ; variance {f(np.sum(w**2 * v), 1)}")


# Les niveaux : tout ce qui monte se ressemble.
def partie2():
    l, g, e = np.log(LUM), np.log(PIB), np.log(ELEC)
    k = ~np.isnan(e)
    print(f"lumière et PIB : {f(cor(l, g), 3)} ; lumière et électricité : {f(cor(l[k], e[k]), 3)} ; lumière et numéro de l'année : {f(cor(l, AN), 3)}")
    print(f"2012 à 2025 : lumière {f(100 * (LUM[13] / LUM[0] - 1), 1)} %, PIB {f(100 * (PIB[13] / PIB[0] - 1), 1)} % ; rapport des croissances {f((l[13] - l[0]) / (g[13] - g[0]))}")


# Les croissances : les bonnes années de l'une sont-elles les bonnes années de l'autre ?
def partie3():
    l, g, e = croit(LUM), croit(PIB), croit(ELEC)
    k, s = ~np.isnan(e), AN[1:] != 2020
    print("lumière :", ligne(l, 1))
    print("PIB :", ligne(g, 1))
    print("électricité, jusqu'en 2024 :", ligne(e[k], 1))
    corr("lumière et PIB", l, g)
    corr("lumière et PIB, sans 2020", l[s], g[s])
    corr("lumière et électricité", l[k], e[k])
    corr("électricité et PIB", e[k], g[k])
    b = droite(g, l)
    print(f"un point de PIB en plus : {f(b[1])} point de lumière (erreur type {f(b[2])}) ; R2 {f(b[3])}")


# Le gaz brûlé : la lumière sans habitants suit-elle les émissions des torchères ?
def partie4():
    v = VIDE.sum(0) / 1000
    print("lumière sans habitants :", ligne(v, 1))
    print("CO2 des torchères, en millions de tonnes :", ligne(TORCHE, 1))
    corr("niveaux", np.log(v), np.log(TORCHE))
    corr("croissances", croit(v), croit(TORCHE))


# Les wilayas : la lumière suit-elle les habitants ? En 2025 avec WorldPop ; en 2012 avec le recensement de 2008, sur les 48 anciennes wilayas.
def partie5():
    x, y = np.log(POP), np.log(HAB[:, 13])
    b = droite(x, y)
    q = np.exp(y - b[0] - b[1] * x)
    o = np.argsort(-q)
    print(f"69 wilayas, 2025 : dix fois plus d'habitants, lumière multipliée par {f(10**b[1], 1)} ; pente {f(b[1])} (erreur type {f(b[2])}) ; R2 {f(b[3])}")
    s = np.array([n not in ("Ouargla", "Illizi") for n in NOM])
    b = droite(x[s], y[s])
    print(f"sans Ouargla ni Illizi : pente {f(b[1])} (erreur type {f(b[2])}) ; R2 {f(b[3])}")
    dit = lambda o: ", ".join(f"{NOM[i]} {f(q[i], 1)}" for i in o)
    print("lumière observée / lumière attendue :", dit(o[:4]), "...", dit(o[65:]))
    z = 1000 * HAB[:, 13] / POP
    print(f"lumière pour 1000 habitants : médiane {f(np.median(z), 1)} ; " + ", ".join(f"{n} {f(z[NOM.index(n)], 1)}" for n in ("Béjaïa", "Alger", "Ouargla", "Illizi")))
    h = np.log(np.bincount(np.array(W["mere_48"], int), HAB[:, 0])[1:])
    r, s = np.log(RECENS[:48]), s[:48]
    b, c = droite(r, h), droite(r[s], h[s])
    print(f"48 wilayas, lumière de 2012 et recensement de 2008 : pente {f(b[1])} ({f(b[2])}), R2 {f(b[3])} ; sans Ouargla ni Illizi : pente {f(c[1])} ({f(c[2])}), R2 {f(c[3])}")


# Deux mesures valent mieux qu'une ? Le poids du PIB officiel dans la meilleure moyenne, selon la confiance qu'on lui donne.
def partie6():
    g, l = croit(PIB), croit(LUM)
    r2, b = cor(g, l)**2, droite(l, g)
    a = b[0] + b[1] * l
    print(f"croissance du PIB lue dans la lumière : {ligne(a, 1)} ; R2 {f(r2)}")
    for phi in (1, 0.9, 0.7, 0.5):
        w = (phi - r2) / (1 - r2)
        print(f"confiance {f(phi, 1)} : poids du PIB officiel {f(w)}, de la lumière {f(1 - w)} ; croissance de 2025 : {f(w * g[12] + (1 - w) * a[12], 1)} %")


# La lumière de l'année aide-t-elle à deviner la croissance du PIB ? De 2018 à 2025, chaque droite n'utilise que les années passées.
def partie7():
    g, l, E = croit(PIB), croit(LUM), []
    for t in range(5, 13):
        b = droite(l[:t], g[:t])
        E.append([abs(g[t] - p) for p in (np.mean(g[:t]), g[t - 1], b[0] + b[1] * l[t])])
    E, s = np.array(E), np.arange(2018, 2026) != 2020
    for j, nom in enumerate(("la moyenne du passé", "comme l'an dernier", "avec la lumière de l'année")):
        d = E[:, j] - E[:, 0]
        print(f"{nom} : erreur {f(E[:, j].mean())} point" + (f" ; écart {f(d.mean())}, erreur type {f(d.std(ddof=1) / np.sqrt(8))}" if j else "") + f" ; sans 2020 : {f(E[s, j].mean())}")
    print("erreur par année, avec la lumière :", ligne(E[:, 2], 1))
    print("erreur par année, la moyenne :", ligne(E[:, 0], 1))


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    for k in [int(a) for a in sys.argv[1:]] or range(1, 8):
        print(f"--- partie {k}")
        PARTIES[k - 1]()
