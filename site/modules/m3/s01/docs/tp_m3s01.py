# Module 3, séance 3.1 — La question et les données : l'inflation mensuelle d'Alger, 2002-2025.
# TP en Python : NumPy et SciPy ; sorties identiques au programme R (R de base).
#
#     python tp_m3s01.py        exécute les sept parties
#     python tp_m3s01.py 4      exécute seulement la partie 4
#
# Données RÉELLES : indice des prix à la consommation de la ville d'Alger (ONS, base 2001 = 100), janvier 2002 à
# décembre 2025, d'après le classeur de la Banque d'Algérie « Indice des prix à la consommation, base 2001 » (indice
# global, huit groupes de produits) et son classeur « Inflation en moyenne annuelle ». Second fichier : les 120 indices
# de la note annuelle de l'ONS 2015-2024, recopiés à part, pour comparer deux sources.
# Troisième fichier (partie 7) : base_mensuelle_2002_2025.csv, dinar, billets, M2 et taux interbancaire (Banque d'Algérie).
import datetime as dt
import math
import sys
import numpy as np
from scipy import stats


def f(v, k=4):
    return f"{v:.{k}f}"


def montrer(nom, v, k=4):
    v = np.atleast_1d(np.asarray(v, dtype=float)).copy()
    v[np.abs(v) < 0.5 * 10.0 ** -k] = 0.0                 # évite l'affichage -0.0000
    print(nom, ":", " ".join(f(x, k) for x in v))


MOIS = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."]


# Calendrier hégirien arithmétique (tabulaire) : 354 ou 355 jours, 11 années abondantes sur 30.
# Jour julien d'une date hégirienne ; 1948439,5 = 1er muharram de l'an 1.
def jj_hegire(an, mois, jour):
    return jour + math.ceil(29.5 * (mois - 1)) + (an - 1) * 354 + math.floor((3 + 11 * an) / 30) + 1948439.5 - 1


def date_jj(jj):                                        # jour julien -> date grégorienne
    return dt.date.fromordinal(int(jj - 1721424.5))


# Premier jour de Ramadan (mois 9) et premier jour de Chawwal (mois 10), années 1422 à 1450 de l'hégire.
def ramadans(a0=1422, a1=1450):
    return [(date_jj(jj_hegire(a, 9, 1)), date_jj(jj_hegire(a, 10, 1))) for a in range(a0, a1 + 1)]


# Part des jours du mois (an, mois) qui tombent en Ramadan.
def part_ramadan(an, mois, P):
    d0, d1 = dt.date(an, mois, 1), dt.date(an + mois // 12, mois % 12 + 1, 1)
    return sum(max(0, (min(d1, b) - max(d0, a)).days) for a, b in P) / (d1 - d0).days


# Les données. pi_t = 100 (I_t / I_{t-1} - 1), à partir de février 2002 : décembre 2001 n'existe que dans l'ancienne base
# (1989 = 100), avec un autre panier. t = 0 désigne janvier 2002 ; pi[0] n'est jamais utilisé.
lire = lambda nom: [l.split(",") for l in open(nom, encoding="utf-8").read().strip().split("\n")[1:]]
L = lire("ipc_alger_2002_2025.csv"); DATES = [x[0] for x in L]; N = len(L); A0 = int(DATES[0][:4])
I = np.array([float(x[1]) for x in L]); G = np.array([[float(v) for v in x[2:10]] for x in L])
POIDS = np.array([430.9, 74.5, 92.9, 49.6, 62, 158.5, 45.2, 86.4]) / 1000
OFF = np.array([float(x[10]) if x[10] else np.nan for x in L])                          # inflation annuelle publiée
pi = np.r_[np.nan, 100 * (I[1:] / I[:-1] - 1)]
P = ramadans()
r = np.array([part_ramadan(A0 + k // 12, k % 12 + 1, P) for k in range(N + 12)])      # r[t] : mois t
rp = np.r_[part_ramadan(A0 - 1, 12, P), r]                                             # rp[t] : r_{t-1}


# Régression de pi_t sur douze indicatrices de mois, r_t et r_{t-1}, pour les mois de k.
def regression(k):
    X0 = np.eye(12)[k % 12]; X = np.column_stack([X0, r[k], rp[k]]); y = pi[k]; n = len(k)
    b = np.linalg.solve(X.T @ X, X.T @ y); e = y - X @ b; s2 = e @ e / (n - 14); se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    e0 = y - X0 @ np.linalg.solve(X0.T @ X0, X0.T @ y); tss = np.sum((y - y.mean()) ** 2); F = ((e0 @ e0 - e @ e) / 2) / s2
    return {"b": b, "se": se, "e": e, "R0": 1 - e0 @ e0 / tss, "R2": 1 - e @ e / tss, "F": F, "p": stats.f.sf(F, 2, n - 14), "n": n}


T1 = np.arange(1, N)                                    # tous les mois où pi est connu (287)


# Les autres données de la Banque d'Algérie, en variations : v[t] est la variation du mois t (en %, en points pour le taux).
def autres():
    B = np.array([[float(v) if v else np.nan for v in x[1:]] for x in lire("base_mensuelle_2002_2025.csv")])     # ligne 0 : décembre 2001
    V = 100 * (B[1:] / B[:-1] - 1); V[:, 4] = B[1:, 4] - B[:-1, 4]; return V


# Les trois retards v[t-1], v[t-2], v[t-3] ajoutent-ils quelque chose à la saison, au Ramadan et à pi[t-1] ? Test F, 2002-2017.
def apport(v):
    t = np.arange(4, 192); W = np.column_stack([v[t - 1], v[t - 2], v[t - 3]]); k = ~np.isnan(W).any(axis=1); t, W = t[k], W[k]
    X = np.column_stack([np.eye(12)[t % 12], r[t], rp[t], pi[t - 1]]); Z = np.column_stack([X, W])
    scr = lambda M: np.sum((pi[t] - M @ np.linalg.solve(M.T @ M, M.T @ pi[t])) ** 2); s0, s1 = scr(X), scr(Z); d = len(t) - 18
    F = ((s0 - s1) / 3) / (s1 / d); return F, d, stats.f.sf(F, 3, d)


def partie1():
    print(f"{N} mois, de {DATES[0]} à {DATES[-1]} ; valeurs manquantes : {int(np.isnan(I).sum() + np.isnan(G).sum())}")
    print(f"indice : de {f(I.min(), 2)} ({DATES[I.argmin()]}) à {f(I.max(), 2)} ({DATES[I.argmax()]}) ; dernier {f(I[-1], 2)}")
    print(f"moyenne pondérée des huit groupes moins indice global : écart maximal {f(np.abs(G @ POIDS - I).max(), 4)}")


def partie2():
    a = np.array([np.nan] * 23 + [100 * (I[t - 11:t + 1].mean() / I[t - 23:t - 11].mean() - 1) for t in range(23, N)]); k = ~np.isnan(OFF); e = np.abs(a[k] - OFF[k])
    print(f"inflation annuelle recalculée moins publiée, {k.sum()} mois (de {DATES[np.argmax(k)]} à {DATES[-1]}) : écart maximal {f(e.max(), 4)}, moyen {f(e.mean(), 4)}")
    J = np.array([float(x[1]) for x in lire("ipc_alger_2015_2024.csv")]); u = np.abs(I[156:276] - J)
    print(f"Banque d'Algérie moins ONS, {len(J)} mois (2015-2024) : écart maximal {f(u.max(), 3)} ; en 2024 (deux décimales) : {f(u[-12:].max(), 3)}")


def partie3():
    m = np.array([I[12 * k:12 * k + 12].mean() for k in range(N // 12)]); d = I[11::12]
    for nom, v in (("moyenne annuelle", 100 * (m[1:] / m[:-1] - 1)), ("glissement de décembre", 100 * (d[1:] / d[:-1] - 1))):
        montrer(f"inflation, {nom}, 2003 à 2013 (%)", v[:11], 2); montrer(f"inflation, {nom}, 2014 à 2025 (%)", v[11:], 2)


def partie4():
    x = pi[T1]; k0, k1 = T1[x.argmin()], T1[x.argmax()]
    print(f"inflation mensuelle ({len(x)} mois) : moyenne {f(x.mean(), 3)}, écart-type {f(x.std(ddof=1), 3)} ; minimum {f(x.min(), 3)} ({DATES[k0]}), "
          f"maximum {f(x.max(), 3)} ({DATES[k1]}) ; mois négatifs : {f(np.mean(x < 0), 3)}")
    montrer("moyenne par mois du calendrier, janvier ... décembre", [x[T1 % 12 == m].mean() for m in range(12)], 2)
    montrer("autocorrélations aux retards 1, 2, 3 et 12", [np.corrcoef(x[k:], x[:-k])[0, 1] for k in (1, 2, 3, 12)], 3)
    C = 100 * (G[1:] - G[:-1]) * POIDS / I[:-1, None]                                   # contributions : leur somme est pi_t
    montrer("part de chaque groupe dans la variance de pi (%)", [100 * np.cov(C[:, j], x)[0, 1] / x.var(ddof=1) for j in range(8)], 1)


def partie5():
    fort = r[T1] >= 0.5; apres = rp[T1] >= 0.5; autres = ~fort & ~apres; x = pi[T1]
    print(f"moyenne de pi : mois à moitié au moins en Ramadan ({fort.sum()}) {f(x[fort].mean(), 3)} ; mois suivants ({apres.sum()}) {f(x[apres].mean(), 3)} ; "
          f"autres ({autres.sum()}) {f(x[autres].mean(), 3)}")
    for lib, k in (("2002-2025", T1), ("2002-2017", T1[T1 < 192]), ("2018-2025", T1[T1 >= 192])):
        R = regression(k)
        print(f"{lib} ({R['n']} mois) : r_t {f(R['b'][12], 3)} ({f(R['se'][12], 3)}), r_{{t-1}} {f(R['b'][13], 3)} ({f(R['se'][13], 3)}) ; "
              f"R2 {f(R['R2'], 3)} (mois seuls {f(R['R0'], 3)}) ; F = {f(R['F'], 2)}, p = {float(f'{R['p']:.2g}'):g}")


def partie6():
    for s, (a, b) in (("estimation", (1, 192)), ("validation", (192, 228)), ("test", (228, 288))):
        k = slice(a, b)
        print(f"{s:<10} {DATES[a]} à {DATES[b - 1]} : {b - a:3d} mois, moyenne {f(pi[k].mean(), 3)}, écart-type {f(pi[k].std(ddof=1), 3)}, "
              f"mois touchés par le Ramadan {int((r[k] > 0).sum())}")


def partie7():
    V = autres()
    for j, nom in enumerate(("euro", "dollar", "billets", "M2", "taux interbancaire")):
        k = np.where(~np.isnan(V[:, j]))[0]; F, d, p = apport(V[:, j])
        print(f"{nom:<18s} : {len(k)} variations, dernière {DATES[k[-1]]}, écart-type {f(V[k, j].std(ddof=1), 3)} | trois retards, 2002-2017 : F(3, {d}) = {f(F, 2)}, p = {f(p, 4)}")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, len(PARTIES) + 1)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
