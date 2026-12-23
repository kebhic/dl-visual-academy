# Module 3, séance 3.2 — Une référence honnête : la saison et le Ramadan.
# TP en Python : NumPy et SciPy (lois de Student et de Fisher) ; sorties identiques au programme R (R de base).
#
#     python tp_m3s02.py        exécute les sept parties (quelques secondes)
#     python tp_m3s02.py 4      exécute seulement la partie 4
#
# Données RÉELLES : indice des prix à la consommation de la ville d'Alger (ONS, base 2001 = 100), janvier 2002 à
# décembre 2025, d'après les classeurs de la Banque d'Algérie (fichier ipc_alger_2002_2025.csv de la séance 3.1), et
# billets en circulation (base_mensuelle_2002_2025.csv). pi_t = 100 (I_t / I_{t-1} - 1), à partir de février 2002.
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


# Calendrier hégirien arithmétique (tabulaire) : 354 ou 355 jours, 11 années abondantes sur 30.
# Jour julien d'une date hégirienne ; 1948439,5 = 1er muharram de l'an 1.
def jj_hegire(an, mois, jour):
    return jour + math.ceil(29.5 * (mois - 1)) + (an - 1) * 354 + math.floor((3 + 11 * an) / 30) + 1948439.5 - 1


def date_jj(jj):                                        # jour julien -> date grégorienne
    return dt.date.fromordinal(int(jj - 1721424.5))


# Périodes grégoriennes d'un événement hégirien (mois m, jours j0 à j1), années 1421 à 1450 : premier jour, lendemain du dernier.
def periodes(m, j0, j1):
    return [(date_jj(jj_hegire(a, m, j0)), date_jj(jj_hegire(a, m, j1) + 1)) for a in range(1421, 1451)]


# Part des jours du mois (an, mois) qui tombent dans l'une des périodes P.
def part(an, mois, P):
    d0, d1 = dt.date(an, mois, 1), dt.date(an + mois // 12, mois % 12 + 1, 1)
    return sum(max(0, (min(d1, b) - max(d0, a)).days) for a, b in P) / (d1 - d0).days


RAMADAN = [(a, date_jj(jj_hegire(an, 10, 1))) for an, (a, _) in zip(range(1421, 1451), periodes(9, 1, 29))]
ADHA = periodes(12, 1, 10)                               # les dix premiers jours du mois du pèlerinage ; l'Aïd el-Adha est le 10


# La série réelle. t = 0 : janvier 2002 ; pi[0] n'est pas défini (nan) et n'est jamais utilisé.
lire = lambda nom: [l.split(",") for l in open(nom, encoding="utf-8").read().strip().split("\n")[1:]]
I = np.array([float(x[1]) for x in lire("ipc_alger_2002_2025.csv")]); N = len(I)
pi = np.r_[np.nan, 100 * (I[1:] / I[:-1] - 1)]
parts = lambda P: np.array([part(2002 + t // 12, t % 12 + 1, P) for t in range(-1, N)])    # de décembre 2001 à la fin
r, a = parts(RAMADAN), parts(ADHA)                        # r[t + 1] : part de Ramadan du mois t ; de même pour a
B = np.array([float(x[3]) if x[3] else np.nan for x in lire("base_mensuelle_2002_2025.csv")])      # B[0] : décembre 2001
v = 100 * (B[1:] / B[:-1] - 1)                            # variation des billets en circulation, mois t


def retard(x, k):
    return np.r_[np.full(k, np.nan), x[:-k]]


# Les variables ajoutées aux douze effets de mois et aux p retards de pi : une ligne par mois.
SANS = np.empty((N, 0))
RAM = np.column_stack([r[1:], r[:-1]])                   # r_t, r_{t-1}
EXTRA = {"sans Ramadan": SANS, "avec Ramadan": RAM, "+ Aïd el-Adha": np.column_stack([RAM, a[1:], a[:-1]]),
         "+ billets 1-3": np.column_stack([RAM] + [retard(v, k) for k in (1, 2, 3)]),
         "+ billets 13-15": np.column_stack([RAM] + [retard(v, k) for k in (13, 14, 15)])}


def rmse(e):
    return math.sqrt(np.mean(np.square(e)))


# Régresseurs du mois t : 12 indicatrices de mois, p retards de y, puis la ligne t des variables ajoutées X.
def regresseurs(y, X, p, t):
    return np.array(list(np.eye(12)[t % 12]) + [y[t - k] for k in range(1, p + 1)] + list(X[t]))


# MCO sur l'estimation (mois debut ... NE - 1, lignes complètes seulement).
def mco(X, p, debut=1, fin=192):
    L = np.array([regresseurs(pi, X, p, t) for t in range(max(debut, p), fin)]); Y = pi[max(debut, p):fin]
    k = ~np.isnan(L).any(axis=1); L, Y = L[k], Y[k]
    b = np.linalg.solve(L.T @ L, L.T @ Y); e = Y - L @ b; ddl = len(Y) - L.shape[1]
    se = np.sqrt(np.diag(e @ e / ddl * np.linalg.inv(L.T @ L)))
    return {"b": b, "se": se, "scr": e @ e, "ddl": ddl, "n": len(Y)}


# Test F : les variables que le modèle libre l ajoute au modèle contraint c sont-elles nulles ? (mêmes observations)
def test_F(c, l):
    q = c["ddl"] - l["ddl"]; F = ((c["scr"] - l["scr"]) / q) / (l["scr"] / l["ddl"])
    return F, q, l["ddl"], stats.f.sf(F, q, l["ddl"])


# Prévision itérée à h pas depuis l'origine o (mois 0 ... o - 1 connus) ; le calendrier des mois prévus est connu.
def prevoir(b, X, p, o, h):
    y = np.r_[pi[:o], np.zeros(h)]
    for t in range(o, o + h):
        y[t] = regresseurs(y, X, p, t) @ b
    return y[-1]


# Test de Diebold et Mariano (1995), correction de Harvey, Leybourne et Newbold (1997) ;
# poids de Bartlett (Newey et West, 1987) si la variance à poids rectangulaires n'est pas positive.
def diebold_mariano(e1, e2, h):
    d = e1 ** 2 - e2 ** 2; n = len(d); db = d.mean()
    g = [np.sum((d[k:] - db) * (d[:n - k] - db)) / n for k in range(h)]
    V = g[0] + 2 * sum(g[1:])
    if V <= 0:
        V = g[0] + 2 * sum((1 - k / h) * g[k] for k in range(1, h))
    s = db / math.sqrt(V / n) * math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return s, 2 * stats.t.sf(abs(s), n - 1)


# Le découpage de la séance 3.1 : estimation 2002-2017, validation 2018-2020 (36 mois), test 2021-2025 (60 mois) ; les
# paramètres restent fixés sur l'estimation. Erreurs réalisé - prévu à l'horizon h, pour les mois prévus de deb à fin - 1.
NE, NV = 192, 228


def erreurs(X, p, h, deb=NV, fin=N):
    b = mco(X, p)["b"]
    return np.array([pi[o + h - 1] - prevoir(b, X, p, o, h) for o in range(deb, fin - h + 1)])


def erreurs_naif(k, h):                                   # k = 1 : dernier mois connu ; k = 12 : même mois, un an avant
    return np.array([pi[o + h - 1] - pi[o - 1 if k == 1 else o + h - 13] for o in range(NV, N - h + 1)])


def choisir(X):                                           # ordre p = 0 ... 3 choisi sur la validation, à un mois
    w = [rmse(erreurs(X, p, 1, NE, NV)) for p in range(4)]
    return int(np.argmin(w)), w


P = choisir(RAM)[0]                                       # ordre de la référence


def partie1():
    for k in (2, 15, 24):
        d, fin = RAMADAN[k]; e = ADHA[k]
        print(f"Ramadan : du {d} au {fin - dt.timedelta(days=1)} | Aïd el-Adha : {e[1] - dt.timedelta(days=1)}")
    print("dérive annuelle (jours) :", f(365.2425 - 354.3667, 2))
    montrer("part de Ramadan, janvier à décembre 2024", r[265:277])
    print("mois touchés par le Ramadan, 2002-2025 :", int((r[1:] > 0).sum()), "sur", N)
    t = np.arange(N)
    for nom, d, e in (("estimation", 1, NE), ("validation", NE, NV), ("test", NV, N)):
        print(f"mois de Ramadan par mois civil, {nom} :", " ".join(str(int((r[1:][d:e] > 0)[t[d:e] % 12 == m].sum())) for m in range(12)))


def partie2():
    p, w = choisir(SANS)
    montrer("AR saisonnier, RMSE de validation, p = 0 ... 3", w); print("ordre retenu : p =", p)
    m = mco(SANS, p); print("observations :", m["n"], "| degrés de liberté :", m["ddl"])
    montrer("12 effets de mois", m["b"][:12], 3); montrer("retards", m["b"][12:], 3); montrer("écarts-types", m["se"][12:], 3)


def partie3():
    p, w = choisir(RAM)
    montrer("AR saisonnier + Ramadan, RMSE de validation, p = 0 ... 3", w); print("ordre retenu : p =", p)
    c, m = mco(SANS, p), mco(RAM, p)
    montrer("12 effets de mois", m["b"][:12], 3); montrer("retards 1, 2 ; r_t, r_{t-1}", m["b"][12:], 3)
    montrer("écarts-types", m["se"][12:], 3); montrer("statistiques t", m["b"][12:] / m["se"][12:], 2)
    F, q, ddl, pv = test_F(c, m)
    print(f"SCR sans et avec Ramadan : {f(c['scr'], 3)} {f(m['scr'], 3)} | F({q}, {ddl}) = {f(F, 2)}, p = {f(pv)}")


def partie4():
    d = 16                                                # même échantillon pour tous : depuis le mois 16 (mai 2003)
    base = mco(RAM, P, d); ad = mco(EXTRA["+ Aïd el-Adha"], P, d)
    montrer("a_t, a_{t-1} : coefficients", ad["b"][-2:], 3); montrer("écarts-types", ad["se"][-2:], 3)
    print("Aïd el-Adha : F({1}, {2}) = {0}, p = {3}".format(*(lambda x: (f(x[0], 2), x[1], x[2], f(x[3])))(test_F(base, ad))))
    for nom in ("+ billets 1-3", "+ billets 13-15"):
        X = EXTRA[nom]; Y = np.column_stack([EXTRA["+ Aïd el-Adha"], X[:, 2:]])
        F1, F2 = test_F(base, mco(X, P, d)), test_F(ad, mco(Y, P, d))
        print(f"{nom} : sans l'Aïd F = {f(F1[0], 2)}, p = {f(F1[3])} | avec l'Aïd F = {f(F2[0], 2)}, p = {f(F2[3])}")
    for nom, X in EXTRA.items():
        print(f"validation, p = {P}, {nom:<16s}:", " ".join(f(rmse(erreurs(X, P, h, NE, NV))) for h in (1, 3, 12)))


def partie5():
    b0, b1 = mco(SANS, P)["b"], mco(RAM, P)["b"]; o = 266    # mars 2024 (t = 266), prévu depuis février
    montrer("janvier, février, mars 2024", pi[o - 2:o + 1]); montrer("r février, r mars", r[o:o + 2])
    montrer("mars 2024 prévu, sans puis avec Ramadan", [prevoir(b0, SANS, P, o, 1), prevoir(b1, RAM, P, o, 1)])
    for nom, e in (("naïf", lambda h: erreurs_naif(1, h)), ("naïf saisonnier", lambda h: erreurs_naif(12, h)),
                   ("AR saisonnier", lambda h: erreurs(SANS, P, h)), ("AR saisonnier + Ramadan", lambda h: erreurs(RAM, P, h))):
        print(f"{nom:<24s} RMSE à 1, 3, 12 mois :", " ".join(f(rmse(e(h))) for h in (1, 3, 12)), "| erreur moyenne à 1 mois :", f(e(1).mean()))
    print("réalisé moyen, test :", f(pi[NV:].mean()), "| estimation :", f(pi[1:NE].mean()))


def partie6():
    for h in (1, 3, 12):
        e0, e1 = erreurs(SANS, P, h), erreurs(RAM, P, h); ram = r[np.arange(NV, N - h + 1) + h] > 0
        print(f"h = {h} : {len(e0)} prévisions dont {int(ram.sum())} mois de Ramadan")
        montrer("  RMSE sans Ramadan : mois de Ramadan, autres", [rmse(e0[ram]), rmse(e0[~ram])])
        montrer("  RMSE avec Ramadan : mois de Ramadan, autres", [rmse(e1[ram]), rmse(e1[~ram])])
        for nom, e in (("AR saisonnier", e0), ("naïf", erreurs_naif(1, h)), ("naïf saisonnier", erreurs_naif(12, h))):
            s, pv = diebold_mariano(e1, e, h); print(f"  Diebold-Mariano contre {nom} : {f(s, 3)}, p = {f(pv)}")


def partie7():
    e = erreurs(RAM, P, 1)
    for k in range(5):
        montrer(f"{2021 + k} : RMSE à 1 mois, erreur moyenne", [rmse(e[12 * k:12 * k + 12]), e[12 * k:12 * k + 12].mean()], 3)
    for nom in ("+ Aïd el-Adha", "+ billets 1-3", "+ billets 13-15"):         # refusés par la validation : à tort ?
        print(f"test, {nom:<16s}:", " ".join(f(rmse(erreurs(EXTRA[nom], P, h))) for h in (1, 3, 12)))


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, len(PARTIES) + 1)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
