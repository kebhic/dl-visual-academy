# ============================================================================================
#  Module 5, séance 5.2 — Compter pour mesurer
#  De quoi la Banque d'Algérie parle-t-elle, et quand ? Un indice d'attention à l'inflation, et sa comparaison prudente avec l'IPC
#  Partie 1 : textes inventés ; 2 à 7 : comptages RÉELS (rapports annuels et notes de la Banque d'Algérie), IPC d'Alger (ONS) ; tirages simulés en 3 et 6
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy et SciPy
#  python tp_m5s02.py        toutes les parties ;   python tp_m5s02.py 5    une seule partie
# ============================================================================================
import collections
import csv
import math
import sys
import numpy as np
from scipy.special import ndtri


def f(v, k=2):
    v = 0.0 if abs(v) < 0.5 * 10.0**-k else v; return f"{v:.{k}f}"


def lire(nom):
    return list(csv.DictReader(open(nom, encoding="utf-8")))


# Générateur de Park et Miller : x <- 16807 x mod (2^31 - 1) ; dix valeurs jetées. Uniformes, puis lois par inversion.
def uniformes(graine, n):
    x, u = graine, np.empty(n + 10)
    for i in range(n + 10):
        x = x * 16807 % 2147483647; u[i] = x / 2147483647
    return u[10:]


# Les comptages. B : un bloc de 500 mots par ligne, avec le nombre de mots de cinq thèmes. W : nombre de mots par rapport. taux : pour 1 000 mots.
THEMES = ("inflation", "petrole", "change", "credit", "reserves"); AN = np.arange(2002, 2025)
B = {k: np.array([int(l[k]) for l in lire("blocs_rapports.csv")]) for k in ("document", "bloc", "mots") + THEMES}
W = np.array([B["mots"][B["document"] == a].sum() for a in AN]); taux = {t: np.array([1000 * B[t][B["document"] == a].sum() for a in AN]) / W for t in THEMES}

# L'inflation d'Alger : moyenne annuelle de l'IPC (base 2001 = 100, donc 2002 se compare à 100).
I = np.array([float(l["indice"]) for l in lire("ipc_alger_2002_2026.csv")]); m = I[:276].reshape(23, 12).mean(1); infl = 100 * (m / np.r_[100, m[:-1]] - 1)


# Corrélation ; série sans sa tendance linéaire ; quantile par rang.
def r_(a, b):
    a, b = a - np.mean(a), b - np.mean(b); return np.sum(a * b) / math.sqrt(np.sum(a**2) * np.sum(b**2))


def sans_tendance(v):
    t = np.arange(len(v)) - (len(v) - 1) / 2; return v - v.mean() - t * np.sum(t * v) / np.sum(t**2)


def quantile_rang(x, p):
    return np.sort(x)[math.ceil(p * len(x) - 1e-9) - 1]


# tf-idf : part du mot dans le document, fois le logarithme de (nombre de documents / nombre de documents qui contiennent le mot).
def tfidf(n, total, df, D):
    return n / total * math.log(D / df)


def partie1():
    D = [("inflation", "monte", "inflation", "prix"), ("pétrole", "prix", "baisse", "prix"), ("crédit", "prix", "inflation", "monte")]
    for w in ("inflation", "prix", "pétrole"):
        n = [d.count(w) for d in D]; df = sum(k > 0 for k in n)
        print(f"{w} : occurrences {' '.join(map(str, n))} ; idf = ln(3/{df}) = {f(math.log(3 / df), 3)} ; tf-idf {' '.join(f(tfidf(k, 4, df, 3), 3) for k in n)}")
    print(f"corrélation de (2, 3, 4) et (4, 3, 8) : {f(r_(np.array([2, 3, 4]), np.array([4, 3, 8])), 3)}")


# L'indice d'attention : occurrences de « inflation » pour 1 000 mots.
def partie2():
    n = [B["inflation"][B["document"] == a].sum() for a in AN]
    for i, a in enumerate(AN):
        print(f"{a} : {W[i]} mots, {n[i]} fois « inflation », {f(taux['inflation'][i])} pour 1 000 ; inflation {f(infl[i], 1)} %")
    print(f"en tout : {W.sum()} mots, {sum(n)} fois « inflation »")


# L'incertitude d'un comptage : Poisson suppose des mots indépendants ; le tirage de blocs entiers respecte leur regroupement.
def partie3(R=2000):
    u = uniformes(5201, R * len(B["mots"])); k = 0
    for a in AN:
        s = B["document"] == a; x, w = B["inflation"][s], B["mots"][s]; q = len(x); J = np.floor(u[k:k + R * q] * q).astype(int).reshape(R, q); k += R * q
        if a in (2003, 2012, 2020, 2022):
            t = 1000 * x[J].sum(1) / w[J].sum(1); n, w = x.sum(), w.sum()
            print(f"{a} : taux {f(1000 * n / w)} ; 95 % selon Poisson {f(1000 * (n - 1.96 * math.sqrt(n)) / w)} à {f(1000 * (n + 1.96 * math.sqrt(n)) / w)} ; par blocs {f(quantile_rang(t, 0.025))} à {f(quantile_rang(t, 0.975))} ; variance / moyenne par bloc {f(x.var(ddof=1) / x.mean(), 1)} ; blocs sans le mot {f(100 * np.mean(x == 0), 0)} %")


# Les mots propres à une année : les plus grands tf-idf parmi les mots vus au moins 20 fois dans le corpus.
def partie4():
    M = [(l["mot"], int(l["annee"]), int(l["n"])) for l in lire("mots_rapports.csv")]; df = collections.Counter(w for w, _, _ in M); s = collections.Counter()
    print(f"{len(df)} mots retenus, dont {sum(v == 23 for v in df.values())} présents dans les 23 rapports")
    for a in (2004, 2009, 2014, 2017, 2020, 2021, 2022, 2024):
        x = sorted((-round(tfidf(n, W[a - 2002], df[w], 23), 9), w, n) for w, b, n in M if b == a)[:7]; print(f"{a} : " + ", ".join(f"{w} ({n})" for _, w, n in x))
    for w, _, n in M:
        s[w] += n
    print("les plus fréquents : " + ", ".join(f"{w} ({n})" for w, n in sorted(s.items(), key=lambda c: (-c[1], c[0]))[:8]))


def partie5():
    for k in THEMES:
        a, b = taux[k][:7].mean(), taux[k][16:].mean(); print(f"{k:<9} : 2002-2008 {f(a)} ; 2018-2024 {f(b)} ; rapport {f(b / a)} ; corrélation avec le temps {f(r_(taux[k], AN))}")
    print(f"mots par rapport : 2002-2008 {f(W[:7].mean(), 0)} ; 2009-2014 {f(W[7:13].mean(), 0)} ; 2015-2024 {f(W[13:].mean(), 0)}")


# Comparer deux séries courtes. Simulation : deux séries SANS lien, 23 points ; combien de fois |r| atteint-il la valeur observée ?
def partie6(R=4000):
    x, y = taux["inflation"], infl; r = r_(x, y); a = (r_(x[1:], x[:-1]), r_(y[1:], y[:-1]))
    print(f"niveaux : r = {f(r)} ; sans tendance : {f(r_(sans_tendance(x), sans_tendance(y)))} ; variations annuelles : {f(r_(np.diff(x), np.diff(y)))}")
    print(f"attention de l'année t et inflation de t-1 : {f(r_(x[1:], y[:-1]))} ; de t+1 : {f(r_(x[:-1], y[1:]))} ; autocorrélations {f(a[0])} et {f(a[1])}")
    Z = ndtri(uniformes(5202, 2 * 23 * R)).reshape(2, R, 23)
    for p in ((0, 0), a, (1, 1)):
        S = Z.copy()
        for j in range(2):
            if p[j] < 1:
                S[j, :, 0] = Z[j, :, 0] / math.sqrt(1 - p[j]**2)
            for t in range(1, 23):
                S[j, :, t] = p[j] * S[j, :, t - 1] + Z[j, :, t]
        X, Y = S - S.mean(2, keepdims=True); s = np.abs((X * Y).sum(1) / np.sqrt((X**2).sum(1) * (Y**2).sum(1)))
        print(f"deux séries sans lien, autocorrélations {f(p[0])} et {f(p[1])} : |r| dépasse {f(abs(r))} dans {f(100 * np.mean(s >= abs(r)), 1)} % des cas ; seuil à 5 % : {f(quantile_rang(s, 0.95))}")


# Un second corpus : les notes de conjoncture, comparées à l'inflation sur 12 mois au dernier mois couvert.
def partie7():
    N = lire("blocs_notes.csv"); d = sorted({l["document"] for l in N}); w = np.array([sum(int(l["mots"]) for l in N if l["document"] == q) for q in d]); x = 1000 * np.array([sum(int(l["inflation"]) for l in N if l["document"] == q) for q in d]) / w
    t = np.array([12 * (int(q[:4]) - 2002) + int(q[5:]) - 1 for q in d]); y = 100 * (I[t] / I[t - 12] - 1); g = np.argsort(-x, kind="stable")[:3]
    print(f"{len(d)} périodes, {w.sum()} mots ; r = {f(r_(x, y))} ; sans tendance (rang de la note) : {f(r_(sans_tendance(x), sans_tendance(y)))}")
    print("les plus forts : " + ", ".join(f"{d[i]} ({f(x[i], 1)} pour 1 000 ; inflation {f(y[i], 1)} %)" for i in g))
    for q in ("03", "06", "09", "12"):
        s = np.array([c[5:] == q for c in d]); print(f"notes arrêtées en {q} : {s.sum()} ; taux moyen {f(x[s].mean())}")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
