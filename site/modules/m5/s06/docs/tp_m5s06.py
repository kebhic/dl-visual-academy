# ============================================================================================
#  Module 5, séance 5.6 — Le texte apprend-il quelque chose ?
#  Le ton des rapports de la Banque d'Algérie aide-t-il à prévoir l'inflation d'Alger, le jour où le rapport est disponible ?
#  Partie 1 : nombres inventés ; 2 à 6 : données RÉELLES (Banque d'Algérie, ONS ; ton appris sur des étiquettes d'une IA) ; 7 : SIMULATION
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy et SciPy
#  python tp_m5s06.py        toutes les parties ;   python tp_m5s06.py 4    une seule partie
# ============================================================================================
import csv
import math
import sys
import numpy as np
from scipy.stats import t as student


def f(v, k=2):
    v = 0.0 if abs(v) < 0.5 * 10.0**-k else v
    return f"{v:.{k}f}"


def suite(v, k):
    return ", ".join(f(x, k) for x in v)


def lire(nom):
    with open(nom, encoding="utf-8") as h:
        return list(csv.DictReader(h))


# Générateur de Park et Miller : x <- 16807 x mod (2^31 - 1) ; dix valeurs jetées. Uniformes.
def uniformes(graine, n):
    x, u = graine, np.empty(n + 10)
    for i in range(n + 10):
        x = x * 16807 % 2147483647
        u[i] = x / 2147483647
    return u[10:]


# Les données : l'indice des prix d'Alger (mois 1 = janvier 2002) ; une ligne par rapport, avec sa date, son ton, son attention.
I = np.array([float(l["indice"]) for l in lire("ipc_alger_2002_2026.csv")])
D = lire("mesures.csv")
AN = np.array([int(l["annee"]) for l in D])
TON, ATTENTION = (np.array([float(l[c]) for l in D]) for c in ("ton", "attention"))


def mois(s):
    return (int(s[:4]) - 2002) * 12 + int(s[5:7])


def date(m):
    return f"{2002 + (m - 1) // 12}-{(m - 1) % 12 + 1:02d}"


def annuelle(m):
    return 100 * (I[m - 1] / I[m - 13] - 1)


# À la date T (couverture + délai) : x, l'inflation connue (mois T - 1) ; y, sa variation douze mois plus tard.
def couples(delai):
    T = np.array([mois(l["couverture"]) + delai for l in D])
    i = np.where((T - 13 >= 1) & (T + 11 <= len(I)))[0]
    x = annuelle(T[i] - 1)
    return {"rapport": AN[i], "T": T[i], "x": x, "y": annuelle(T[i] + 11) - x, "ton": TON[i], "attention": ATTENTION[i]}


# Moindres carrés, et prévisions pas à pas : à chaque date, seulement les couples dont la cible est déjà connue (huit au moins).
def mco(A, y):
    return np.linalg.solve(A.T @ A, A.T @ y)


def colonnes(*v):
    return np.column_stack([np.ones(len(v[0])), *v])


def pas_a_pas(A, y, connu):
    e = []
    for k in range(len(y)):
        c = connu(k)
        if len(c) >= 8:
            e.append(y[k] - A[k] @ mco(A[c], y[c]))
    return np.array(e)


def rmse(e):
    return math.sqrt(np.mean(np.square(e)))


def erreurs(d):
    connu = lambda k: np.where(d["T"] + 11 <= d["T"][k] - 1)[0]
    garde = [len(connu(k)) >= 8 for k in range(len(d["y"]))]
    e = {"rien": d["y"][garde], "retour": pas_a_pas(colonnes(d["x"]), d["y"], connu)}
    return e | {m: pas_a_pas(colonnes(d["x"], d[m]), d["y"], connu) for m in ("ton", "attention")}


# Test par changement de signes : si deux modèles se valent, chaque différence pouvait aussi bien avoir l'autre signe. Tous les cas.
def signes(d):
    s = np.zeros(1)
    for v in d:
        s = np.r_[s - v, s + v]
    return np.mean(np.abs(s) >= abs(np.sum(d)) - 1e-9)


# Corrélation, et corrélation partielle : on retire d'abord à chacune ce que x explique.
def cor(a, b):
    return np.corrcoef(a, b)[0, 1]


def reste(v, x):
    return v - colonnes(x) @ mco(colonnes(x), v)


def partielle(a, y, x):
    return cor(reste(a, x), reste(y, x))


# Fréquences des mots ; corrélation de chaque mot avec y.
FR = lire("frequences.csv")
MOTS = [l["mot"] for l in FR]
FREQ = np.array([[float(l[f"r{a}"]) for a in AN] for l in FR])


def centrer(F):
    F = F - F.mean(1, keepdims=True)
    return F / np.sqrt(np.sum(F**2, 1, keepdims=True))


def correlations(F, y):
    y = y - y.mean()
    return centrer(F) @ (y / math.sqrt(np.sum(y**2)))


def partie1():
    y, a, b = np.array([2, -1, 3, 0]), np.array([1, -2, 1, 1]), np.array([0, 1, 0, -2])
    for nom, p in (("A", a), ("B", b)):
        print(f"erreurs {nom} : {suite(y - p, 0)} ; RMSE {f(rmse(y - p), 3)}")
    d = (y - b)**2 - (y - a)**2
    print(f"différences des carrés, B - A : {suite(d, 0)} ; somme {f(d.sum(), 0)} ; p = {f(signes(d), 3)} ({f(16 * signes(d), 0)} cas sur 16)")


def partie2():
    print("délai entre la couverture et le fichier : " + ", ".join(f"{mois(l['fichier']) - mois(l['couverture'])} mois (rapport {l['annee']})" for l in D if l["fichier"]))
    r = np.array([mois(l["couverture"]) for l in D]) - (AN - 2002) * 12 - 12
    print(f"la couverture est datée de {r.min()} à {r.max()} mois après la fin de l'année du rapport ; médiane {f(np.median(r), 0)}")
    d = couples(3)
    for a, T, x, y, t in zip(*(d[c] for c in ("rapport", "T", "x", "y", "ton"))):
        print(f"rapport {a} : disponible en {date(T)} ; inflation connue {f(x, 1)} ; variation ensuite {f(y, 1)} ; ton {f(t, 0)}")


# Le piège : « prévoir » la variation de l'inflation de l'année t avec le rapport sur l'année t, paru après.
def partie3():
    m = I[:276].reshape(23, 12).mean(1)
    inf = 100 * (m[1:] / m[:-1] - 1)
    y, x, t = np.diff(inf), inf[:-1], TON[2:]
    u, v = pas_a_pas(colonnes(x), y, np.arange), pas_a_pas(colonnes(x, t), y, np.arange)
    a, b, c = rmse(y[8:]), rmse(u), rmse(v)
    print(f"dates ignorées, {len(y) - 8} années : rien ne change {f(a)} ; retour {f(b)} ; retour et ton {f(c)} ; rapport {f(c / b, 3)}, p = {f(signes(v**2 - u**2), 3)}")
    print(f"corrélation du ton avec la variation de la même année : {f(cor(t, y))}")


def partie4():
    for delai in (3, 0, 6):
        e = erreurs(couples(delai))
        r = {k: rmse(v) for k, v in e.items()}
        print(f"délai {delai} mois, {len(e['ton'])} prévisions : rien ne change {f(r['rien'])} ; retour {f(r['retour'])} ; retour et ton {f(r['ton'])} ; retour et attention {f(r['attention'])}")
        a, b = (f"{m} contre retour : rapport {f(r[m] / r['retour'], 3)}, p = {f(signes(e[m]**2 - e['retour']**2), 3)}" for m in ("ton", "attention"))
        print(f"   {a} ; {b}")
    e = erreurs(couples(3))
    print(f"retour contre rien ne change, délai 3 : p = {f(signes(e['retour']**2 - e['rien']**2), 3)}")
    print(f"le ton améliore la prévision {np.sum(np.abs(e['ton']) < np.abs(e['retour']))} fois sur {len(e['ton'])}")


# Tous les rapports à la fois : le ton est-il lié à la suite, à inflation connue donnée ? Permutations du ton.
def partie5(R=4000):
    d = couples(3)
    x, y, n = d["x"], d["y"], len(d["y"])
    b = mco(colonnes(x), y)
    print(f"{n} rapports ; y = {f(b[0])} + ({f(b[1])}) x ; corrélation de x et y : {f(cor(x, y))}")
    u = uniformes(5601, 2 * n * R).reshape(2 * R, n)
    for nom, v in (("ton", u[:R]), ("attention", u[R:])):
        z = d[nom]
        r = partielle(z, y, x)
        p = np.array([partielle(z[np.argsort(w)], y, x) for w in v])
        bas, haut = np.tanh(math.atanh(r) + np.array([-1, 1]) * 1.959964 / math.sqrt(n - 4))
        print(f"{nom} : corrélation avec la suite {f(cor(z, y))} ; à inflation donnée {f(r)} [{f(bas)} ; {f(haut)}] ; p = {f(np.mean(np.abs(p) >= abs(r) - 1e-9))}")


# La chasse aux mots : le mot le mieux corrélé, parmi des centaines ; puis la même chasse sur des cibles mélangées.
def partie6(R=2000):
    y = couples(3)["y"]
    r = correlations(FREQ, y)
    o = sorted(range(len(MOTS)), key=lambda k: (-round(abs(r[k]), 9), MOTS[k]))
    print(f"{len(MOTS)} mots ; les mieux corrélés avec la suite : " + ", ".join(f"{MOTS[k]} ({f(r[k])})" for k in o[:6]))
    m = np.sort([np.abs(correlations(FREQ, y[np.argsort(w)])).max() for w in uniformes(5602, 23 * R).reshape(R, 23)])
    print(f"cibles mélangées : le meilleur mot a une corrélation de {f(m[R // 2 - 1])} en médiane, {f(m[R * 95 // 100 - 1])} au seuil de 5 % ; aussi forte que la vraie dans {f(100 * np.mean(m >= np.abs(r).max() - 1e-9), 0)} % des cas")
    a, b = correlations(FREQ[:, :12], y[:12]), correlations(FREQ[:, 12:], y[12:])
    for k in sorted(range(len(MOTS)), key=lambda k: (-round(abs(a[k]), 9), MOTS[k]))[:6]:
        print(f"choisi sur 2002-2013 : {MOTS[k]} {f(a[k])} ; sur 2014-2024 : {f(b[k])}")


# Et si le texte aidait vraiment ? Combien de fois le verrait-on, avec n rapports ? r : corrélation partielle vraie.
def partie7(R=2000):
    for r in (0, 0.2, 0.4, 0.6):
        s = []
        for n in (23, 50, 100):
            u = uniformes(5603, 2 * n * R).reshape(R, n, 2)
            a, b = np.sqrt(-2 * np.log(u[..., 0])), 2 * np.pi * u[..., 1]
            z, w = a * np.cos(b), r * a * np.cos(b) + math.sqrt(1 - r**2) * a * np.sin(b)
            z, w = z - z.mean(1, keepdims=True), w - w.mean(1, keepdims=True)
            c = np.sum(z * w, 1) / np.sqrt(np.sum(z**2, 1) * np.sum(w**2, 1))
            s.append(f"détectée {f(100 * np.mean(np.abs(c) * np.sqrt((n - 2) / (1 - c**2)) > student.ppf(0.975, n - 2)), 0)} % du temps avec {n} rapports")
        print(f"vraie corrélation {f(r, 1)} : " + " ; ".join(s))


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
