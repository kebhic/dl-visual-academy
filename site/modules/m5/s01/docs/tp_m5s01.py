# ============================================================================================
#  Module 5, séance 5.1 — Du rapport au tableau
#  Comment un texte devient-il des nombres ? Nettoyer, découper, compter ; la loi de Zipf ; des rapports qui se ressemblent
#  Parties 1 et 2 : textes inventés ; 3 à 7 : comptages RÉELS dans les 23 rapports annuels de la Banque d'Algérie (2002 à 2024)
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m5s01.py        toutes les parties ;   python tp_m5s01.py 5    une seule partie
# ============================================================================================
import collections
import csv
import math
import re
import sys
import numpy as np


def f(v, k=2):
    v = 0.0 if abs(v) < 0.5 * 10.0**-k else v; return f"{v:.{k}f}"


def lire(nom):
    return list(csv.DictReader(open(nom, encoding="utf-8")))


# Du texte aux mots : quatre règles, dans l'ordre. Un mot est une suite d'au moins deux lettres. \ufb01 et \ufb02 : les ligatures « fi » et « fl », un seul caractère.
LETTRES = "a-zà-öø-ÿœ"


def ligatures(t):
    return t.replace("\ufb01", "fi").replace("\ufb02", "fl")


def cesures(t):
    return re.sub(rf"([{LETTRES}])-\s*\n\s*([{LETTRES}])", r"\1\2", t)


def mots(t):
    return re.findall(rf"[{LETTRES}]{{2,}}", t)


# La matrice documents-termes : une ligne par document, une colonne par mot, le nombre d'occurrences dans chaque case.
def matrice(D):
    v = sorted({w for d in D for w in d}); return v, np.array([[d.count(w) for w in v] for d in D])


# Similarité de deux lignes : le cosinus de leur angle ; 1 = mêmes proportions, 0 = aucun mot commun.
def cosinus(X):
    S = X @ X.T; d = np.sqrt(np.diag(S)); return S / np.outer(d, d)


# Moindres carrés sur les logarithmes : pente et constante de ln y = c + b ln x.
def loglog(x, y):
    x, y = np.log(x), np.log(y); b = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean())**2); return b, y.mean() - b * x.mean()


# La matrice réelle, rangée par cases non nulles ; tot : fréquence de chaque mot dans tout le corpus ; W : mots par rapport.
M = lire("matrice_rapports.csv"); AN = np.arange(2002, 2025); VOC = list(dict.fromkeys(l["mot"] for l in M)); COL = {w: j for j, w in enumerate(VOC)}; X = np.zeros((23, len(VOC)))
for l in M:
    X[int(l["annee"]) - 2002, COL[l["mot"]]] = int(l["n"])
tot, W = X.sum(0), X.sum(1); RANG = sorted(range(len(VOC)), key=lambda j: (-tot[j], VOC[j]))


def partie1():
    def montre(nom, t):
        m = mots(t); print(f"{nom} : {len(m)} mots ; « inflation » : {m.count('inflation')} ; « alimentaires » : {m.count('alimentaires')}")
    t = open("texte_brut.txt", encoding="utf-8").read(); montre("texte brut           ", t); t = ligatures(t); montre("+ ligatures séparées ", t)
    t = cesures(t); montre("+ césures recollées  ", t); t = t.lower(); montre("+ minuscules         ", t); print(" | ".join(mots(t)))


def partie2():
    v, A = matrice([["inflation", "monte", "inflation", "prix"], ["pétrole", "prix", "baisse", "prix"], ["crédit", "prix", "inflation", "monte"]]); print("mots    : " + " ".join(v))
    for i in range(3):
        print(f"texte {i + 1} : " + " ".join(map(str, A[i])))
    S = cosinus(A); print(f"cosinus : textes 1 et 2 {f(S[0, 1], 3)} ; 1 et 3 {f(S[0, 2], 3)} ; 2 et 3 {f(S[1, 2], 3)}")
    print(f"Zipf, fréquences 100, 50, 25 aux rangs 1, 2, 4 : pente {f(loglog([1, 2, 4], [100, 50, 25])[0])}"); print(f"Heaps, 50 puis 65 mots différents quand le texte double : exposant {f(math.log(65 / 50) / math.log(2))}")


# La matrice réelle : sa taille, ses zéros, et ce que l'on perd en écartant les mots rares.
def partie3():
    print(f"23 rapports, {len(VOC)} mots différents, {W.sum():.0f} mots lus ; cases nulles : {f(100 * np.mean(X == 0), 1)} %")
    print(f"mots vus une seule fois : {np.sum(tot == 1)} ({f(100 * np.mean(tot == 1), 1)} % du vocabulaire, {f(100 * np.sum(tot == 1) / tot.sum())} % du texte)")
    for s in (2, 5, 20, 100):
        print(f"mots vus au moins {s} fois : {np.sum(tot >= s)} mots, {f(100 * tot[tot >= s].sum() / tot.sum(), 1)} % du texte")
    print(f"mots présents dans les 23 rapports : {np.sum((X > 0).sum(0) == 23)}")


# La loi de Zipf : la fréquence est à peu près inversement proportionnelle au rang.
def partie4():
    y = tot[RANG]
    for k in (1, 10, 100, 1000, 5000):
        print(f"rang {k} : « {VOC[RANG[k - 1]]} », {y[k - 1]:.0f} fois ; rang x fréquence = {k * y[k - 1]:.0f}")
    for a, b in ((1, 100), (100, 1000), (1000, 5000), (1, len(y))):
        r = np.arange(a, b + 1); print(f"rangs {a} à {b} : pente {f(loglog(r, y[a - 1:b])[0])}")
    for k in (10, 100, 1000):
        print(f"les {k} premiers mots : {f(100 * y[:k].sum() / y.sum(), 1)} % du texte")


# L'effet de chaque règle, mesuré sur les PDF ; puis les accents : que se passe-t-il si on les enlève tous ?
def partie5():
    for l in lire("effets_regles.csv"):
        print(f"{l['regle']} : {l['mots']} mots, {l['vocabulaire']} différents, « inflation » {l['inflation']}")
    T = str.maketrans("àâäáãåçéèêëíìîïñóòôöõúùûüýÿ", "aaaaaaceeeeiiiinooooouuuuyy"); n = collections.Counter(w.replace("œ", "oe").replace("æ", "ae").translate(T) for w in VOC)
    print(f"sans accents : {len(n)} mots différents ; {sum(v > 1 for v in n.values())} formes réunissent plusieurs mots"); g = lambda w: f"{w} {tot[COL[w]]:.0f}" if w in COL else f"{w} 0"
    for a, b in (("etat", "état"), ("evolution", "évolution"), ("systeme", "système"), ("ou", "où"), ("des", "dès"), ("marche", "marché")):
        print(f"{g(a)} ; {g(b)}")


# La loi de Heaps : le vocabulaire continue de grandir, de plus en plus lentement.
def partie6():
    n, v = np.array([[int(l["mots_lus"]), int(l["vocabulaire"])] for l in lire("croissance.csv")]).T; b, c = loglog(n, v)
    for k in (10000, 100000, 400000, 770000):
        print(f"{k} mots lus : {v[n == k][0]} mots différents ; loi de Heaps : {f(math.exp(c) * k**b, 0)}")
    print(f"exposant {f(b)} : doubler le texte multiplie le vocabulaire par {f(2**b)}"); m = n > 389643; print(f"seconde moitié seule : exposant {f(loglog(n[m], v[m])[0])}")


# Des rapports qui se ressemblent : cosinus sur les comptages bruts, puis sur les tf-idf (séance 5.2).
def partie7():
    A = cosinus(X); B = cosinus(X / W[:, None] * np.log(23 / (X > 0).sum(0))); v = np.diag(B, 1); h = np.triu_indices(23, 1)
    print(f"comptages bruts : de {f(A[h].min())} à {f(A[h].max())} ; tf-idf : de {f(B[h].min())} à {f(B[h].max())}"); print("tf-idf, année et année suivante : " + ", ".join(f"{a}-{str(a + 1)[2:]} {f(c)}" for a, c in zip(AN, v)))
    g = {"2002-2014": slice(0, 13), "2015-2018": slice(13, 17), "2019-2024": slice(17, 23)}; n = list(g)
    for i in range(3):
        for j in range(i, 3):
            S = B[g[n[i]], g[n[j]]]; print(f"{n[i]} et {n[j]} : similarité moyenne {f((S.sum() - len(S)) / (len(S)**2 - len(S)) if i == j else S.mean())}")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
