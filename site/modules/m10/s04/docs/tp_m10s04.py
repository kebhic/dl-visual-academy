# ============================================================================================
#  Module 10, séance 10.4 — Combien coûte une erreur ?
#  Une prévision pour décider : coûts inégaux, règle de la part, 197 essais avec les prix d'Alger, puis un an et le dollar
#  Partie 1 : nombres inventés ; 2 : tirages au hasard ; 3 à 7 : prix d'Alger et cours du dollar RÉELS, coûts INVENTÉS
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m10s04.py        toutes les parties (quelques secondes) ;   python tp_m10s04.py 4    une seule partie
# ============================================================================================
import csv
import sys
import numpy as np


def f(v, k=2):
    v = 0.0 if abs(v) < 0.5 * 10.0**-k else v
    return f"{v:.{k}f}"


def ligne(v, k=2):
    return " ".join(f(a, k) for a in v)


# Générateur de Park et Miller, puis nombres « normaux » par Box et Muller (deux nombres par paire).
def uniformes(graine, n):
    x, u = graine, [0.0] * (n + 10)
    for i in range(n + 10):
        x = x * 16807 % 2147483647
        u[i] = x / 2147483647
    return np.array(u[10:])


def normales(u):
    r, a = np.sqrt(-2 * np.log(u[0::2])), 2 * np.pi * u[1::2]
    return np.column_stack([r * np.cos(a), r * np.sin(a)]).ravel()


# Le coût d'une décision q quand le résultat est y : « manque » par point qui manque, « trop » par point de trop.
def cout(y, q, manque, trop):
    return np.where(y > q, manque * (y - q), trop * (q - y))


# La règle : la plus petite valeur qui couvre au moins la part manque / (manque + trop) des cas.
def regle(v, manque, trop):
    v = np.sort(v)
    return v[int(np.ceil(len(v) * manque / (manque + trop) - 1e-9)) - 1]


# Les prix de la consommation à Alger et le cours du dollar, en fin de mois.
def lire(fichier, colonne):
    L = [(l["date"], float(l[colonne])) for l in csv.DictReader(open(fichier, encoding="utf-8")) if l[colonne]]
    return [d for d, _ in L], np.array([v for _, v in L])


DATES, PRIX = lire("ipc_alger_2002_2026.csv", "indice")
JOURS, DOLLAR = lire("monnaie_change_2001_2026.csv", "usd")


# Au mois o : le centre = moyenne des hausses passées sur h mois (des mêmes mois de l'année, si saison) ; seulement ce que l'on sait au mois o.
def centres(p, h, saison=True):
    n = len(p)
    H = np.array([100 * (p[o + h] / p[o] - 1) if o + h < n else np.nan for o in range(n)])
    C = np.full(n, np.nan)
    for o in range(n):
        s = [s for s in range(max(0, o - h + 1)) if not saison or (o - s) % 12 == 0]
        if len(s) >= (3 if saison else 24):
            C[o] = np.mean(H[s])
    return H, C


# Les surprises (hausse - centre) connues au mois o.
def surprises(H, C, h, o):
    e = (H - C)[:max(0, o - h + 1)]
    return e[~np.isnan(e)]


# L'essai : à chaque mois, donner le centre, ou le centre corrigé par la règle ; puis comparer à la vraie hausse. Au moins 60 surprises connues.
def essai(p, h, manque, trop, saison=True):
    H, C = centres(p, h, saison)
    o = [o for o in range(len(p) - h) if len(surprises(H, C, h, o)) >= 60]
    q = np.array([C[i] + regle(surprises(H, C, h, i), manque, trop) for i in o])
    return np.array(o), H[o], C[o], q


# Une moyenne et son erreur type, quand les périodes se chevauchent (Newey et West, m retards).
def erreur_type(d, m):
    n, x = len(d), d - d.mean()
    v = np.sum(x * x) + 2 * sum((1 - k / (m + 1)) * np.sum(x[k:] * x[:-k]) for k in range(1, m + 1))
    return np.sqrt(v) / n


def bilan(nom, y, c, q, manque, trop, h):
    a, b = cout(y, c, manque, trop), cout(y, q, manque, trop)
    d = a - b
    print(f"{nom} : {len(y)} essais ; coût {f(a.mean())} avec le centre, {f(b.mean())} avec la règle ; gain {f(100 * d.mean() / a.mean(), 0)} % ; gain / erreur type {f(d.mean() / erreur_type(d, 2 * h), 1)} ; couvert {f(100 * np.mean(y <= q), 0)} % (visé {f(100 * manque / (manque + trop), 0)} %)")


# À la main : cinq hausses possibles, une chance sur cinq chacune ; il manque un point : 3 ; un point de trop : 1.
def partie1():
    y = np.arange(5)
    for q in range(5):
        c = cout(y, q, 3, 1)
        print(f"budget prévu pour {q} % : coûts {ligne(c, 0)} ; moyenne {f(c.mean(), 1)}")
    print(f"la règle : 3 / (3 + 1) = 75 % des cas, soit la 4e valeur sur 5 : {f(regle(y, 3, 1), 0)} %")


# 10 001 tirages d'une loi penchée à droite : quel nombre coûte le moins, selon la façon de compter l'erreur ?
def partie2():
    y = np.exp(normales(uniformes(1040, 10002))[:10001])
    G = np.arange(501) / 100
    for nom, c, v in (("erreur au carré", lambda q: (y - q) ** 2, y.mean()), ("erreur simple", lambda q: np.abs(y - q), regle(y, 1, 1)), ("3 pour 1", lambda q: cout(y, q, 3, 1), regle(y, 3, 1)), ("1 pour 3", lambda q: cout(y, q, 1, 3), regle(y, 1, 3))):
        print(f"{nom} : meilleur nombre {f(G[np.argmin([np.mean(c(q)) for q in G])])} ; calcul direct {f(v)}")


# Aujourd'hui, octobre 2026 : quelle hausse des prix prévoir pour les trois mois qui viennent ?
def partie3():
    H, C = centres(PRIX, 3)
    o = len(PRIX) - 1
    e = surprises(H, C, 3, o)
    print(f"{DATES[o]} : hausse moyenne sur trois mois, aux mêmes mois : {f(C[o])} % ; {len(e)} surprises connues, moyenne {f(e.mean())}, écart type {f(e.std())}")
    for m, t in ((1, 3), (1, 1), (3, 1), (9, 1)):
        print(f"manque {m}, trop {t} : part {f(100 * m / (m + t), 0)} % ; correction {f(regle(e, m, t))} ; nombre à donner {f(C[o] + regle(e, m, t))} %")


# L'essai avec le passé : trois mois à l'avance, sans jamais regarder l'avenir.
def partie4():
    for m, t in ((1, 1), (3, 1), (5, 1), (9, 1), (1, 3)):
        o, y, c, q = essai(PRIX, 3, m, t)
        if (m, t) == (1, 1):
            print(f"premier essai {DATES[o[0]]}, dernier {DATES[o[-1]]} ; hausse moyenne {f(y.mean())} %")
        bilan(f"manque {m}, trop {t}", y, c, q, m, t, 3)


# Les mêmes nombres, jugés avec trois règles différentes.
def partie5():
    o, y, c, q = essai(PRIX, 3, 3, 1)
    b = essai(PRIX, 3, 1, 3)[3]
    for nom, v in (("centre", c), ("décideur 3 pour 1", q), ("décideur 1 pour 3", b)):
        print(f"{nom} : nombre moyen {f(v.mean())} ; racine de l'erreur carrée {f(np.sqrt(np.mean((y - v) ** 2)))} ; coût 3 pour 1 {f(cout(y, v, 3, 1).mean())} ; coût 1 pour 3 {f(cout(y, v, 1, 3).mean())}")


# Et si l'on se trompe sur les coûts ? En ligne, le coût cru ; en colonne, le vrai coût d'un point qui manque.
def partie6():
    for m in (1, 2, 3, 5, 9):
        o, y, c, q = essai(PRIX, 3, m, 1)
        print(f"on croit {m} pour 1 : coût si le vrai est 1, 2, 3, 5, 9 : {ligne([cout(y, q, k, 1).mean() for k in (1, 2, 3, 5, 9)])}")


# Un an à l'avance, puis le dollar à trois mois.
def partie7():
    for nom, p, h, s in (("prix, 3 mois", PRIX, 3, True), ("prix, 12 mois", PRIX, 12, True), ("dollar, 3 mois", DOLLAR, 3, False)):
        for m in (3, 9):
            o, y, c, q = essai(p, h, m, 1, s)
            bilan(f"{nom}, {m} pour 1", y, c, q, m, 1, h)


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
