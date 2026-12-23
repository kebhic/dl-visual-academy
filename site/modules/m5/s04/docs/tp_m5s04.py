# ============================================================================================
#  Module 5, séance 5.4 — Lire le ton d'une phrase
#  L'inflation monte-t-elle ou baisse-t-elle, selon le texte ? Un dictionnaire, puis un logit, sur des phrases étiquetées
#  Partie 1 : nombres inventés ; 2 à 7 : 1 616 phrases RÉELLES (rapports de la Banque d'Algérie) ; 300 étiquettes posées par une IA, sans contrôle humain
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy et SciPy
#  python tp_m5s04.py        toutes les parties ;   python tp_m5s04.py 3    une seule partie
# ============================================================================================
import collections
import csv
import functools
import math
import sys
import numpy as np
from scipy.stats import binomtest


def f(v, k=2):
    v = 0.0 if abs(v) < 0.5 * 10.0**-k else v
    return f"{v:.{k}f}"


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


# Les phrases : P (une ligne par phrase), MOTS (l'ensemble de ses mots). Test : numéros 1 à 100 ; apprentissage : 101 à 300 ; 0 : sans étiquette.
CL = ("hausse", "baisse", "autre")
P = lire("phrases.csv")
MOTS = [set() for _ in P]
for ligne in lire("mots_phrases.csv"):
    MOTS[int(ligne["id"]) - 1].add(ligne["mot"])
NUMERO, CHIFFRES, ANNEE = (np.array([int(p[k]) for p in P]) for k in ("numero", "chiffres", "annee"))
Y = np.array([p["etiquette"] for p in P])
RANG = {k: i for i, k in enumerate(NUMERO.tolist()) if k}
TEST = np.array([RANG[k] for k in range(1, 101)])
APP = np.array([RANG[k] for k in range(101, 301)])

# Le dictionnaire : trois listes de mots écrites à la main, avant tout calcul sur le test.
MONTE = set("""hausse hausses haussière augmentation augmenté accélération accélérée accéléré reprise repris regain
    progression progressé progresse accrue accrues accru envolée flambée poussée résurgence remontée rebond doublé""".split())
BAISSE = set("""baisse baissé baissière diminution diminué recul reculé ralentissement ralenti ralentie ralentit décélération
    décéléré désinflation déflation atténué atténuées moindres modération repli chute réduction régressé régresse contraction""".split())
NEUTRE = set("""objectif objectifs ciblage cible politique contribution contribue contribuent contribuant différentiel écart
    contenir maîtrise contrôle anticipations risque déterminants""".split())


# Six traits par phrase : 1, nombre de mots de hausse, de baisse, mots neutres, chiffres en hausse, chiffres en baisse.
def traits(m, c):
    return [1, len(m & MONTE), len(m & BAISSE), len(m & NEUTRE), c == 1, c == -1]


TRAITS = np.array([traits(m, c) for m, c in zip(MOTS, CHIFFRES)], float)


def dictionnaire(i):
    d = TRAITS[i, 1] - TRAITS[i, 2]
    return np.where(d > 0, "hausse", np.where(d < 0, "baisse", "autre"))


# Présence (1) ou absence (0) des mots de V. Vocabulaire : mots présents dans au moins trois phrases d'apprentissage.
def vocabulaire(i):
    n = collections.Counter(w for k in i for w in MOTS[k])
    return sorted(w for w in n if n[w] >= 3)


def presence(i, V):
    return np.array([[w in MOTS[k] for w in V] for k in i], float)


def matrice(i, sorte, V):
    if sorte == "traits":
        return TRAITS[i]
    return np.hstack([np.ones((len(i), 1)) if sorte == "mots" else TRAITS[i], presence(i, V)])


# Logit pénalisé (ridge), méthode de Newton : on maximise ln L - lambda/2 * somme des b^2 (constante non pénalisée).
def sigmoide(x):
    return 1 / (1 + np.exp(-x))


def logit(A, y, lam):
    b = np.zeros(A.shape[1])
    D = np.diag(np.r_[1e-8, np.full(len(b) - 1, lam)])
    for _ in range(25):
        p = sigmoide(A @ b)
        h = np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A + D, A.T @ (y - p) - D @ b)
        b = b + h
        if np.abs(h).max() < 1e-9:
            break
    return b


# Trois logits, un par classe contre les deux autres ; on garde la classe la plus probable.
def apprendre(i, y, sorte, lam):
    V = [] if sorte == "traits" else vocabulaire(i)
    A = matrice(i, sorte, V)
    return V, sorte, np.array([logit(A, (y == c).astype(float), lam) for c in CL]).T


def predire(m, i):
    V, sorte, B = m
    return np.array(CL)[np.argmax(matrice(i, sorte, V) @ B, axis=1)]


# Validation croisée en dix parts, sur l'apprentissage seulement : part de bonnes réponses.
GRILLE = (0.1, 0.3, 1, 3, 10)
SORTES = ("mots", "traits", "ensemble")


@functools.lru_cache(None)
def validation(sorte, lam):
    k, juste = np.arange(200) % 10, []
    for j in range(10):
        a, v = APP[k != j], APP[k == j]
        juste.extend(predire(apprendre(a, Y[a], sorte, lam), v) == Y[v])
    return np.mean(juste)


def choix_lambda(sorte):
    v = [validation(sorte, l) for l in GRILLE]
    return max(l for l, a in zip(GRILLE, v) if a >= max(v) - 1e-9)


@functools.lru_cache(None)
def modele(sorte):
    return apprendre(APP, Y[APP], sorte, choix_lambda(sorte))


# Accord au-delà du hasard : kappa de Cohen. Intervalle de Wilson à 95 % pour une proportion.
def kappa_(T):
    T = T / T.sum()
    o, e = np.trace(T), np.sum(T.sum(1) * T.sum(0))
    return (o - e) / (1 - e)


def wilson(k, n, z=1.959964):
    p = k / n
    m, e = p + z**2 / (2 * n), z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return (m - e) / (1 + z**2 / n), (m + e) / (1 + z**2 / n)


def croiser(y, d):
    return np.array([[np.sum((y == a) & (d == b)) for b in CL] for a in CL])


def compter(v):
    return ", ".join(f"{c} {n}" for c, n in zip(CL, v))


def effectifs(i):
    return compter([np.sum(Y[i] == c) for c in CL])


def partie1():
    T = np.array([[20, 2, 3], [1, 22, 2], [4, 6, 40]])
    print(f"accord {f(np.trace(T) / T.sum())} ; attendu au hasard {f(np.sum(T.sum(1) * T.sum(0)) / T.sum()**2, 3)} ; kappa {f(kappa_(T), 3)}")
    s = -1 + 1.5 * 2 - 1.2 * 1
    print(f"logit : score {f(s, 1)} ; probabilité {f(sigmoide(s), 3)}")
    print(f"pénalité avec lambda = 1 : un coefficient de 1.5 coûte {f(1.5**2 / 2, 3)} ; deux coefficients de 0.75 coûtent {f(2 * 0.75**2 / 2, 3)}")


def partie2():
    print(f"{len(P)} phrases, {len(set().union(*MOTS))} mots différents ; {np.sum(NUMERO > 0)} phrases étiquetées")
    print(f"apprentissage : {effectifs(APP)}")
    print(f"test : {effectifs(TEST)}")
    for v, nom in ((1, "en hausse"), (-1, "en baisse"), (0, "absents")):
        i = APP[CHIFFRES[APP] == v]
        print(f"chiffres {nom} : {len(i)} phrases d'apprentissage ; {effectifs(i)}")
    print(f"vocabulaire : {len(vocabulaire(APP))} mots présents dans au moins trois phrases d'apprentissage")


def partie3():
    d = dictionnaire(APP)
    print(f"dictionnaire, apprentissage : {f(100 * np.mean(d == Y[APP]), 1)} % ; toujours « autre » : {f(100 * np.mean(Y[APP] == 'autre'), 1)} %")
    for c, t in zip(CL, croiser(Y[APP], d)):
        print(f"étiquette {c} -> prédit {compter(t)}")


def partie4():
    for s in SORTES:
        print(f"{s:<8} : " + " ; ".join(f"lambda {l} : {f(100 * validation(s, l), 1)} %" for l in GRILLE) + f" ; choisi : {choix_lambda(s)}")
    V, _, B = modele("mots")
    for j, c in enumerate(CL):
        o = sorted((-round(b, 9), w) for b, w in zip(B[1:, j], V))[:8]
        print(f"mots qui annoncent {c} : " + ", ".join(f"{w} ({f(-b)})" for b, w in o))
    noms = ("constante", "mots de hausse", "mots de baisse", "mots neutres", "chiffres en hausse", "chiffres en baisse")
    for c, b in zip(CL, modele("traits")[2].T):
        print(f"traits, logit {c} : " + ", ".join(f"{n} {f(v)}" for n, v in zip(noms, b)))


# Le test : 100 phrases jamais utilisées par les modèles, regardées une seule fois.
def partie5():
    y, e = Y[TEST], predire(modele("ensemble"), TEST)
    R = {"toujours autre": np.full(100, "autre"), "dictionnaire": dictionnaire(TEST), "logit, mots": predire(modele("mots"), TEST),
         "logit, traits": predire(modele("traits"), TEST), "logit, ensemble": e}
    for n, d in R.items():
        k, T = np.sum(d == y), croiser(y, d)
        bas, haut = wilson(k, 100)
        detail = ", ".join(f"{c} {T[i, i]} sur {T[i].sum()}" for i, c in enumerate(CL))
        print(f"{n:<15} : {k} sur 100 [{f(100 * bas, 0)} ; {f(100 * haut, 0)}] ; kappa {f(kappa_(T))} ; retrouvées : {detail}")
    for c, t in zip(CL, croiser(y, e)):
        print(f"ensemble, étiquette {c} -> prédit {compter(t)}")
    for n in ("dictionnaire", "logit, mots"):
        a, b = int(np.sum((e == y) & (R[n] != y))), int(np.sum((e != y) & (R[n] == y)))
        print(f"ensemble contre {n} : seul bon {a} fois contre {b} ; p = {f(binomtest(a, a + b).pvalue, 3)}")


# Le ton d'un rapport : part des phrases de hausse moins part des phrases de baisse, comparé à la variation de l'inflation d'Alger.
def partie6():
    q = np.where(NUMERO > 0, Y, predire(modele("ensemble"), np.arange(len(P))))
    s = (q == "hausse").astype(int) - (q == "baisse").astype(int)
    ton = np.array([100 * s[ANNEE == a].mean() for a in range(2002, 2025)])
    m = np.array([float(l["indice"]) for l in lire("ipc_alger_2002_2026.csv")][:276]).reshape(23, 12).mean(1)
    x = 100 * (m[1:] / m[:-1] - 1)
    d = np.diff(x)
    print(f"2002 : ton {f(ton[0], 0)}")
    print(f"2003 : ton {f(ton[1], 0)}, inflation {f(x[0], 1)}")
    for t in range(2, 23):
        print(f"{2002 + t} : ton {f(ton[t], 0)}, inflation {f(x[t - 1], 1)}, variation {f(d[t - 2], 1)}")
    u, g = ton[2:], ~np.isin(np.arange(2004, 2025), (2012, 2013))
    cor = lambda a, b: np.corrcoef(a, b)[0, 1]
    print(f"corrélation du ton avec la variation de l'inflation : {f(cor(u, d))} ; avec son niveau : {f(cor(u, x[1:]))}")
    print(f"sans 2012 et 2013 : {f(cor(u[g], d[g]))} ; avec la variation de l'année suivante : {f(cor(u[:-1], d[1:]))}")
    print(f"ton au-dessus de sa médiane quand l'inflation monte, au-dessous ou égal quand elle baisse : {np.sum((u > np.median(u)) == (d > 0))} années sur 21")


# Et si des étiquettes d'apprentissage étaient fausses ? On en remplace une part, au hasard, par une autre classe ; vingt essais.
def partie7(R=20):
    l, u = choix_lambda("ensemble"), uniformes(5402, 400 * R).reshape(R, 2, 200)
    c0 = np.array([CL.index(y) for y in Y[APP]])
    for p in (0, 0.1, 0.2, 0.4):
        r = []
        for k in range(R):
            faux = (c0 + 1 + (u[k, 1] > 0.5)) % 3
            y = np.array(CL)[np.where(u[k, 0] < p, faux, c0)]
            r.append(np.mean(predire(apprendre(APP, y, "ensemble", l), TEST) == Y[TEST]))
        print(f"{f(100 * p, 0)} % d'étiquettes fausses : {f(100 * np.mean(r) + 1e-9, 1)} % de bonnes réponses au test (de {f(100 * min(r), 0)} à {f(100 * max(r), 0)})")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
