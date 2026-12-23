# ============================================================================================
#  Module 5, séance 5.3 — Les mots et leurs voisins
#  Mesurer le sens d'un mot par les mots qui l'entourent : cooccurrences, information mutuelle, valeurs singulières, word2vec
#  Partie 1 : nombres inventés ; 2 à 7 : voisinages RÉELS dans les 23 rapports annuels de la Banque d'Algérie (2002 à 2024)
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy et SciPy
#  python tp_m5s03.py        toutes les parties ;   python tp_m5s03.py 4    une seule partie   (word2vec : quelques secondes)
# ============================================================================================
import csv
import functools
import math
import sys
import numpy as np
from scipy.special import expit as sigmoide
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


# Information mutuelle ponctuelle (PMI) : ln du nombre de voisinages observés sur le nombre attendu au hasard. PPMI : ses valeurs positives.
def pmi(X):
    with np.errstate(divide="ignore"):
        return np.log(X * X.sum() / np.outer(X.sum(1), X.sum(0)))


def ppmi(X):
    return np.maximum(pmi(X), 0)


# Cosinus entre les lignes d'une matrice ; les k mots les plus proches d'un mot (à égalité, ordre alphabétique).
def cosinus(M):
    M = M / np.sqrt((M**2).sum(1, keepdims=True)); return M @ M.T


def proches(S, w, k=6):
    s = np.round(S[COL[w]], 9); s[COL[w]] = -9; return np.argsort(-s, kind="stable")[:k]


def montre(S, w, k=6):
    print(f"{w} : " + ", ".join(f"{VOC[j]} ({f(S[COL[w], j])})" for j in proches(S, w, k)))


# Les données réelles : X[i, j] = nombre de fois où les mots i et j sont à cinq positions ou moins ; matrice symétrique, diagonale nulle.
VOC = [l["mot"] for l in lire("vocabulaire.csv")]; COL = {w: i for i, w in enumerate(VOC)}; n = len(VOC); P = [(COL[l["mot1"]], COL[l["mot2"]], int(l["n"])) for l in lire("cooccurrences.csv")]; X = np.zeros((n, n))
for a, b, c in P:
    X[a, b] = X[b, a] = c


# Vecteurs courts par valeurs singulières : PPMI = U S V' ; on garde d colonnes de U, pondérées par la racine de S.
SVD = np.linalg.svd(ppmi(X))[:2]


def vecteurs_svd(d):
    return SVD[0][:, :d] * np.sqrt(SVD[1][:d])


# word2vec (skip-gram, k exemples négatifs) : on maximise la somme de X ln s(M) + A ln s(-M), avec M = U C' et s(x) = 1 / (1 + e^-x).
#   A : voisinages attendus au hasard, k fois. Descente de gradient complète, pas adaptatif (Adam) décroissant : même résultat à chaque lancement.
@functools.lru_cache
def word2vec(d=50, k=5, T=400):
    s, N = X.sum(1), X.sum(); A = k * np.outer(s, s / N); np.fill_diagonal(A, 0); W = list((0.1 * ndtri(uniformes(5301, 2 * n * d))).reshape(2, n, d)); m, v, L = [0, 0], [0, 0], {}
    for t in range(1, T + 1):
        M = W[0] @ W[1].T; G = ((X + A) * sigmoide(M) - X) * n / N; g = (G @ W[1], G.T @ W[0])
        if t in (1, 100, 200, T):
            L[t] = -np.sum(X * np.log(sigmoide(M)) + A * np.log(sigmoide(-M))) / N
        for i in range(2):
            m[i] = 0.9 * m[i] + 0.1 * g[i]; v[i] = 0.999 * v[i] + 0.001 * g[i]**2; W[i] = W[i] - 0.05 * (1 - t / (T + 1)) * m[i] / (1 - 0.9**t) / (np.sqrt(v[i] / (1 - 0.999**t)) + 1e-8)
    return W[0], W[0] @ W[1].T, L


# Rang du mot b parmi les voisins du mot a (1 = le plus proche).
def rang(S, a, b):
    s = np.round(S[a], 9); s[a] = -9; return int(np.sum(s > s[b])) + 1


def partie1():
    A = np.array([[4, 2, 0], [3, 3, 0], [1, 1, 6]]); B = ppmi(A); I = pmi(A); print(f"contextes : prix, forte, banque ; {A.sum()} voisinages")
    for i, w in enumerate(("hausse", "baisse", "crédit")):
        print(f"{w} : comptages {' '.join(map(str, A[i]))} ; PMI {' '.join(f(v, 3) if a > 0 else '-infini' for a, v in zip(A[i], I[i]))} ; PPMI {' '.join(f(v, 3) for v in B[i])}")
    S = cosinus(B); print(f"cosinus : hausse et baisse {f(S[0, 1], 3)} ; hausse et crédit {f(S[0, 2], 3)}"); u, v = np.array([1, 0]), np.array([0.5, 1]); s = sigmoide(u @ v); w = u + (1 - s) * v
    print(f"word2vec, un pas : u.v = {f(u @ v)}, s = {f(s, 3)} ; u devient ({f(w[0], 3)} ; {f(w[1], 3)}) ; u.v = {f(w @ v, 3)}, s = {f(sigmoide(w @ v), 3)}")


# Compter ou mesurer ? Les voisins les plus fréquents d'« inflation », puis ceux de plus forte information mutuelle.
def partie2():
    i, I = COL["inflation"], pmi(X); print(f"{n} mots, {len(P)} paires voisines, {X.sum():.0f} voisinages ; cases nulles : {f(100 * np.mean(X == 0), 1)} %")
    j = np.argsort(-X[i], kind="stable")[:8]; print("inflation, plus fréquents : " + ", ".join(f"{VOC[q]} ({X[i, q]:.0f})" for q in j)); s = np.where(X[i] >= 20, I[i], -9); j = np.argsort(-s, kind="stable")[:8]; print("inflation, PMI la plus forte (vus 20 fois) : " + ", ".join(f"{VOC[q]} ({f(s[q])})" for q in j))
    o = sorted((-round(I[a, b], 9), VOC[a], VOC[b]) for a, b, c in P if c >= 20)[:6]; print("paires les plus liées : " + ", ".join(f"{a}-{b} ({f(-v)})" for v, a, b in o))


def partie3():
    S = cosinus(ppmi(X))
    for w in ("inflation", "dinar", "pétrole", "chômage", "etat", "hausse"):
        montre(S, w)


def partie4():
    s2 = SVD[1]**2
    for d in (20, 50, 100, 200):
        print(f"{d} dimensions : {f(100 * s2[:d].sum() / s2.sum(), 1)} % de la somme des carrés")
    S = cosinus(vecteurs_svd(50))
    for w in ("inflation", "dinar", "hausse"):
        montre(S, w)


def partie5():
    U, M, L = word2vec()
    for t, v in L.items():
        print(f"étape {t} : perte {f(v, 3)}")
    q = X >= 20; a, b = M[q], pmi(X)[q] - math.log(5); print(f"produit u.c et PMI - ln 5, sur {q.sum() // 2} paires vues 20 fois : corrélation {f(np.corrcoef(a, b)[0, 1], 3)}, écart absolu moyen {f(np.mean(np.abs(a - b)))}"); S = cosinus(U)
    for w in ("inflation", "dinar", "hausse"):
        montre(S, w)


# Un test sans jugement humain : le pluriel est-il parmi les dix plus proches voisins du singulier, et inversement ?
def partie6():
    C = [(COL[w], COL[w + "s"]) for w in VOC if w + "s" in COL]; print(f"{len(C)} couples singulier-pluriel ; au hasard : {f(1000 / (n - 1), 1)} %")
    L = {"comptages bruts": X, "PPMI, 706 colonnes": ppmi(X), "SVD, 20 dimensions": vecteurs_svd(20), "SVD, 50 dimensions": vecteurs_svd(50), "SVD, 100 dimensions": vecteurs_svd(100), "word2vec, 50 dimensions": word2vec()[0]}
    for nom, M in L.items():
        S = cosinus(M); r = np.array([rang(S, a, b) for a, b in C] + [rang(S, b, a) for a, b in C]); print(f"{nom} : {f(100 * np.mean(r <= 10), 1)} % ; rang médian {f(np.median(r), 1)}")


# Les contraires : dix couples de mots opposés (trois avaient été remarqués en explorant les données, sept ont été écrits sans les regarder).
def partie7():
    C = (("hausse", "baisse"), ("augmentation", "diminution"), ("appréciation", "dépréciation"), ("importations", "exportations"), ("recettes", "dépenses"), ("excédent", "déficit"), ("inflation", "déflation"), ("crédits", "dépôts"), ("offre", "demande"), ("interne", "externe"))
    A, B = cosinus(ppmi(X)), cosinus(word2vec()[0]); R = np.array([[rang(S, COL[p], COL[q]) for S in (A, B) for p, q in ((a, b), (b, a))] for a, b in C])
    for (a, b), r in zip(C, R):
        print(f"{a} et {b} : rangs PPMI {r[0]} et {r[1]} ; word2vec {r[2]} et {r[3]}")
    print(f"contraire parmi les dix plus proches : PPMI {np.sum(R[:, :2] <= 10)} fois sur 20 ; word2vec {np.sum(R[:, 2:] <= 10)} fois sur 20")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
