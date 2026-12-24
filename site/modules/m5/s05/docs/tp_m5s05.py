# ============================================================================================
#  Module 5, séance 5.5 — Un réseau qui lit
#  L'attention, les positions, un petit Transformer écrit à la main : lit-il l'ordre des mots ?
#  Parties 1 et 2 : nombres inventés ; 3 et 4 : phrases SIMULÉES ; 5 à 7 : phrases RÉELLES codées (Banque d'Algérie), étiquettes d'une IA, sans contrôle humain
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy et SciPy
#  python tp_m5s05.py        toutes les parties (cinq à dix minutes) ;   python tp_m5s05.py 3    une seule partie
# ============================================================================================
import csv
import functools
import math
import sys
import numpy as np
from scipy.stats import binomtest


def f(v, k=2):
    v = 0.0 if abs(v) < 0.5 * 10.0**-k else v
    return f"{v:.{k}f}"


def suite(v, k):
    return ", ".join(f(x, k) for x in v)


# Générateur de Park et Miller : x <- 16807 x mod (2^31 - 1) ; dix valeurs jetées. Uniformes, puis normales (Box et Muller).
def uniformes(graine, n):
    x, u = graine, np.empty(n + 10)
    for i in range(n + 10):
        x = x * 16807 % 2147483647
        u[i] = x / 2147483647
    return u[10:]


def normales(graine, n):
    u = uniformes(graine, 2 * n).reshape(n, 2)
    return np.sqrt(-2 * np.log(u[:, 0])) * np.cos(2 * np.pi * u[:, 1])


# Un lot de phrases : un tableau de numéros de mots, complété par des zéros ; le masque dit où sont les vrais mots.
def lot(S):
    n = np.array([len(s) for s in S])
    masque = np.arange(n.max()) < n[:, None]
    mots = np.zeros(masque.shape, int)
    mots[masque] = np.concatenate(S)
    return mots, masque, n


# Les paramètres du réseau : V mots, L positions, vecteurs de taille d, trois classes. Au départ : petits nombres au hasard.
def reseau(V, L, d, graine):
    t = {"E": (V, d), "P": (L, d), "Wq": (d, d), "Wk": (d, d), "Wv": (d, d), "W1": (d, 2 * d), "W2": (2 * d, d)}
    z, p, i = 0.1 * normales(graine, sum(a * b for a, b in t.values())), {}, 0
    for w, (a, b) in t.items():
        p[w] = z[i:i + a * b].reshape(a, b)
        i += a * b
    return p | {"b1": np.zeros(2 * d), "Wh": np.zeros((d, 3)), "bh": np.zeros(3)}


# De la phrase aux probabilités : vecteur du mot + position ; attention ; petite couche ReLU ; moyenne ; softmax.
def softmax(s):
    s = np.exp(s - s.max(-1, keepdims=True))
    return s / s.sum(-1, keepdims=True)


def avant(p, X):
    mots, masque, n = X
    m = masque[:, :, None]
    Z = (p["E"][mots] + p["P"][:mots.shape[1]]) * m
    Q, K, U = Z @ p["Wq"], Z @ p["Wk"], Z @ p["Wv"]
    A = softmax(np.where(masque[:, None], Q @ K.transpose(0, 2, 1) / math.sqrt(Z.shape[2]), -np.inf))
    H = (Z + A @ U) * m
    R = np.maximum(H @ p["W1"] + p["b1"], 0) * m
    G = (H + R @ p["W2"]).sum(1) / n[:, None]
    return {"Z": Z, "Q": Q, "K": K, "U": U, "A": A, "H": H, "R": R, "G": G, "prob": softmax(G @ p["Wh"] + p["bh"])}


# La rétropropagation : les mêmes étapes, de la fin vers le début. Perte : entropie croisée + lambda / (2n) x somme des carrés.
def gradient(p, X, Y, lam):
    mots, masque, n = X
    a, m, N, g = avant(p, X), masque[:, :, None], len(n), {}
    croix = lambda B, C: np.tensordot(B, C, ((0, 1), (0, 1)))
    e = (a["prob"] - Y) / N
    g["Wh"], g["bh"] = a["G"].T @ e, e.sum(0)
    D = (e @ p["Wh"].T / n[:, None])[:, None] * m
    g["W2"] = croix(a["R"], D)
    T = D @ p["W2"].T * (a["R"] > 0)
    g["W1"], g["b1"] = croix(a["H"], T), T.sum((0, 1))
    D = D + T @ p["W1"].T
    dU, dA = a["A"].transpose(0, 2, 1) @ D, D @ a["U"].transpose(0, 2, 1)
    s = a["A"] * (dA - (a["A"] * dA).sum(2, keepdims=True)) / math.sqrt(D.shape[2]) * m
    dQ, dK = s @ a["K"], s.transpose(0, 2, 1) @ a["Q"]
    g["Wq"], g["Wk"], g["Wv"] = croix(a["Z"], dQ), croix(a["Z"], dK), croix(a["Z"], dU)
    D = (D + dQ @ p["Wq"].T + dK @ p["Wk"].T + dU @ p["Wv"].T) * m
    g["E"], g["P"] = np.zeros_like(p["E"]), np.zeros_like(p["P"])
    np.add.at(g["E"], mots[masque], D[masque])
    g["P"][:mots.shape[1]] = D.sum(0)
    return {w: g[w] + lam / N * p[w] for w in p}


# L'algorithme Adam, avec toutes les phrases à chaque tour.
def adam(p, X, Y, lam, tours, pas):
    p, m, v = dict(p), {w: 0 * p[w] for w in p}, {w: 0 * p[w] for w in p}
    for t in range(1, tours + 1):
        g = gradient(p, X, Y, lam)
        for w in p:
            m[w], v[w] = 0.9 * m[w] + 0.1 * g[w], 0.999 * v[w] + 0.001 * g[w]**2
            p[w] = p[w] - pas * (m[w] / (1 - 0.9**t)) / (np.sqrt(v[w] / (1 - 0.999**t)) + 1e-8)
    return p


def classe(prob):
    return np.argmax(prob, 1)


def un(y):
    return np.eye(3)[y]


# Phrases simulées : [M1] lien [M2]. « puis » : c'est M2 qui compte ; « après » : c'est M1. Entre eux, zéro à deux mots neutres.
MS = ("hausse", "baisse", "puis", "après", "le", "prix", "on", "note", "une", "de", "cette", "année")


@functools.lru_cache(None)
def simuler(graine, n):
    u, S, y = iter(uniformes(graine, 60 * n)), [], []
    tirer = lambda m: int(m * next(u))
    neutres = lambda: [4 + tirer(8) for _ in range(tirer(3))]
    for _ in range(n):
        a, l = tirer(2), tirer(2)
        S.append(neutres() + [a] + neutres() + [2 + l] + neutres() + [1 - a] + neutres())
        y.append(1 - a if l == 0 else a)
    return lot(S), np.array(y), S


@functools.lru_cache(None)
def lecteur(n, graine):
    X, y, _ = simuler(5598, n)
    return adam(reseau(12, 14, 16, graine), X, un(y), 0.1, 300, 0.02)


# Les phrases réelles, codées : « _ » mot masqué, « # » nombre ; premier jeton : sens de deux pourcentages comparés (+, -, =).
CL = ("hausse", "baisse", "autre")
with open("phrases_codees.csv", encoding="utf-8") as h:
    P = list(csv.DictReader(h))
J = [l["suite"].split(" ") for l in P]
VOC = sorted({w for s in J for w in s})
CODE = {w: i for i, w in enumerate(VOC)}
S = [[CODE[w] for w in s] for s in J]
NUMERO = np.array([int(l["numero"]) for l in P])
RANG = {k: i for i, k in enumerate(NUMERO.tolist())}
TEST, APP, LIBRES = tuple(RANG[k] for k in range(1, 101)), tuple(RANG[k] for k in range(101, 301)), tuple(np.where(NUMERO == 0)[0])
Y = np.array([CL.index(l["etiquette"]) if l["etiquette"] else -1 for l in P])
M = np.array([CL.index(l["maitre"]) for l in P])
GRAINES, PART = (5501, 5502, 5503), np.arange(200) % 5


def phrases(i):
    return [S[k] for k in i]


# Trois réseaux par recette. « seul » : 200 étiquettes. « maître » : les réponses du dictionnaire sur 1 316 phrases. « affiné » : le maître, puis les étiquettes.
@functools.lru_cache(None)
def appris(recette, g, i=APP):
    if recette == "seul":
        return adam(reseau(len(VOC), 46, 32, g), lot(phrases(i)), un(Y[list(i)]), 0.5, 120, 0.01)
    if recette == "maitre":
        return adam(reseau(len(VOC), 46, 32, g), lot(phrases(LIBRES)), un(M[list(LIBRES)]), 0.5, 40, 0.01)
    return adam(appris("maitre", g, LIBRES), lot(phrases(i)), un(Y[list(i)]), 0.5, 40, 0.003)


# Mélanger les mots d'une phrase, sauf le premier jeton : si les réponses ne changent pas, l'ordre ne sert pas.
def melanger(S, graine):
    u = uniformes(graine, 46 * len(S))
    return [[s[0]] + [s[1 + j] for j in np.argsort(u[46 * k:46 * k + len(s) - 1])] for k, s in enumerate(S)]


def croisee(recette, g, melange=False):
    z, a = np.zeros((200, 3)), np.array(APP)
    for j in range(5):
        s = phrases(a[PART == j])
        z[PART == j] = avant(appris(recette, g, tuple(a[PART != j])), lot(melanger(s, 5520 + j) if melange else s))["prob"]
    return z


# Réponses de la moyenne des trois réseaux ; intervalle de Wilson à 95 %.
def reponses(recette, X):
    return classe(sum(avant(appris(recette, g, LIBRES if recette == "maitre" else APP), X)["prob"] for g in GRAINES))


def wilson(k, n, z=1.959964):
    p = k / n
    m, e = p + z**2 / (2 * n), z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return (m - e) / (1 + z**2 / n), (m + e) / (1 + z**2 / n)


def partie1():
    X, mots = np.array([[2, 0], [1, 1], [0, 2.0]]), ("hausse", "après", "baisse")
    lire = lambda Z: softmax(Z @ Z.T / math.sqrt(2)) @ Z
    couple = lambda v: f"({f(v[0], 3)} ; {f(v[1], 3)})"
    A = softmax(X @ X.T / math.sqrt(2))
    print(f"scores de « hausse » : {suite(X @ X[0] / math.sqrt(2), 3)}")
    for i in range(3):
        print(f"attention de « {mots[i]} » : " + ", ".join(f"{w} {f(a, 3)}" for w, a in zip(mots, A[i])) + f" ; nouveau vecteur {couple(lire(X)[i])}")
    print(f"sans positions, moyenne de la phrase : {couple(lire(X).mean(0))} ; dans l'ordre inverse : {couple(lire(X[::-1]).mean(0))}")
    for o in ([0, 1, 2], [2, 1, 0]):
        print(f"avec positions, « {' '.join(mots[i] for i in o)} » : {couple(lire(X[o] + np.array([[0, 0], [0, 1], [0, 2]])).mean(0))}")


# Contrôle du gradient : on bouge chaque paramètre d'un tout petit nombre, et l'on regarde la perte.
def partie2():
    X, p, e = lot([[0, 1, 2], [3, 1, 0, 4], [2, 2]]), reseau(5, 4, 4, 5500), 0
    p["Wh"] = normales(5505, 12).reshape(4, 3)
    perte = lambda p: -np.sum(np.eye(3) * np.log(avant(p, X)["prob"])) / 3 + 0.3 / 6 * sum(np.sum(w**2) for w in p.values())
    g = gradient(p, X, np.eye(3), 0.3)
    taille = lambda p: sum(w.size for w in p.values())
    for w in p:
        for i in np.ndindex(p[w].shape):
            a, b = {k: v.copy() for k, v in p.items()}, {k: v.copy() for k, v in p.items()}
            a[w][i] += 1e-5
            b[w][i] -= 1e-5
            e = max(e, abs((perte(a) - perte(b)) / 2e-5 - g[w][i]))
    print(f"gradient : {taille(p)} paramètres ; écart maximal avec le calcul numérique inférieur à un millionième : {'oui' if e < 1e-6 else 'non'}")
    for nom, q in (("sans positions", p | {"P": 0 * p["P"]}), ("avec positions", p)):
        a, b = (avant(q, lot([s]))["prob"][0, 0] for s in ([3, 1, 0, 4], [4, 0, 1, 3]))
        print(f"{nom} : probabilité de « hausse », ordre 4-2-1-5 : {f(a, 4)} ; ordre 5-1-2-4 : {f(b, 4)}")
    print(f"réseau des phrases simulées : {taille(reseau(12, 14, 16, 1))} paramètres ; réseau des phrases réelles : {taille(reseau(len(VOC), 46, 32, 1))}")


def partie3():
    Xt, yt, St = simuler(5599, 500)
    for s, y in zip(simuler(5598, 400)[2][:3], simuler(5598, 400)[1]):
        print(f"phrase simulée : {' '.join(MS[w] for w in s)} -> {CL[y]}")
    print(f"test : {np.sum(yt == 0)} hausses, {np.sum(yt == 1)} baisses")
    juste = lambda p, X, y: 100 * np.mean(classe(avant(p, X)["prob"]) == y)
    for n in (100, 200, 800):
        X, y, _ = simuler(5598, n)
        a, b = ([juste(lecteur(n, g), *c) for g in (5511, 5512, 5513)] for c in ((X, y), (Xt, yt)))
        print(f"{n} phrases : apprentissage {suite(a, 0)} % ; test {suite(b, 0)} %")
    u = uniformes(5598, 40000)
    m = lot([[s[j] for j in np.argsort(u[14 * k:14 * k + len(s)])] for k, s in enumerate(St)])
    print(f"800 phrases, mots du test mélangés : {suite([juste(lecteur(800, g), m, yt) for g in (5511, 5512, 5513)], 0)} %")


def partie4():
    for s in ([8, 0, 2, 8, 1], [8, 0, 3, 8, 1], [8, 1, 2, 8, 0], [8, 1, 3, 8, 0], [0, 2, 1]):
        a, mots = avant(lecteur(800, 5512), lot([s])), [MS[w] for w in s]
        print(f"« {' '.join(mots)} » : hausse {f(a['prob'][0, 0], 3)}, baisse {f(a['prob'][0, 1], 3)}")
        for w, A in zip(mots, a["A"][0]):
            if w in MS[:4]:
                print(f"   {w} regarde : " + ", ".join(f"{v} {f(x)}" for v, x in zip(mots, A)))


def partie5():
    a, y = list(APP), Y[list(APP)]
    masques = [w == "_" for s in J for w in s]
    print(f"{len(S)} phrases ; {len(VOC)} jetons différents ; mots masqués : {f(100 * np.mean(masques), 1)} % ; maître et étiquettes d'accord : {f(100 * np.mean(M[a] == y), 1)} %")
    b = lambda z: 100 * np.mean(classe(z) == y)
    ligne = lambda nom, z: print(f"{nom} : {suite([b(q) for q in z], 1)} ; moyenne des trois réseaux : {f(b(sum(z)), 1)}")
    ligne("maître seulement", [avant(appris("maitre", g, LIBRES), lot(phrases(APP)))["prob"] for g in GRAINES])
    for recette, melange, nom in (("seul", False, "200 étiquettes seulement"), ("affine", False, "maître, puis étiquettes"), ("affine", True, "le même, mots mélangés")):
        ligne(nom, [croisee(recette, g, melange) for g in GRAINES])


# Le test : les 100 phrases de la séance 5.4, avec la recette choisie par validation croisée.
def partie6():
    i, X = list(TEST), lot(phrases(TEST))
    y = Y[i]
    with open("predictions_5_4.csv", encoding="utf-8") as h:
        a = np.array([CL.index(l["prediction"]) for l in csv.DictReader(h)])
    R = {"dictionnaire et chiffres (le maître)": M[i], "réseau, 200 étiquettes seulement": reponses("seul", X), "réseau, maître seulement": reponses("maitre", X),
         "réseau, maître puis étiquettes": reponses("affine", X), "le même, mots mélangés": reponses("affine", lot(melanger(phrases(TEST), 5530))), "logit de la séance 5.4": a}
    for n, d in R.items():
        k = np.sum(d == y)
        bas, haut = wilson(k, 100)
        print(f"{n} : {k} sur 100 [{f(100 * bas, 0)} ; {f(100 * haut, 0)}] ; retrouvées : " + ", ".join(f"{w} {np.sum((d == c) & (y == c))} sur {np.sum(y == c)}" for c, w in enumerate(CL)))
    e = R["réseau, maître puis étiquettes"]
    for n in ("réseau, 200 étiquettes seulement", "logit de la séance 5.4"):
        u, v = int(np.sum((e == y) & (R[n] != y))), int(np.sum((e != y) & (R[n] == y)))
        print(f"réseau choisi contre {n} : seul bon {u} fois contre {v} ; p = {f(binomtest(u, u + v).pvalue, 3)}")


# L'élève et le maître : quand le réseau choisi contredit le dictionnaire, qui a raison ?
def partie7():
    for nom, z, i in (("validation croisée, 200 phrases", classe(sum(croisee("affine", g) for g in GRAINES)), list(APP)), ("test, 100 phrases", reponses("affine", lot(phrases(TEST))), list(TEST))):
        m, y = M[i], Y[i]
        d = z != m
        print(f"{nom} : {np.sum(d)} désaccords ; l'élève a raison {np.sum(d & (z == y))} fois, le maître {np.sum(d & (m == y))} fois, aucun {np.sum(d & (z != y) & (m != y))} fois")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
