# ============================================================================================
#  Module 7, séance 7.2 — La convolution
#  Un petit filtre qui glisse sur l'image : le calculer, compter ses poids, l'apprendre par régression, puis s'en servir pour classer
#  Partie 1 : nombres inventés ; 2, 4, 6, 7 : images RÉELLES (Fashion-MNIST, Zalando, 2017) ; 3 : comptage ; 5 : images réelles, bruit SIMULÉ
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m7s02.py        toutes les parties (moins d'une minute) ;   python tp_m7s02.py 3    une seule partie
# ============================================================================================
import gzip
import math
import sys
import numpy as np


def f(v, k=2):
    v = 0.0 if abs(v) < 0.5 * 10.0**-k else v
    return f"{v:.{k}f}"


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


# Les images : 12 000 articles de mode, 28 x 28 points, de 0 (noir) à 1 (blanc). 6 000 pour apprendre, 2 000 pour régler, 4 000 pour tester.
CLASSES = ("t-shirt", "pantalon", "pull", "robe", "manteau", "sandale", "chemise", "basket", "sac", "bottine")
octets = np.frombuffer(gzip.open("articles.gz").read(), np.uint8).reshape(12000, 785)
ARTICLE, IMAGES = octets[:, 0].astype(int), octets[:, 1:].reshape(12000, 28, 28) / 255
APP, REG, TEST = slice(0, 6000), slice(6000, 8000), slice(8000, 12000)


# La convolution : on pose le filtre w sur chaque carré de l'image, on multiplie case par case, on additionne. X : images x lignes x colonnes.
def convolution(X, w):
    k, l = w.shape
    h, c = X.shape[1] - k + 1, X.shape[2] - l + 1
    S = np.zeros((len(X), h, c))
    for a in range(k):
        for b in range(l):
            S += w[a, b] * X[:, a:a + h, b:b + c]
    return S


# Quatre filtres de bord écrits à la main : vertical, horizontal, et les deux diagonales.
VERTICAL = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1.0]])
HORIZONTAL = VERTICAL.T
DIAGONALE = np.array([[0, 1, 1], [-1, 0, 1], [-1, -1, 0.0]])
FILTRES = [VERTICAL, HORIZONTAL, DIAGONALE, DIAGONALE[:, ::-1]]


# Résumer : la moyenne (ou le maximum) de chaque carré k x k. Rend une ligne par image.
def resumer(S, k, resume=np.mean):
    h, c = S.shape[1] // k, S.shape[2] // k
    return resume(S[:, :h * k, :c * k].reshape(len(S), h, k, c, k), axis=(2, 4)).reshape(len(S), h * c)


# Les traits d'une image : chaque filtre, sa partie positive et sa partie négative, puis le résumé.
def traits(X, filtres=FILTRES, k=4, resume=np.mean):
    L = []
    for w in filtres:
        S = convolution(X, w)
        L += [resumer(np.maximum(S, 0), k, resume), resumer(np.maximum(-S, 0), k, resume)]
    return np.hstack(L)


def pixels(X):
    return X.reshape(len(X), -1)


def carres(X):
    return resumer(X, 4)


# Un classement linéaire : dix régressions (« est-ce un sac : 0 ou 1 ? »), avec une pénalité ; on choisit la plus grande des dix réponses.
def classer(Z, y, penalite):
    m, Y = Z.mean(0), (y[:, None] == np.arange(10)) * 1.0
    A = Z - m
    b = np.linalg.solve(A.T @ A + penalite * len(A) * np.eye(A.shape[1]), A.T @ (Y - Y.mean(0)))
    return lambda Q: ((Q - m) @ b + Y.mean(0)).argmax(1)


# La pénalité est choisie sur les 2 000 images de réglage, jamais sur le test.
def entrainer(voir, X=IMAGES[APP], y=ARTICLE[APP]):
    Z, V = voir(X), voir(IMAGES[REG])
    L = [0.0001, 0.001, 0.01, 0.1]
    r = [np.mean(classer(Z, y, a)(V) == ARTICLE[REG]) for a in L]
    a = L[int(np.argmax(r))]
    h = classer(Z, y, a)
    return (lambda X: h(voir(X))), Z.shape[1], a


# Pousser l'image de d colonnes vers la droite ; du noir entre à gauche.
def decaler(X, d):
    S = np.zeros_like(X)
    S[:, :, d:] = X[:, :, :X.shape[2] - d]
    return S


def juste(h, X, y):
    return 100 * np.mean(h(X) == y)


def ligne(v, k=0):
    return " ".join(f(a, k) for a in v)


def partie1():
    x = np.array([[0, 0, 1, 1, 1]] * 5) * 1.0
    for nom, w in (("vertical", VERTICAL), ("horizontal", HORIZONTAL)):
        print(f"image 5 x 5, filtre {nom} : " + " | ".join(ligne(l) for l in convolution(x[None], w)[0]))
    for nom, l in (("ligne", [0, 0, 0, 1, 1, 0, 0, 0]), ("ligne décalée", [0, 0, 0, 0, 1, 1, 0, 0])):
        s = convolution(np.array(l, float).reshape(1, 1, 8), np.array([[-1, 0, 1.0]]))[0, 0]
        print(f"{nom} : réponse {ligne(s)} ; somme des positifs {f(np.maximum(s, 0).sum(), 0)}, maximum {f(s.max(), 0)}")


# Quels bords dans quels articles ? Part des bords verticaux dans l'énergie (somme des carrés) des deux réponses.
def partie2():
    v, h = (np.sum(convolution(IMAGES[APP], w)**2, axis=(1, 2)) for w in (VERTICAL, HORIZONTAL))
    for c, nom in enumerate(CLASSES):
        i = ARTICLE[APP] == c
        print(f"{nom} : {i.sum()} images, part des bords verticaux {f(100 * np.mean(v[i] / (v[i] + h[i])), 1)} %")


def partie3():
    for n, k, p, s in ((5, 3, 0, 1), (28, 3, 0, 1), (28, 3, 1, 1), (28, 5, 2, 1), (28, 3, 1, 2), (28, 2, 0, 2)):
        print(f"image {n}, filtre {k}, marge {p}, pas {s} : sortie {(n + 2 * p - k) // s + 1}")
    print(f"de 28 x 28 à 26 x 26 : couche dense {28 * 28 * 26 * 26 + 26 * 26} poids, un filtre 3 x 3 {3 * 3 + 1} poids")


# Décaler l'image, ou décaler la réponse : c'est la même chose. Images posées sur un fond noir de 40 x 40, pour ne rien perdre.
def partie4():
    X = np.zeros((4000, 40, 40))
    X[:, 6:34, 6:34] = IMAGES[TEST]
    S, D = convolution(X, VERTICAL), convolution(decaler(X, 3), VERTICAL)
    print(f"filtrer puis décaler, décaler puis filtrer : plus grand écart {f(np.abs(decaler(S, 3) - D).max(), 6)}")
    print(f"moyenne des réponses positives : plus grand écart {f(np.abs(np.maximum(S, 0).mean((1, 2)) - np.maximum(D, 0).mean((1, 2))).max(), 6)}")
    for d in (1, 2, 3, 4):
        print(f"image et image décalée de {d} : corrélation des points {f(np.mean([np.corrcoef(a.ravel(), b.ravel())[0, 1] for a, b in zip(X, decaler(X, d))]))}")


# Apprendre un filtre = une régression. Chaque carré 3 x 3 est une observation, ses neuf points sont les variables, la réponse est y.
def partie5():
    for n in (1, 20):
        X = IMAGES[:n]
        Z = np.column_stack([X[:, a:a + 26, b:b + 26].ravel() for a in range(3) for b in range(3)])
        y = convolution(X, VERTICAL).ravel() + 0.5 * normales(7250, 676 * n)
        V = np.linalg.inv(Z.T @ Z)
        w = V @ (Z.T @ y)
        s = np.sqrt(np.sum((y - Z @ w)**2) / (len(y) - 9) * np.diag(V))
        print(f"{n} image(s), {len(y)} carrés : filtre " + " | ".join(ligne(w[j:j + 3], 2) for j in (0, 3, 6)) + f" ; erreurs types de {f(s.min(), 3)} à {f(s.max(), 3)}")


def partie6():
    for nom, voir in (("points bruts", pixels), ("moyennes de carrés 4 x 4, sans filtre", carres), ("quatre filtres, puis moyennes 4 x 4", traits)):
        h, p, a = entrainer(voir)
        r = h(IMAGES[TEST]) == ARTICLE[TEST]
        print(f"{nom} : {p} variables, pénalité {f(a, 4)}, justes au test {f(100 * r.mean(), 1)} %")
        print("   " + ", ".join(f"{c} {f(100 * r[ARTICLE[TEST] == j].mean(), 0)}" for j, c in enumerate(CLASSES)))


# Les images de test sont poussées vers la droite. Les modèles, eux, ne changent pas.
def partie7():
    for nom, voir in (("points bruts", pixels), ("filtres, moyennes 4 x 4", traits), ("filtres, moyennes 13 x 13", lambda X: traits(X, k=13))):
        h = entrainer(voir)[0]
        print(f"{nom}, décalage 0 1 2 3 4 : " + ligne([juste(h, decaler(IMAGES[TEST], d), ARTICLE[TEST]) for d in range(5)], 1))


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
