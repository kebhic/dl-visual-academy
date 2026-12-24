# ============================================================================================
#  Module 7, séance 7.3 — Un réseau qui voit
#  Un réseau à convolutions écrit à la main : le calcul avant, la rétropropagation, l'apprentissage, puis la comparaison avec un logit et un réseau dense
#  Partie 1 : nombres inventés ; 2 : comptage ; 3 à 7 : images RÉELLES (Fashion-MNIST, Zalando, 2017)
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m7s03.py        toutes les parties (quelques minutes) ;   python tp_m7s03.py 3    une seule partie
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


# Les images, une par ligne : 12 000 articles de mode, 28 x 28 points, de 0 (noir) à 1 (blanc), rangés ligne après ligne. 6 000 pour apprendre, 2 000 pour régler, 4 000 pour tester.
CLASSES = ("t-shirt", "pantalon", "pull", "robe", "manteau", "sandale", "chemise", "basket", "sac", "bottine")
octets = np.frombuffer(gzip.open("articles.gz").read(), np.uint8).reshape(12000, 785)
ARTICLE, POINTS = octets[:, 0].astype(int), octets[:, 1:] / 255
APP, REG, TEST = slice(0, 6000), slice(6000, 8000), slice(8000, 12000)


# Où lire dans l'image ? Image : c tableaux de n x n points, mis bout à bout. Une ligne par position du filtre (ou du carré 2 x 2), une colonne par point lu.
def lire_conv(n, c, k=3):
    p = np.arange(n - k + 1)
    base = (p[:, None] * n + p).ravel()
    return np.stack([base + t * n * n + a * n + b for t in range(c) for a in range(k) for b in range(k)], 1)


def lire_carres(n, c):
    p = np.arange(n // 2) * 2
    base = np.concatenate([(p[:, None] * n + p).ravel() + t * n * n for t in range(c)])
    return np.stack([base, base + 1, base + n, base + n + 1], 1)


# Une couche : son type, où elle lit, ses poids W (entrées x sorties) et ses constantes b. Poids de départ : normales x racine(2 / entrées).
def construire(plan, graine):
    N, M, i = normales(graine, 90000), [], 0
    for nom, *q in plan:
        c = {"nom": nom}
        if nom == "conv":
            n, e, s = q
            c["lire"], e = lire_conv(n, e), 9 * e
        elif nom == "max":
            c["lire"] = lire_carres(*q)
        elif nom == "dense":
            e, s = q
        if nom in ("conv", "dense"):
            c["W"], c["b"], i = N[i:i + e * s].reshape(s, e).T * np.sqrt(2 / e), np.zeros(s), i + e * s
        M.append(c)
    return M


# Le calcul avant. Chaque couche garde ce qu'il faudra pour revenir.
def avant(M, X):
    for c in M:
        if c["nom"] == "conv":
            c["P"] = X[:, c["lire"]]
            X = (c["P"] @ c["W"] + c["b"]).transpose(0, 2, 1).reshape(len(X), -1)
        elif c["nom"] == "relu":
            c["actif"] = X > 0
            X = X * c["actif"]
        elif c["nom"] == "max":
            Q = X[:, c["lire"]]
            c["quel"], c["taille"] = Q.argmax(2), X.shape
            X = Q.max(2)
        else:
            c["P"] = X
            X = X @ c["W"] + c["b"]
    return X


# Le retour : D est la dérivée de la perte par rapport à la sortie de la couche. On note les dérivées des poids, puis on remonte.
def arriere(M, D):
    for j in reversed(range(len(M))):
        c = M[j]
        if c["nom"] == "conv":
            n, p, K = c["P"].shape
            D = D.reshape(n, -1, p).transpose(0, 2, 1).reshape(n * p, -1)
            c["dW"], c["db"] = c["P"].reshape(n * p, K).T @ D, D.sum(0)
            if j > 0:
                Q, D = (D @ c["W"].T).reshape(n, p, K), np.zeros((n, c["lire"].max() + 1))
                for k in range(K):
                    D[:, c["lire"][:, k]] += Q[:, :, k]
        elif c["nom"] == "relu":
            D = D * c["actif"]
        elif c["nom"] == "max":
            Q, D = D, np.zeros(c["taille"])
            for k in range(4):
                D[:, c["lire"][:, k]] = Q * (c["quel"] == k)
        else:
            c["dW"], c["db"], D = c["P"].T @ D, D.sum(0), D @ c["W"].T


# Dix scores -> dix probabilités (softmax) -> la perte : moins le logarithme de la probabilité de la bonne classe. Rend aussi la dérivée.
def perte(S, y):
    E = np.exp(S - S.max(1, keepdims=True))
    p = E / E.sum(1, keepdims=True)
    return -np.mean(np.log(p[np.arange(len(y)), y])), (p - (y[:, None] == np.arange(10))) / len(y)


def prevoir(M, X):
    return np.concatenate([avant(M, X[i:i + 1000]).argmax(1) for i in range(0, len(X), 1000)])


def juste(M, X, ou):
    return 100 * np.mean(prevoir(M, X[ou]) == ARTICLE[ou])


# L'apprentissage : douze passages, paquets de 100 images, optimiseur Adam (séance 1.5), pas qui diminue. Rend le réseau et son histoire.
def entrainer(plan, X=POINTS, graine=7300, passages=12, pas=0.01):
    M, h, t = construire(plan, graine), [], 0
    A = [(c, a) for c in M if "W" in c for a in ("W", "b")]
    m, v = [np.zeros_like(c[a]) for c, a in A], [np.zeros_like(c[a]) for c, a in A]
    U = uniformes(graine + 730000, 6000 * passages).reshape(passages, 6000)
    for e in range(passages):
        ordre, L = np.argsort(U[e]), 0
        for i in range(0, 6000, 100):
            q, t = ordre[i:i + 100], t + 1
            l, D = perte(avant(M, X[q]), ARTICLE[q])
            arriere(M, D)
            L += l / 60
            for k, (c, a) in enumerate(A):
                d = c["d" + a]
                m[k], v[k] = 0.9 * m[k] + 0.1 * d, 0.999 * v[k] + 0.001 * d**2
                c[a] = c[a] - pas * (1 - e / passages) * (m[k] / (1 - 0.9**t)) / (np.sqrt(v[k] / (1 - 0.999**t)) + 1e-8)
        h.append((L, juste(M, X, REG)))
    return M, h


# Les trois réseaux : un logit (une couche), un réseau dense (une couche cachée de 100 neurones), un réseau à convolutions.
LOGIT = [("dense", 784, 10)]
DENSE = [("dense", 784, 100), ("relu",), ("dense", 100, 10)]
CONV = [("conv", 28, 1, 8), ("relu",), ("max", 26, 8), ("conv", 13, 8, 16), ("relu",), ("max", 11, 16), ("dense", 400, 10)]
MELANGE = np.arange(784) * 295 % 784  # les points, mélangés de la même façon dans toutes les images (séance 7.1)
deja = {}


def reseau(nom, plan, X=POINTS):  # n'entraîner chaque réseau qu'une fois
    if nom not in deja:
        deja[nom] = entrainer(plan, X)
    return deja[nom]


def nombre_poids(M):
    return sum(c["W"].size + c["b"].size for c in M if "W" in c)


def decaler(X, d):
    S = np.zeros((len(X), 28, 28))
    S[:, :, d:] = X.reshape(-1, 28, 28)[:, :, :28 - d]
    return S.reshape(-1, 784)


def ligne(v, k=0):
    return " ".join(f(a, k) for a in v)


def partie1():
    x, w, v, y = np.array([0, 2, 1.0]), np.array([1, 0.5]), 2.0, 4.0
    for tour in ("départ", "après un pas"):
        s = np.array([w @ x[:2], w @ x[1:]])
        k = s.argmax()
        r = v * s[k] - y
        print(f"{tour} : réponses {ligne(s, 2)}, maximum {f(s[k])}, sortie {f(v * s[k])}, perte {f(r**2 / 2, 3)}")
        dw, dv = r * v * x[k:k + 2], r * s[k]
        print(f"   dérivées : filtre {ligne(dw, 2)}, dernier poids {f(dv)}")
        w, v = w - 0.01 * dw, v - 0.01 * dv


def partie2():
    M = construire(CONV, 7300)
    X = POINTS[:1]
    print("entrée : 1 tableau de 28 x 28, 784 nombres")
    for c, t in zip(M, ("8 tableaux de 26 x 26", "", "8 tableaux de 13 x 13", "16 tableaux de 11 x 11", "", "16 tableaux de 5 x 5", "10 scores")):
        X = avant([c], X)
        if t:
            print(f"{c['nom']} : {t}, {X.shape[1]} nombres, {nombre_poids([c])} poids")
    print(f"poids en tout : convolutions {nombre_poids(M)}, logit {nombre_poids(construire(LOGIT, 1))}, dense {nombre_poids(construire(DENSE, 1))}")


# La rétropropagation est-elle juste ? On bouge un poids d'un cheveu, et l'on regarde la perte bouger. Un cheveu vraiment fin (un dix-millionième) : le maximum a des coins.
def partie3():
    M, X, y = construire(CONV, 7300), POINTS[:20], ARTICLE[:20]
    arriere(M, perte(avant(M, X), y)[1])
    for j, nom in ((0, "première convolution"), (3, "deuxième convolution"), (6, "couche dense")):
        W, r = M[j]["W"], []
        for i in (1, 4, 7):
            d = M[j]["dW"][i, 2]
            W[i, 2] += 1e-7
            haut = perte(avant(M, X), y)[0]
            W[i, 2] -= 2e-7
            bas = perte(avant(M, X), y)[0]
            W[i, 2] += 1e-7
            r.append((d, (haut - bas) / 2e-7))
        print(f"{nom} : rétropropagation {ligne([a for a, b in r], 5)} ; en bougeant le poids {ligne([b for a, b in r], 5)}")


def partie4():
    M, h = reseau("conv", CONV)
    for e, (l, r) in enumerate(h, 1):
        print(f"passage {e} : perte {f(l, 3)}, justes au réglage {f(r, 1)} %")
    print(f"justes : apprentissage {f(juste(M, POINTS, APP), 1)} %, test {f(juste(M, POINTS, TEST), 1)} %")


def partie5():
    for nom, plan in (("logit", LOGIT), ("dense", DENSE), ("conv", CONV)):
        M, h = reseau(nom, plan)
        print(f"{nom} : {nombre_poids(M)} poids, justes : apprentissage {f(juste(M, POINTS, APP), 1)} %, réglage {f(h[-1][1], 1)} %, test {f(juste(M, POINTS, TEST), 1)} %")
    r = prevoir(M, POINTS[TEST]) == ARTICLE[TEST]
    print("conv, par classe : " + ", ".join(f"{c} {f(100 * np.mean(r[ARTICLE[TEST] == j]), 0)}" for j, c in enumerate(CLASSES)))


# Deux épreuves : pousser les images de test ; mélanger les points partout, puis tout réapprendre.
def partie6():
    for nom, plan in (("logit", LOGIT), ("dense", DENSE), ("conv", CONV)):
        M = reseau(nom, plan)[0]
        print(f"{nom}, décalage 0 1 2 3 4 : " + ligne([100 * np.mean(prevoir(M, decaler(POINTS[TEST], d)) == ARTICLE[TEST]) for d in range(5)], 1))
    X = POINTS[:, MELANGE]
    for nom, plan in (("dense", DENSE), ("conv", CONV)):
        print(f"{nom}, points mélangés : justes au test {f(juste(reseau(nom + ' mélangé', plan, X)[0], X, TEST), 1)} %")


# Regarder les huit premiers filtres : leurs neuf poids, puis ce que l'on perd si l'on éteint le filtre.
def partie7():
    M = reseau("conv", CONV)[0]
    W, b, r = M[0]["W"].copy(), M[0]["b"].copy(), juste(M, POINTS, TEST)
    for j in range(8):
        M[0]["W"], M[0]["b"] = W * (np.arange(8) != j), b * (np.arange(8) != j)
        print(f"filtre {j + 1} : " + " | ".join(ligne(W[k:k + 3, j], 2) for k in (0, 3, 6)) + f" ; éteint : {f(juste(M, POINTS, TEST) - r, 1)} points")
    M[0]["W"], M[0]["b"] = W, b


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
