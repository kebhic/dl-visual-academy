# ============================================================================================
#  Module 7, séance 7.4 — Apprendre avec peu d'images
#  Réutiliser un réseau déjà entraîné sur d'autres articles : on garde ses étages, on ne réestime que la dernière couche
#  Partie 1 : nombres inventés ; 2 à 7 : images RÉELLES (Fashion-MNIST, Zalando, 2017) ; le déplacement des objets est SIMULÉ
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m7s04.py        toutes les parties (quelques minutes) ;   python tp_m7s04.py 3    une seule partie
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


# Trois expériences. Dans chacune, le réseau source a appris certains articles ; les articles « cible » ne lui ont jamais été montrés.
CIBLES = {"A": [0, 5, 8, 9], "B": [2, 3, 4, 6, 9], "C": [1, 3, 4, 7, 8]}


# Déplacer les objets : chaque image est poussée au hasard, de 0 à 5 points, dans les deux sens. Du noir entre par les bords.
def pousser(X, graine, m=5):
    n = len(X)
    d = np.floor((2 * m + 1) * uniformes(graine, 2 * n)).astype(int).reshape(n, 2) - m
    A, S, i = X.reshape(n, 28, 28), np.zeros((n, 28 * 28)), np.arange(28)
    for a in range(-m, m + 1):
        for b in range(-m, m + 1):
            q = np.where((d[:, 0] == a) & (d[:, 1] == b))[0]
            if len(q):
                Z = np.zeros((len(q), 28, 28))
                Z[:, max(a, 0):28 + min(a, 0), max(b, 0):28 + min(b, 0)] = A[q, max(-a, 0):28 + min(-a, 0), max(-b, 0):28 + min(-b, 0)]
                S[q] = Z.reshape(len(q), -1)
    return S


# Où lire dans l'image ? Image : c tableaux de n x n points, mis bout à bout. Une ligne par position du filtre (ou du carré 2 x 2), une colonne par point lu.
def lire_conv(n, c, k=3):
    p = np.arange(n - k + 1)
    base = (p[:, None] * n + p).ravel()
    return np.stack([base + t * n * n + a * n + b for t in range(c) for a in range(k) for b in range(k)], 1)


def lire_carres(n, c):
    p = np.arange(n // 2) * 2
    base = np.concatenate([(p[:, None] * n + p).ravel() + t * n * n for t in range(c)])
    return np.stack([base, base + 1, base + n, base + n + 1], 1)


# Le réseau source : trois étages (16, 32, 64 filtres), puis le maximum de chacun des 64 derniers tableaux. Une image devient 64 traits.
PLAN = ((28, 1, 16), (13, 16, 32), (5, 32, 64))  # taille des tableaux lus, leur nombre, nombre de filtres


def reseau_appris(nom):
    with open("sources.csv", encoding="utf-8") as h:
        L = [l.split(",") for l in h.read().split()[1:]]
    M = []
    for j, (n, e, s) in enumerate(PLAN, 1):
        v = np.array([float(p) for r, c, p in L if r == nom and c == str(j)])
        M.append((v[:9 * e * s].reshape(s, 9 * e).T, v[9 * e * s:]))
    return M


# Le témoin : le même réseau, jamais entraîné (poids au hasard).
def reseau_hasard(graine=7400):
    N, M, i = normales(graine, 25000), [], 0
    for n, e, s in PLAN:
        M.append((N[i:i + 9 * e * s].reshape(s, 9 * e).T * np.sqrt(2 / (9 * e)), np.zeros(s)))
        i += 9 * e * s
    return M


def traits(M, X):
    L = []
    for i in range(0, len(X), 500):
        Z = X[i:i + 500]
        for j, (n, e, s) in enumerate(PLAN):
            Z = np.maximum(Z[:, lire_conv(n, e)] @ M[j][0] + M[j][1], 0).transpose(0, 2, 1)  # images x filtres x positions
            Z = Z.reshape(len(Z), -1)[:, lire_carres(n - 2, s)].max(2) if j < 2 else Z.max(2)
        L.append(Z)
    return np.vstack(L)


# La dernière couche : une régression pénalisée par classe (séance 7.2). La pénalité est choisie en laissant une image de côté, chacune à son tour.
def derniere_couche(Z, y, K, L=10.0**np.arange(-6, 2)):
    n, m, Y = len(Z), Z.mean(0), (y[:, None] == np.arange(K)) * 1.0
    A, q = Z - m, Y.mean(0)
    v, U = np.linalg.eigh(A @ A.T)
    v = np.maximum(v, 0)
    r = []
    for l in L * v.max():
        H = (U * (v / (v + l))) @ U.T + 1 / n  # la matrice « chapeau » : prévisions = H y
        r.append(np.sum(((Y - H @ Y) / (1 - np.diag(H))[:, None])**2))
    l = L[int(np.argmin(r))] * v.max()
    b = A.T @ (U @ ((U.T @ (Y - q)) / (v + l)[:, None]))
    return lambda Q: ((Q - m) @ b + q).argmax(1)


# Vingt tirages : k images étiquetées par classe, prises au hasard. Rend une liste de numéros d'images.
def tirages(cible, k, graine=7410, fois=20):
    y, L = ARTICLE[:8000], []
    U = uniformes(graine, 8000 * fois).reshape(fois, 8000)
    for t in range(fois):
        ordre = np.argsort(U[t])
        L.append(np.concatenate([ordre[y[ordre] == c][:k] for c in cible]))
    return L


# Le taux de réussite, pour chaque tirage, d'un modèle linéaire posé sur les variables Z.
def essais(Z, nom, k, fois=20):
    cible = CIBLES[nom]
    ou = np.where(np.isin(ARTICLE, cible) & (np.arange(12000) >= 8000))[0]
    vrai, y, r = np.searchsorted(cible, ARTICLE[ou]), np.repeat(np.arange(len(cible)), k), []
    for i in tirages(cible, k, fois=fois):
        r.append(100 * np.mean(derniere_couche(Z[i], y, len(cible))(Z[ou]) == vrai))
    return np.array(r)


POUSSEES = pousser(POINTS, 7405)
deja = {}


def variables(quoi, nom, X, cle):  # ne calculer les traits qu'une fois
    if quoi == "points":
        return X
    c = (quoi, nom if quoi == "appris" else "", cle)
    if c not in deja:
        deja[c] = traits(reseau_appris(nom) if quoi == "appris" else reseau_hasard(), X)
    return deja[c]


def ligne(v, k=0):
    return " ".join(f(a, k) for a in v)


# Un tableau : trois jeux de variables, cinq nombres d'étiquettes.
def tableau(X, cle, K=(5, 10, 20, 50, 100)):
    print("étiquettes par classe : " + " ".join(map(str, K)))
    for quoi in ("points", "hasard", "appris"):
        r = [essais(variables(quoi, "A", X, cle), "A", k) for k in K]
        print(f"{quoi} : moyenne {ligne([a.mean() for a in r], 1)} ; écart type {ligne([a.std() for a in r], 1)}")


def partie1():
    z, y = np.array([1, 2, 4, 5.0]), np.array([0, 0, 1, 1.0])
    for l in (0, 5):
        a = z - z.mean()
        p = np.sum(a * (y - y.mean())) / (np.sum(a * a) + l)
        c = y.mean() - p * z.mean()
        print(f"pénalité {l} : pente {f(p)}, constante {f(c)}, prévision pour z = 3.5 : {f(c + p * 3.5)}")
    e, h = 0 - (-0.4 + 0.3 * 1), 1 / 4 + 4 / 10
    print(f"image 1 laissée de côté : erreur ordinaire {f(e)}, poids h {f(h)}, erreur sans elle {f(e / (1 - h), 3)}")


def partie2():
    M = reseau_appris("A")
    n = [W.size + b.size for W, b in M]
    print(f"poids gardés, par étage : {ligne(n)} ; en tout {sum(n)} ; traits par image : 64")
    print(f"poids réestimés pour 4 classes : {4 * 65}")
    for nom, cible in CIBLES.items():
        print(f"expérience {nom}, articles nouveaux : " + ", ".join(CLASSES[c] for c in cible))


def partie3():
    tableau(POINTS, "centrées")


def partie4():
    tableau(POUSSEES, "poussées")


# Multiplier ses images : quatre copies poussées de chaque image étiquetée.
def partie5():
    M, cible = reseau_appris("A"), CIBLES["A"]
    Z = variables("appris", "A", POUSSEES, "poussées")
    ou = np.where(np.isin(ARTICLE, cible) & (np.arange(12000) >= 8000))[0]
    vrai = np.searchsorted(cible, ARTICLE[ou])
    for k in (5, 10, 20):
        r = []
        for t, i in enumerate(tirages(cible, k)):
            C = traits(M, pousser(POUSSEES[np.tile(i, 4)], 7420000 + 1000 * k + 37 * t, 3))
            r.append(100 * np.mean(derniere_couche(np.vstack([Z[i], C]), np.tile(np.repeat(np.arange(4), k), 5), 4)(Z[ou]) == vrai))
        print(f"{k} étiquettes par classe, avec quatre copies poussées : moyenne {f(np.mean(r), 1)}, écart type {f(np.std(r), 1)}")


def partie6():
    for nom in "ABC":
        for cle, X in (("centrées", POINTS), ("poussées", POUSSEES)):
            print(f"expérience {nom}, images {cle}, 20 étiquettes : points, hasard, appris " + ligne([essais(variables(q, nom, X, cle), nom, 20).mean() for q in ("points", "hasard", "appris")], 1))


def partie7():
    for k in (5, 20):
        a, b = (essais(variables(q, "A", POUSSEES, "poussées"), "A", k) for q in ("points", "appris"))
        print(f"{k} étiquettes, vingt tirages : points de {f(a.min(), 1)} à {f(a.max(), 1)}, appris de {f(b.min(), 1)} à {f(b.max(), 1)} ; appris gagne {np.sum(b > a)} fois sur 20")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
