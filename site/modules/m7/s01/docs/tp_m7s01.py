# ============================================================================================
#  Module 7, séance 7.1 — Une image est un tableau
#  Lire une image comme des nombres : moyenne, contraste, distance, voisins, résolution, composantes principales
#  Partie 1 : nombres inventés ; 2, 4, 5, 6, 7 : images RÉELLES (Fashion-MNIST, Zalando, 2017) ; 3 : comptage ; 5 : éclairage SIMULÉ
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m7s01.py        toutes les parties (moins d'une minute) ;   python tp_m7s01.py 3    une seule partie
# ============================================================================================
import gzip
import sys
import numpy as np


def f(v, k=2):
    v = 0.0 if abs(v) < 0.5 * 10.0**-k else v
    return f"{v:.{k}f}"


# Les images, une par ligne : 12 000 articles de mode, 28 x 28 points, de 0 (noir) à 1 (blanc), rangés ligne après ligne. 6 000 pour apprendre, 2 000 pour régler, 4 000 pour tester.
CLASSES = ("t-shirt", "pantalon", "pull", "robe", "manteau", "sandale", "chemise", "basket", "sac", "bottine")
octets = np.frombuffer(gzip.open("articles.gz").read(), np.uint8).reshape(12000, 785)
ARTICLE, POINTS = octets[:, 0].astype(int), octets[:, 1:] / 255
APP, REG, TEST = slice(0, 6000), slice(6000, 8000), slice(8000, 12000)


# Moyenne et contraste (écart type des points) de chaque image ; et l'image centrée réduite.
def moyenne(X):
    return X.mean(1)


def contraste(X):
    return np.sqrt(np.mean((X - X.mean(1, keepdims=True))**2, axis=1))


def reduire(X):
    return (X - moyenne(X)[:, None]) / contraste(X)[:, None]


# Distances au carré entre chaque ligne de A et chaque ligne de B : |a|2 + |b|2 - 2 a.b
def distances(A, B):
    return np.sum(A**2, axis=1)[:, None] + np.sum(B**2, axis=1)[None] - 2 * A @ B.T


# L'article moyen de chaque classe ; une image reçoit la classe de l'article moyen le plus proche.
def articles_moyens(X, y):
    return np.array([X[y == c].mean(0) for c in range(10)])


def par_moyenne(X, y, Q):
    return distances(Q, articles_moyens(X, y)).argmin(1)


# Les k plus proches voisins : ils votent. À égalité de voix, la plus petite classe.
def par_voisins(X, y, Q, k=5):
    v = y[np.argsort(distances(Q, X), axis=1, kind="stable")[:, :k]]
    return np.array([(v == c).sum(1) for c in range(10)]).argmax(0)


def juste(r, ou=TEST):
    return 100 * np.mean(r == ARTICLE[ou])


# Baisser la résolution : la moyenne de chaque carré k x k.
def reduire_taille(X, k):
    n = 28 // k
    return X.reshape(len(X), n, k, n, k).mean((2, 4)).reshape(len(X), n * n)


# Composantes principales : les directions où les images varient le plus. Rend la moyenne, les directions (en colonnes) et les variances.
def composantes(X):
    m = X.mean(0)
    v, U = np.linalg.eigh((X - m).T @ (X - m) / len(X))
    return m, U[:, ::-1], v[::-1]


def ligne(v, k=0):
    return " ".join(f(a, k) for a in v)


def partie1():
    A, B, C = np.tile([2, 2, 6, 6.0], 4), np.tile([1, 1, 3, 3.0], 4), np.full(16, 4.0)
    for nom, x in (("A", A), ("B, moins éclairée", B), ("C, toute grise", C)):
        print(f"image {nom} : moyenne {f(x.mean(), 0)}, contraste {f(contraste(x[None])[0], 0)}")
    print("A réduite, une ligne : " + ligne(reduire(A[None])[0, :4]) + " ; B réduite, une ligne : " + ligne(reduire(B[None])[0, :4]))
    d = lambda a, b: np.sqrt(distances(a[None], b[None])[0, 0])
    print(f"distance de A à B {f(d(A, B))} ; de A à C {f(d(A, C))} ; de A réduite à B réduite {f(d(reduire(A[None])[0], reduire(B[None])[0]))}")
    for nom, c in (("rouge", (255, 0, 0)), ("vert", (0, 255, 0)), ("bleu", (0, 0, 255)), ("jaune", (255, 255, 0))):
        print(f"{nom} : gris {f(np.dot((0.299, 0.587, 0.114), c), 0)}")


def partie2():
    X, y = POINTS[APP], ARTICLE[APP]
    for c, nom in enumerate(CLASSES):
        Z = X[y == c]
        print(f"{nom} : moyenne {f(moyenne(Z).mean())}, contraste {f(contraste(Z).mean())}, points noirs {f(100 * np.mean(Z == 0), 0)} %")


def partie3():
    for nom, h, l, c in (("article de mode", 28, 28, 1), ("vignette en couleurs", 224, 224, 3), ("photo de téléphone", 3000, 4000, 3)):
        print(f"{nom} : {h} x {l} points, {c} tableau(x), {h * l * c} nombres, {f(h * l * c / 1e6, 3)} Mo")


def partie4():
    X, y = POINTS[APP], ARTICLE[APP]
    print(f"article moyen le plus proche : justes au test {f(juste(par_moyenne(X, y, POINTS[TEST])), 1)} %")
    L = (1, 3, 5, 10, 20)
    r = [juste(par_voisins(X, y, POINTS[REG], k), REG) for k in L]
    print("voisins 1 3 5 10 20, justes au réglage : " + ligne(r, 1) + f" ; choix {L[int(np.argmax(r))]}")
    k = L[int(np.argmax(r))]
    r = par_voisins(X, y, POINTS[TEST], k)
    print(f"{k} voisins : justes au test {f(juste(r), 1)} %")
    print("   " + ", ".join(f"{c} {f(100 * np.mean(r[ARTICLE[TEST] == j] == j), 0)}" for j, c in enumerate(CLASSES)))


# Un autre éclairage : chaque point est multiplié par a, puis augmenté de b. Seules les images de test changent.
def partie5():
    X, y = POINTS[APP], ARTICLE[APP]
    for a, b in ((1, 0), (0.5, 0), (0.25, 0), (0.5, 0.5)):
        Q = a * POINTS[TEST] + b
        r = [par_voisins(X, y, Q), par_voisins(reduire(X), y, reduire(Q))]
        print(f"point x {f(a)} + {f(b)} : points bruts {f(juste(r[0]), 1)} % ; images réduites {f(juste(r[1]), 1)} %")


def partie6():
    X, y = POINTS[APP], ARTICLE[APP]
    for k in (1, 2, 4, 7, 14, 28):
        print(f"{28 // k} x {28 // k} points, {(28 // k)**2} nombres : justes au test {f(juste(par_voisins(reduire_taille(X, k), y, reduire_taille(POINTS[TEST], k))), 1)} %")


def partie7():
    X, y = POINTS[APP], ARTICLE[APP]
    m, U, v = composantes(X)
    p = 100 * np.cumsum(v) / v.sum()
    print("composantes pour 50 80 90 95 % de la variance : " + " ".join(str(int(np.sum(p < s)) + 1) for s in (50, 80, 90, 95)))
    for q in (2, 5, 10, 20, 50, 100):
        Z = [(A - m) @ U[:, :q] for A in (X, POINTS[TEST])]
        print(f"{q} composantes : {f(p[q - 1], 1)} % de la variance, justes au test {f(juste(par_voisins(Z[0], y, Z[1])), 1)} %")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
