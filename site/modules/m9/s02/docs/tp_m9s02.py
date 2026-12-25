# ============================================================================================
#  Module 9, séance 9.2 — Ce qui ne ressemble à rien
#  Repérer un cas étrange : la distance à la moyenne, ou l'erreur d'une copie (composantes principales, autoencodeur)
#  Partie 1 : nombres inventés ; 2 à 4 : images RÉELLES (Fashion-MNIST) ; 5, 6 : crédits RÉELS ; 7 : données RÉELLES (Banque mondiale)
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m9s02.py        toutes les parties (une demi-minute) ;   python tp_m9s02.py 3    une seule partie
# ============================================================================================
import csv
import gzip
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


# Les images de la séance 7.1 : 12 000 articles de mode. On réduit 28 x 28 points à 14 x 14, en faisant la moyenne de quatre points voisins.
octets = np.frombuffer(gzip.open("articles.gz").read(), np.uint8).reshape(12000, 785)
ARTICLE, GRAND = octets[:, 0].astype(int), octets[:, 1:] / 255
IMAGES = GRAND.reshape(12000, 14, 2, 14, 2).mean((2, 4)).reshape(12000, 196)
NOMS = ["t-shirt", "pantalon", "pull", "robe", "manteau", "sandale", "chemise", "basket", "sac", "bottine"]


# Les composantes principales : les d directions qui gardent le plus. Résumer : projeter ; reconstruire : revenir.
def composantes(A, d):
    m = A.mean(0)
    C = (A - m).T @ (A - m)
    return m, np.linalg.eigh(C)[1][:, ::-1][:, :d]


def projeter(X, m, V):
    return m + (X - m) @ V @ V.T


# L'autoencodeur : p nombres -> H neurones -> d nombres (le code) -> H neurones -> p nombres. Sans couche courbe si H = 0.
def coder(X, m, W):
    h = X - m
    return h @ W[0] + W[1] if len(W) == 4 else np.tanh(h @ W[0] + W[1]) @ W[2] + W[3]


def decoder(z, m, W):
    return m + (z @ W[2] + W[3] if len(W) == 4 else np.tanh(z @ W[4] + W[5]) @ W[6] + W[7])


# Apprendre : montrer des images, comparer la copie à l'original, corriger les poids (Adam, pas décroissant).
def autoencodeur(A, d, graine, H=64, tours=2000, lot=64, pas=0.005, m=None):
    m = A.mean(0) if m is None else m
    n, p = A.shape
    tailles = [(p, d), (d, p)] if H == 0 else [(p, H), (H, d), (d, H), (H, p)]
    g, W = normales(uniformes(graine, sum(a * b + a * b % 2 for a, b in tailles))), []
    for a, b in tailles:
        W += [g[:a * b].reshape(a, b) / np.sqrt(a), np.zeros(b)]
        g = g[a * b + a * b % 2:]
    U = np.floor(n * uniformes(graine + 500000, lot * tours)).astype(int).reshape(tours, lot)
    M, V = [0 * w for w in W], [0 * w for w in W]
    for i in range(tours):
        couches = [A[U[i]] - m]
        for j in range(len(W) // 2):
            s = couches[-1] @ W[2 * j] + W[2 * j + 1]
            couches.append(np.tanh(s) if H > 0 and j in (0, 2) else s)
        e, G = 2 * (couches[-1] - couches[0]) / lot, [None] * len(W)
        for j in range(len(W) // 2 - 1, -1, -1):  # la rétropropagation, de la sortie vers l'entrée
            G[2 * j], G[2 * j + 1] = couches[j].T @ e, e.sum(0)
            e = e @ W[2 * j].T
            if H > 0 and j in (1, 3):
                e = e * (1 - couches[j]**2)
        for j in range(len(W)):
            M[j], V[j] = 0.9 * M[j] + 0.1 * G[j], 0.999 * V[j] + 0.001 * G[j]**2
            W[j] = W[j] - pas * (1 - i / tours) * (M[j] / (1 - 0.9**(i + 1))) / (np.sqrt(V[j] / (1 - 0.999**(i + 1))) + 1e-8)
    return m, W


# Trois scores d'étrangeté : la distance au carré à la moyenne ; l'erreur de la copie, par composantes principales ou par autoencodeur.
def distance(A, X):
    return np.sum((X - A.mean(0))**2, 1)


def erreur_composantes(A, X, d):
    m, V = composantes(A, d)
    return np.sum((X - projeter(X, m, V))**2, 1)


def erreur_reseau(A, X, d, graine, H=64):
    m, W = autoencodeur(A, d, graine, H=H)
    return np.sum((X - decoder(coder(X, m, W), m, W))**2, 1)


# L'aire sous la courbe : la chance qu'un cas étrange ait un score plus haut qu'un cas ordinaire (0,5 : pile ou face).
def aire(score, etrange):
    r = np.empty(len(score))
    r[np.argsort(score, kind="stable")] = np.arange(1, len(score) + 1)
    n = np.sum(etrange)
    return (np.sum(r[etrange]) - n * (n + 1) / 2) / (n * (len(score) - n))


# Apprendre sans l'article a (6 000 images, moins les siennes), puis noter 4 000 images jamais vues, où il est présent.
def sans_article(a):
    return IMAGES[:6000][ARTICLE[:6000] != a], IMAGES[8000:], ARTICLE[8000:] == a


# Les crédits de la séance 6.5 : quinze variables, réduites avec les 3 200 premiers dossiers ; 1 254 dossiers jamais vus.
def credits():
    with open("credit.csv", encoding="utf-8") as h:
        C = list(csv.DictReader(h))

    def nombre(k):
        v = np.array([float("nan" if l[k] == "NA" else l[k]) for l in C])
        s = np.sort(v[~np.isnan(v)])
        return np.where(np.isnan(v), s[(len(s) - 1) // 2], v)

    def oui(k, w):
        return np.array([float(l[k] == w) for l in C])

    X = np.column_stack([nombre("seniority"), nombre("time"), nombre("age"), nombre("expenses"), nombre("income"), oui("income", "NA"), np.log(1 + nombre("assets")), np.log(1 + nombre("debt")),
                         nombre("amount"), nombre("amount") / nombre("price"), oui("records", "yes"), oui("job", "fixed"), oui("job", "partime"), oui("home", "owner"), oui("marital", "married")])
    o = np.argsort(uniformes(6500, len(C)))
    A, B, y = X[o[:3200]], X[o[3200:]], oui("status", "bad")[o] > 0
    m, s = A.mean(0), np.sqrt(((A - A.mean(0))**2).mean(0))
    return (A - m) / s, (B - m) / s, y[:3200], y[3200:], B


VARIABLES = ["ancienneté", "durée", "âge", "dépenses", "revenu", "revenu absent", "avoirs", "dettes", "montant", "montant / prix", "impayé connu", "emploi fixe", "temps partiel", "propriétaire", "marié"]


def partie1():
    X, v = np.array([[3.0, 3], [1, -1]]), np.array([1, 1]) / np.sqrt(2)
    R = np.outer(X @ v, v)
    for q, x, r in zip("AB", X, R):
        print(f"point {q} {ligne(x, 0)} : distance au carré {f(np.sum(x**2), 0)} ; copie {ligne(r, 0)} ; erreur de la copie {f(np.sum((x - r)**2), 0)}")
    print(f"aire, étranges 5 et 2, ordinaires 1, 3, 1.5 : {f(aire(np.array([5, 2, 1, 3, 1.5]), np.array([1, 1, 0, 0, 0]) > 0), 3)}")
    print(f"1000 cas, 10 étranges, 60 % repérés, 5 % de fausses alertes : {f(10 * 0.6, 0)} vraies alertes, {f(990 * 0.05, 1)} fausses ; part de vraies {f(100 * 6 / (6 + 49.5), 1)} %")


# Un réseau qui n'a jamais vu de sac. L'alerte sonne au-dessus de l'erreur dépassée par 5 % des images ordinaires de réglage.
def partie2():
    A, X, y = sans_article(8)
    m, W = autoencodeur(A, 8, 928008)
    e = np.sum((X - decoder(coder(X, m, W), m, W))**2, 1)
    R = IMAGES[6000:8000][ARTICLE[6000:8000] != 8]
    s = np.sort(np.sum((R - decoder(coder(R, m, W), m, W))**2, 1))[int(0.95 * len(R))]
    print(f"appris sur {len(A)} images, sans aucun sac ; erreur médiane : ordinaires {f(np.median(e[~y]))}, sacs {f(np.median(e[y]))}")
    print(f"seuil {f(s)} : sacs repérés {f(100 * np.mean(e[y] > s), 1)} %, fausses alertes {f(100 * np.mean(e[~y] > s), 1)} % ; aire {f(aire(e, y), 3)}")


def partie3():
    S = []
    for a in range(10):
        A, X, y = sans_article(a)
        S.append([aire(distance(A, X), y), aire(erreur_composantes(A, X, 8), y), aire(erreur_reseau(A, X, 8, 920000 + 1001 * a), y)])
        print(f"{NOMS[a]} : distance {f(S[-1][0])}, composantes {f(S[-1][1])}, autoencodeur {f(S[-1][2])}")
    S = np.array(S)
    print(f"moyenne : {ligne(S.mean(0))} ; meilleure méthode : {' '.join(str(np.sum(S.argmax(1) == j)) for j in range(3))} articles sur 10")


# La taille du code : trop petit, tout est mal copié ; trop grand, tout est bien copié, même l'étrange.
def partie4():
    for d in (1, 2, 8, 32, 100, 180):
        s = [aire(erreur_composantes(A, X, d), y) for A, X, y in map(sans_article, range(10))]
        print(f"{d} composantes : aire moyenne {f(np.mean(s))} ; sac {f(s[8])}, sandale {f(s[5])}, chemise {f(s[6])}")


# Un dossier étrange est-il un mauvais payeur ? Les trois scores n'ont jamais vu les remboursements ; le logit, si.
def partie5():
    A, B, ya, yb, _ = credits()
    G, X = np.column_stack([np.ones(len(A)), A]), np.column_stack([np.ones(len(B)), B])
    w = np.zeros(16)
    for _ in range(12):
        p = 1 / (1 + np.exp(-G @ w))
        w = w + np.linalg.solve((G * (p * (1 - p))[:, None]).T @ G + 1e-6 * np.eye(16), G.T @ (ya - p))
    print(f"{len(B)} dossiers jamais vus, {f(100 * np.mean(yb), 1)} % non remboursés")
    for nom, s in (("distance", distance(A, B)), ("composantes, 4 nombres", erreur_composantes(A, B, 4)), ("autoencodeur, 4 nombres", erreur_reseau(A, B, 4, 925004, H=16)), ("logit, qui connaît les remboursements", X @ w)):
        h = np.argsort(-s, kind="stable")[:63]
        print(f"{nom} : aire {f(aire(s, yb))} ; parmi les 63 scores les plus hauts, {f(100 * np.mean(yb[h]), 0)} % non remboursés")


# Pourquoi ce dossier est-il étrange ? On regarde quelle variable fait la distance.
def partie6():
    A, B, _, yb, brut = credits()
    c = (B - A.mean(0))**2
    for i in np.argsort(-c.sum(1), kind="stable")[:5]:
        k = np.argsort(-c[i], kind="stable")[:2]
        print(f"distance {f(c[i].sum(), 0)} : " + ", ".join(f"{VARIABLES[j]} {f(brut[i, j], 1)} ({f(100 * c[i, j] / c[i].sum(), 0)} %)" for j in k) + (" ; non remboursé" if yb[i] else " ; remboursé"))


# Les pays : une ligne de 36 années, réduite ; copie par quatre composantes, calculées sans le pays.
def partie7():
    with open("inflation_pays.csv", encoding="utf-8") as h:
        L = [l for l in list(csv.reader(h))[1:] if max(float(v) for v in l[2:]) < 40]
    M = np.array([[float(v) for v in l[2:]] for l in L])
    M = (M - M.mean(1, keepdims=True)) / np.sqrt(((M - M.mean(1, keepdims=True))**2).mean(1, keepdims=True))
    E = np.zeros(M.shape)
    for i in range(len(M)):
        A = np.delete(M, i, 0)
        V = np.linalg.eigh(A.T @ A)[1][:, ::-1][:, :4]
        E[i] = (M[i] - M[i] @ V @ V.T)**2
    o = np.argsort(-E.mean(1), kind="stable")
    print("les moins bien copiés : " + ", ".join(f"{L[i][1]} {f(100 * (1 - E[i].mean()), 0)} %" for i in o[:6]))
    print("les mieux copiés : " + ", ".join(f"{L[i][1]} {f(100 * (1 - E[i].mean()), 0)} %" for i in o[::-1][:4]))
    a = [l[0] for l in L].index("DZA")
    k = np.argsort(-E[a], kind="stable")[:4]
    print(f"Algérie : {f(100 * (1 - E[a].mean()), 0)} %, rang {list(o).index(a) + 1} sur 89 ; années les plus étranges : " + ", ".join(f"{1990 + j} ({f(100 * E[a, j] / E[a].sum(), 0)} %)" for j in k))


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
