# ============================================================================================
#  Module 9, séance 9.5 — Des salariés qui n'existent pas
#  Des données inventées sont-elles fidèles ? Trahissent-elles les vraies personnes ? Mesurer les deux, puis promettre une protection
#  Partie 1 : nombres inventés ; 2 à 7 : données RÉELLES (enquête CPS 1988, États-Unis) et salariés FABRIQUÉS
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m9s05.py        toutes les parties (une demi-minute) ;   python tp_m9s05.py 3    une seule partie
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


# Les données : 28 155 hommes ; logarithme du salaire par semaine, années d'études, années d'expérience.
with open("cps1988.csv", encoding="utf-8") as h:
    TOUS = np.array([[np.log(float(l["wage"])), float(l["education"]), float(l["experience"])] for l in csv.DictReader(h)])
ORDRE = np.argsort(uniformes(940001, len(TOUS)))
APP, TEST = TOUS[ORDRE[:20000]], TOUS[ORDRE[20000:]]  # deux groupes tirés au sort : 20 000 et 8 155
MOY, ECT = APP.mean(0), np.sqrt(((APP - APP.mean(0))**2).mean(0))
Z, ZT = (APP - MOY) / ECT, (TEST - MOY) / ECT  # chaque variable réduite : moyenne 0, écart type 1


# Le bruit : b[k] est la part de bruit ajoutée au pas k ; reste[k] est la part du signal qui survit après k pas.
def calendrier(pas=50):
    b = np.linspace(0.001, 12.5 / pas, pas)
    return b, np.cumprod(1 - b)


# Le réseau : il reçoit une personne bruitée et le numéro du pas ; il devine le bruit. Deux couches de 48 neurones.
def entree(x, k, pas):
    u = (k + 1) / pas * np.ones(len(x))
    return np.column_stack([x, u, np.sin(np.pi * u), np.cos(np.pi * u), np.ones(len(x))])


def avant(e, W):
    h1 = np.column_stack([np.tanh(e @ W[0]), np.ones(len(e))])
    h2 = np.column_stack([np.tanh(h1 @ W[1]), np.ones(len(e))])
    return h1, h2, h2 @ W[2]


# Apprendre : tirer 256 personnes, un pas et un bruit pour chacune ; mélanger ; corriger les poids (Adam, pas décroissant).
def entrainer(Z, graine, tours=4000, pas=50, H=48, lot=256):
    b, reste = calendrier(pas)
    w = normales(uniformes(graine, 7 * H + (H + 1) * H + H))
    W = [w[:7 * H].reshape(7, H) / np.sqrt(7), w[7 * H:7 * H + (H + 1) * H].reshape(H + 1, H) / np.sqrt(H + 1), np.zeros((H + 1, 3))]
    m, v = [0 * a for a in W], [0 * a for a in W]
    U = uniformes(graine + 500000, 5 * lot * tours).reshape(tours, 5 * lot)
    for i in range(tours):
        qui, k = np.floor(len(Z) * U[i, :lot]).astype(int), np.floor(pas * U[i, lot:2 * lot]).astype(int)
        bruit, r = normales(U[i, 2 * lot:]).reshape(lot, 3), reste[k][:, None]
        e = entree(np.sqrt(r) * Z[qui] + np.sqrt(1 - r) * bruit, k, pas)
        h1, h2, sortie = avant(e, W)
        d3 = 2 * (sortie - bruit) / (3 * lot)
        d2 = (d3 @ W[2][:H].T) * (1 - h2[:, :H]**2)
        d1 = (d2 @ W[1][:H].T) * (1 - h1[:, :H]**2)
        for j, g in enumerate((e.T @ d1, h1.T @ d2, h2.T @ d3)):
            m[j], v[j] = 0.9 * m[j] + 0.1 * g, 0.999 * v[j] + 0.001 * g * g
            W[j] = W[j] - 0.01 * (1 - i / tours) * (m[j] / (1 - 0.9**(i + 1))) / (np.sqrt(v[j] / (1 - 0.999**(i + 1))) + 1e-8)
    return W


# Créer : partir du bruit pur, et retirer un peu du bruit deviné, pas après pas ; « secousse » : le bruit remis à chaque pas (0 aucun, 1 petit, 2 grand).
def creer(devine, n, graine, pas=50, secousse=1):
    b, reste = calendrier(pas)
    B = normales(uniformes(graine, 3 * n * pas + 3 * n * pas % 2))[:3 * n * pas].reshape(pas, n, 3)
    x = B[pas - 1]
    for k in range(pas - 1, -1, -1):
        x = (x - b[k] / np.sqrt(1 - reste[k]) * devine(x, k)) / np.sqrt(1 - b[k])
        if k > 0:
            taille = (0, np.sqrt(b[k] * (1 - reste[k - 1]) / (1 - reste[k])), np.sqrt(b[k]))[secousse]
            x = x + taille * B[k - 1]
    return x


# L'équation de Mincer : log du salaire = a + b études + c expérience + d expérience au carré (divisée par 100).
def mincer(D):
    X = np.column_stack([np.ones(len(D)), D[:, 1], D[:, 2], D[:, 2]**2 / 100])
    return np.linalg.solve(X.T @ X, X.T @ D[:, 0])[1:]


# Les distances entre deux groupes ; l'énergie de la séance 9.3 (0 : mêmes lois).
def distances(A, B):
    return np.sqrt(np.maximum(np.sum(A**2, 1)[:, None] + np.sum(B**2, 1)[None] - 2 * A @ B.T, 0))


def energie(F, V):
    def dedans(A):
        D = distances(A, A)
        return (D.sum() - np.trace(D)) / (len(A) * (len(A) - 1))
    return 2 * distances(F, V).mean() - dedans(F) - dedans(V)


# L'enquêteur : il connaît une personne, et regarde la plus proche dans le fichier publié. Était-elle dans le vrai fichier ?
# L'aire : 0.5, il devine au hasard ; 1, il ne se trompe jamais.
def aire(dedans, dehors):
    return np.mean((dedans[:, None] < dehors[None]) + 0.5 * (dedans[:, None] == dehors[None]))


def enquete(A, W, F):
    return aire(distances(A, F).min(1), distances(W, F).min(1))


# Les façons de publier : le fichier sans les noms, les copies bougées d'un bruit h, la loi normale, la diffusion.
def bouger(A, h, graine):
    return A + h * normales(uniformes(graine, 3 * len(A) + len(A) % 2))[:3 * len(A)].reshape(-1, 3)


def loi_normale(A, graine):
    L = np.linalg.cholesky((A - A.mean(0)).T @ (A - A.mean(0)) / len(A))
    return A.mean(0) + bouger(0 * A, 1, graine) @ L.T


def diffusion(A, graine, n=None):
    W = entrainer(A, graine)
    return creer(lambda x, k: avant(entree(x, k, 50), W)[2], n or len(A), graine + 900000)


# Le bruit de Laplace, de taille t : petit le plus souvent, parfois grand.
def laplace(t, graine, n):
    u = uniformes(graine, n) - 0.5
    return -t * np.sign(u) * np.log(1 - 2 * np.abs(u))


# Un fichier entier avec promesse : compter les personnes par case, bruiter chaque compte, tirer des salariés dans les cases.
BORNES = (np.log([100, 200, 300, 400, 550, 700, 900, 1200]), np.array([8, 11, 12, 13, 16, 17]), np.array([3, 7, 12, 18, 25, 35]))
CENTRES = (np.log([70, 150, 250, 350, 475, 625, 800, 1050, 1500]), np.array([5, 9.5, 11, 12, 14, 16, 18]), np.array([1, 5, 9.5, 15, 21.5, 30, 43]))


def promettre(D, epsilon, graine):
    i, j, k = (np.searchsorted(b, D[:, v], side="right") for v, b in enumerate(BORNES))
    compte = np.bincount(49 * i + 7 * j + k, minlength=441).astype(float)
    if epsilon is not None:
        compte = np.maximum(compte + laplace(2 / epsilon, graine, 441), 0)
    q = np.searchsorted(np.cumsum(compte) / compte.sum(), uniformes(graine + 1009, 8155))
    return np.column_stack([CENTRES[0][q // 49], CENTRES[1][q // 7 % 7], CENTRES[2][q % 7]])


def partie1():
    print(f"moyenne de 10 salaires : 500 ; de 11 salaires : 520 ; le onzième gagne {11 * 520 - 10 * 500}")
    print(f"l'enquêteur : dedans 0.1 et 0.4, dehors 0.3 et 0.9 : aire {f(aire(np.array([0.1, 0.4]), np.array([0.3, 0.9])))}")
    for n in (20, 500):
        print(f"moyenne de {n} salaires, plafond 2000, epsilon 1 : bruit de taille {f(2000 / n, 0)}")
    for e in (0.1, 1, 3):
        print(f"epsilon {e} : l'enquêteur a raison au plus {f(100 * np.exp(e) / (1 + np.exp(e)), 1)} fois sur 100")


# Effacer les noms : combien de personnes restent seules de leur espèce ?
def partie2():
    with open("cps1988.csv", encoding="utf-8") as h:
        L = list(csv.DictReader(h))
    for nom, qui in (("28155 personnes", range(len(L))), ("500 personnes", ORDRE[:500])):
        for k, quoi in ((2, "études, expérience"), (3, "+ région"), (5, "+ ville, temps partiel")):
            c = [tuple(L[i][v] for v in ("education", "experience", "region", "smsa", "parttime")[:k]) for i in qui]
            t = {}
            for x in c:
                t[x] = t.get(x, 0) + 1
            print(f"{nom} ; {quoi} : seules {f(100 * np.mean([t[x] == 1 for x in c]), 1)} %, moins de cinq {f(100 * np.mean([t[x] < 5 for x in c]), 1)} %")


# Trois fichiers de 500 personnes ; pour chacun, 500 autres personnes, qui n'y sont pas.
def partie3():
    A, W = [Z[500 * i:500 * i + 500] for i in range(3)], [ZT[500 * i:500 * i + 500] for i in range(3)]
    print(f"vrais salariés : études {f(mincer(TEST)[0], 3)}, expérience {f(mincer(TEST)[1], 3)}")
    facons = [("sans les noms", lambda a, i: a)] + [(f"bougé de {h}", lambda a, i, h=h: bouger(a, h, 950000 + 1013 * i)) for h in (0.1, 0.2, 0.4)]
    facons += [("loi normale", lambda a, i: loi_normale(a, 951000 + 1013 * i)), ("diffusion", lambda a, i: diffusion(a, 952000 + 7919 * i))]
    for nom, fait in facons:
        F = [fait(A[i], i) for i in range(3)]
        T = np.vstack(F)
        pres = np.mean([np.mean(distances(F[i], A[i]).min(1) < distances(F[i], W[i]).min(1)) for i in range(3)])
        c = mincer(MOY + ECT * T)
        print(f"{nom} : énergie {f(energie(T, ZT[-2000:]), 3)}, études {f(c[0], 3)}, expérience {f(c[1], 3)} ; plus près du fichier {f(100 * pres, 0)} % ; enquêteur {f(np.mean([enquete(A[i], W[i], F[i]) for i in range(3)]))}")


# La diffusion recopie-t-elle ? Des fichiers de 100, 500 et 20 000 personnes.
def partie4():
    for n, combien in ((100, 4), (500, 3), (20000, 1)):
        v = []
        for i in range(combien):
            F = diffusion(Z[n * i:n * i + n], 952000 + 7919 * i, min(n, 8000))
            q = min(n, 4000)
            v.append(enquete(Z[n * i:n * i + q], ZT[q * i:q * i + q], F))
        print(f"fichier de {n} : enquêteur {ligne(v)} ; moyenne {f(np.mean(v))}")


# Les personnes rares : celles dont le dixième voisin, parmi 10 000 autres, est loin.
def partie5():
    def isole(A):
        return np.partition(distances(A, Z[10000:]), 9, 1)[:, 9]
    A, W = [Z[500 * i:500 * i + 500] for i in range(8)], [ZT[500 * i:500 * i + 500] for i in range(8)]
    IA, IW = [isole(a) for a in A], [isole(w) for w in W]
    s = [np.sort(i)[449] for i in IA]  # au-dessus : les 50 plus isolées du fichier
    for h in (0.1, 0.2, 0.4):
        r, o = [], []
        for i in range(8):
            F = bouger(A[i], h, 953000 + 1013 * i)
            a, w = distances(A[i], F).min(1), distances(W[i], F).min(1)
            r.append(aire(a[IA[i] > s[i]], w[IW[i] > s[i]]))
            o.append(aire(a[IA[i] <= s[i]], w[IW[i] <= s[i]]))
        print(f"bougé de {h} : personnes rares {f(np.mean(r))} ; les autres {f(np.mean(o))}")


# Une promesse : publier un salaire moyen avec un bruit de Laplace (salaires ramenés entre 0 et 2000).
def partie6():
    s = np.minimum(np.exp(APP[:, 0]), 2000)
    print(f"salaire moyen, 20 000 personnes : {f(s.mean(), 1)}")
    for n in (20, 500, 20000):
        for e in (1, 0.1):
            t = 2000 / (n * e)
            b = laplace(t, 954000 + n, 4000)
            print(f"{n} personnes, epsilon {e} : bruit de taille {f(t, 1)} ; erreur moyenne simulée {f(np.abs(b).mean(), 1)} ; hasard de l'enquête {f(s.std() / np.sqrt(n), 1)}")


def partie7():
    print(f"vrais salariés : {ligne(mincer(TEST), 3)}")
    for n in (500, 20000):
        for e in (None, 1, 0.1):
            M = np.array([mincer(promettre(APP[:n], e, 955000 + 2027 * i)) for i in range(5)])
            print(f"{n} personnes, {'sans promesse' if e is None else f'epsilon {e}'} : {ligne(M.mean(0), 3)} ; études de {f(M[:, 0].min(), 3)} à {f(M[:, 0].max(), 3)}")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
