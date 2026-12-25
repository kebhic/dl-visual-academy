# ============================================================================================
#  Module 8, séance 8.4 — Un seul réseau pour tous
#  Un réseau commun à tous les pays, et deux nombres appris pour dire de quel pays on parle
#  Partie 1 : nombres inventés ; 2 à 7 : données RÉELLES (PIB et CO2 : Our World in Data ; inflation : Banque mondiale)
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m8s04.py        toutes les parties (environ une minute) ;   python tp_m8s04.py 4    une seule partie
# ============================================================================================
import csv
import sys
import numpy as np


def f(v, k=2):
    v = 0.0 if abs(v) < 0.5 * 10.0**-k else v
    return f"{v:.{k}f}"


def ligne(v, k=2):
    return " ".join(f(a, k) for a in v)


# Les données : un pays par ligne, une année par colonne (1990 à 2022) ; logarithmes du PIB (X) et du CO2 (Y) par habitant.
with open("panel_pays.csv", encoding="utf-8") as h:
    LU = list(csv.reader(h))[1:]
CODE, NOM = [l[0] for l in LU[::33]], [l[1] for l in LU[::33]]
X, Y = (np.log(np.array([float(l[j]) for l in LU]).reshape(-1, 33)) for j in (3, 4))
N, ALG = len(X), CODE.index("DZA")


# Générateur de Park et Miller, puis nombres « normaux » par la méthode de Box et Muller : les départs des réseaux.
def uniformes(graine, n):
    x, u = graine, np.empty(n + 10)
    for i in range(n + 10):
        x = x * 16807 % 2147483647
        u[i] = x / 2147483647
    return u[10:]


def normales(graine, n):
    u = uniformes(graine, 2 * n)
    return np.sqrt(-2 * np.log(u[::2])) * np.cos(2 * np.pi * u[1::2])


HASARD, H = normales(841007, 6000).reshape(3, 2000), 8


# Le réseau : 8 neurones. Entrées : x, et les d nombres du pays (une ligne du tableau E). Sortie : c0 + c1 x + somme des v tanh(w x + b + U e).
def sortie(P, x, i):
    w, b, U, v, c, E = P
    return np.tanh(np.outer(x, w) + b + (E @ U.T)[i]) @ v + c[0] + c[1] * x


# Apprendre : tous les poids ET les nombres des pays, ensemble (descente de gradient Adam, pas de plus en plus petits, petite pénalité sur w, U et v).
def apprendre(x, y, i, n, d, depart, pas=1500, lr=0.08, pen=0.001):
    z = HASARD[depart]
    P = [z[:H] / 2, z[H:2 * H] / 2, z[2 * H:(2 + d) * H].reshape(H, d) / 2, np.zeros(H), np.zeros(2), z[100:100 + n * d].reshape(n, d) / 10]
    m, s = [0 * p for p in P], [0 * p for p in P]
    debut = np.flatnonzero(np.r_[True, i[1:] != i[:-1]])  # première case de chaque pays
    for k in range(1, pas + 1):
        w, b, U, v, c, E = P
        h = np.tanh(np.outer(x, w) + b + (E @ U.T)[i])
        e = (h @ v + c[0] + c[1] * x - y) / len(y)
        D = np.outer(e, v) * (1 - h * h)
        S = np.add.reduceat(D, debut)
        G = [x @ D + pen * w, D.sum(0), S.T @ E + pen * U, e @ h + pen * v, np.array([e.sum(), e @ x]), S @ U]
        for j in range(6):
            m[j] = 0.9 * m[j] + 0.1 * G[j]
            s[j] = 0.999 * s[j] + 0.001 * G[j]**2
            P[j] = P[j] - lr * (1 - k / pas) * (m[j] / (1 - 0.9**k)) / (np.sqrt(s[j] / (1 - 0.999**k)) + 1e-8)
    return P


# Trois départs ; on apprend sur les cases « vues » (T premières années) et l'on calcule la sortie pour toutes les cases.
MEMOIRE = {}


def reseaux(d, T, vues=None):
    cle = (d, T, vues is None)
    if cle not in MEMOIRE:
        vues = np.arange(33) < T if vues is None else vues
        i, j = np.nonzero(np.broadcast_to(vues, X.shape))
        a, b = (X[:, :T].mean(), X[:, :T].std()), (Y[:, :T].mean(), Y[:, :T].std())
        R = [apprendre((X[i, j] - a[0]) / a[1], (Y[i, j] - b[0]) / b[1], i, N, d, g) for g in range(3)]
        q = np.repeat(np.arange(N), 33)
        MEMOIRE[cle] = R, [sortie(P, (X.ravel() - a[0]) / a[1], q).reshape(N, 33) * b[1] + b[0] for P in R]
    return MEMOIRE[cle]


def moyenne(d, T, vues=None):
    return sum(reseaux(d, T, vues)[1]) / 3


# L'erreur : écart absolu moyen (en logarithme). L'ancrage : on garde la dernière valeur connue, et le modèle ne donne que la variation.
def erreur(P, a, b, lignes=slice(None)):
    return np.mean(np.abs(P - Y)[lignes, a:b])


def ancrer(P, t):
    return P - P[:, [t]] + Y[:, [t]]


# Les droites : une seule pour tous ; une pente commune et une constante par pays ; une droite par pays. m : cases vues (0 ou 1).
def droites(m):
    b = np.sum((X - np.sum(X * m) / m.sum()) * Y * m) / np.sum((X - np.sum(X * m) / m.sum())**2 * m)
    tous = np.sum(Y * m) / m.sum() + b * (X - np.sum(X * m) / m.sum())
    xb, yb = (np.sum(Z * m, 1, keepdims=True) / m.sum(1, keepdims=True) for Z in (X, Y))
    u = (X - xb) * m
    return tous, yb + np.sum(u * Y) / np.sum(u * u) * (X - xb), yb + np.sum(u * Y, 1, keepdims=True) / np.sum(u * u, 1, keepdims=True) * (X - xb)


def partie1():
    E = np.array([[0.5, 0.5], [1, -1], [-1, 1.0]])
    print(f"(0, 1, 0) x E = {ligne(np.array([0, 1, 0]) @ E, 0)}")
    w, b, u, v, c = 0.5, 0.0, np.array([0.6, 0.2]), 0.5, np.array([0.3, 0.8])
    for nom, e in (("pays A", E[1]), ("pays B", E[2])):
        z = w * 1 + b + u @ e
        print(f"{nom} : u.e = {f(u @ e, 1)}, neurone tanh({f(z, 1)}) = {f(np.tanh(z), 3)}, sortie {f(c[0] + c[1] + v * np.tanh(z), 3)}")
    h = np.tanh(0.9)
    ecart = c[0] + c[1] + v * h - 1
    g = ecart * v * (1 - h * h) * u
    print(f"pays A, vraie valeur 1 : écart {f(ecart, 3)}, pente pour ses deux nombres {ligne(g, 3)}, nouveaux nombres {ligne(E[1] - g, 3)}")


def partie2():
    print(f"{N} pays ; apprendre 1990-2012 : {N * 23} cases ; tester 2013-2022 : {N * 10} cases")
    for d in (0, 1, 2, 4):
        print(f"{d} nombre(s) par pays : {3 * H + 2 + H * d} poids communs et {N * d} nombres de pays")


def partie3():
    print("apprendre 1990-2007, régler sur 2008-2012")
    for d in (0, 1, 2, 4):
        print(f"{d} nombre(s) par pays : erreur {f(erreur(moyenne(d, 18), 18, 23), 3)}")


def partie4():
    vues = np.broadcast_to((np.arange(33) < 23) * 1.0, X.shape)
    a, b, c = droites(vues)
    L = {"une droite pour tous": a, "une constante par pays": b, "une droite par pays": c, "réseau sans le pays": moyenne(0, 23), "réseau, 2 nombres par pays": moyenne(2, 23)}
    print(f"rester à 2012 : {f(erreur(np.repeat(Y[:, [22]], 33, 1), 23, 33), 3)}")
    for nom, P in L.items():
        print(f"{nom} : {f(erreur(P, 23, 33), 3)} ; ancré en 2012 : {f(erreur(ancrer(P, 22), 23, 33), 3)}")
    print("réseau, 2 nombres, départ par départ : " + ligne([erreur(P, 23, 33) for P in reseaux(2, 23)[1]], 3))
    d = np.mean(np.abs(Y[:, [22]] - Y)[:, 23:], 1) - np.mean(np.abs(ancrer(moyenne(2, 23), 22) - Y)[:, 23:], 1)
    print(f"gain du réseau ancré sur « rester à 2012 » : {f(d.mean(), 3)} (erreur type {f(d.std(ddof=1) / np.sqrt(N), 3)}), {np.sum(d > 0)} pays sur {N}")


# Que disent les deux nombres ? On cherche si l'effet fixe et la pente propre d'un pays se lisent sur la carte (R2 d'une régression).
def partie5():
    x, y = X[:, :23], Y[:, :23]
    u = x - x.mean(1, keepdims=True)
    fixe, pente = y.mean(1) - np.sum(u * y) / np.sum(u * u) * x.mean(1), np.sum(u * y, 1) / np.sum(u * u, 1)
    for g, P in enumerate(reseaux(2, 23)[0]):
        E = P[5] - P[5].mean(0)
        r = []
        for v in (fixe, pente):
            v = v - v.mean()
            b = np.linalg.solve(E.T @ E, E.T @ v)
            r.append(1 - np.sum((v - E @ b)**2) / np.sum(v * v))
        d = E - E[ALG]
        o = np.argsort(np.sum(d @ np.linalg.inv(E.T @ E) * d, 1))[1:6]
        print(f"départ {g + 1} : R2 effet du pays {f(r[0])}, pente du pays {f(r[1])} ; voisins de l'Algérie : " + ", ".join(NOM[k] for k in o))


# Cinquante pays tirés au hasard (jamais l'Algérie) ne gardent que quatre années : 2009 à 2012.
def partie6():
    u = uniformes(846113, N)
    u[ALG] = 2
    g = np.sort(np.argsort(u)[:50])
    vues = np.broadcast_to(np.arange(33) < 23, X.shape).copy()
    vues[g, :19] = False
    a, b, c = droites(vues * 1.0)
    print("50 pays n'ont plus que 4 années ; erreur 2013-2022 sur ces 50 pays")
    for nom, P in (("rester à 2012", np.repeat(Y[:, [22]], 33, 1)), ("une droite pour tous", a), ("une constante par pays", b), ("une droite par pays", c), ("réseau, 2 nombres par pays", moyenne(2, 23, vues))):
        print(f"{nom} : {f(erreur(P, 23, 33, g), 3)}")


# L'inflation des 89 pays de la séance 8.3 : prévoir l'an prochain, de 2006 à 2025. Le pays compte-t-il encore ?
def partie7():
    with open("inflation_pays.csv", encoding="utf-8") as h:
        Z = np.array([[float(v) for v in l[2:]] for l in list(csv.reader(h))[1:]])
    code = [l.split(",")[0] for l in open("inflation_pays.csv", encoding="utf-8")][1:]
    k = Z.max(1) < 40
    M, alg = Z[k], [c for c, q in zip(code, k) if q].index("DZA")
    n = len(M)
    R = {"une droite pour tous": [], "réseau sans le pays": [], "réseau, 2 nombres par pays": []}
    for t in range(16, 36):
        x, y, i = M[:, :t - 1].ravel(), M[:, 1:t].ravel(), np.repeat(np.arange(n), t - 1)
        m, s = x.mean(), x.std()
        x, y, z = (x - m) / s, (y - m) / s, (M[:, t - 1] - m) / s
        b = np.sum((x - x.mean()) * y) / np.sum((x - x.mean())**2)
        P = {"une droite pour tous": y.mean() + b * (z - x.mean())}
        for nom, d in (("réseau sans le pays", 0), ("réseau, 2 nombres par pays", 2)):
            P[nom] = sum(sortie(apprendre(x, y, i, n, d, g, 500), z, np.arange(n)) for g in range(3)) / 3
        for nom in R:
            R[nom].append(np.abs(P[nom] * s + m - M[:, t]))
    for nom, e in R.items():
        print(f"{nom} : {n} pays {f(np.mean(e), 3)}, Algérie {f(np.mean(e, 0)[alg])}")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
