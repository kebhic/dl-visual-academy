# ============================================================================================
#  Module 8, séance 8.2 — Comparer un pays à lui-même
#  Les effets fixes : retirer ce qui ne change pas dans un pays, puis ce qui change partout la même année
#  Partie 1 : nombres inventés ; 2 à 6 : données RÉELLES (162 pays, 1990-2022, Our World in Data) ; 7 : SIMULATION
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m8s02.py        toutes les parties (quelques secondes) ;   python tp_m8s02.py 3    une seule partie
# ============================================================================================
import csv
import sys
import numpy as np


def f(v, k=2):
    v = 0.0 if abs(v) < 0.5 * 10.0**-k else v
    return f"{v:.{k}f}"


def ligne(v, k=2):
    return " ".join(f(a, k) for a in v)


# Les données : un pays par ligne, une année par colonne ; logarithmes du PIB (X) et du CO2 (Y) par habitant.
with open("panel_pays.csv", encoding="utf-8") as h:
    LU = list(csv.reader(h))[1:]
CODE, NOM = [l[0] for l in LU[::33]], [l[1] for l in LU[::33]]
X, Y = (np.log(np.array([float(l[j]) for l in LU]).reshape(-1, 33)) for j in (3, 4))
ALG, KWT = CODE.index("DZA"), CODE.index("KWT")
SANS = np.arange(len(X)) != KWT


# Retirer à chaque pays sa moyenne.
def centrer(Z):
    return Z - Z.mean(1, keepdims=True)


# Retirer ensuite à chaque année sa moyenne : ce qui arrive à tous la même année.
def centrer2(Z):
    Z = centrer(Z)
    return Z - Z.mean(0)


# La pente, et deux erreurs types : la naïve (chaque case compte) et la groupée (chaque pays compte). p : effets fixes estimés.
def estimer(u, v, p):
    d = np.sum(u * u)
    b = np.sum(u * v) / d
    e = v - b * u
    n = len(u)
    return b, np.sqrt(np.sum(e * e) / (u.size - p - 1) / d), np.sqrt(np.sum(np.sum(u * e, 1)**2) * n / (n - 1)) / d


# La variation sur h années : la valeur moins celle d'il y a h ans, puis on retire la moyenne de chaque année.
def variation(Z, h):
    D = Z[:, h:] - Z[:, :-h]
    return D - D.mean(0)


# Générateur de Park et Miller, puis nombres « normaux » par la méthode de Box et Muller.
def uniformes(graine, n):
    x, u = graine, np.empty(n + 10)
    for i in range(n + 10):
        x = x * 16807 % 2147483647
        u[i] = x / 2147483647
    return u[10:]


def normales(graine, n):
    u = uniformes(graine, 2 * n)
    return np.sqrt(-2 * np.log(u[::2])) * np.cos(2 * np.pi * u[1::2])


def partie1():
    x, y = np.array([[2, 4, 6], [8, 10, 12.0]]), np.array([[9, 10, 11], [4, 6, 8.0]])
    t = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean())**2)
    u, v = centrer(x), centrer(y)
    b = np.sum(u * v) / np.sum(u * u)
    print(f"tout mélangé : {f(t, 3)}")
    print(f"x centré : {ligne(u[0], 0)} | {ligne(u[1], 0)} ; y centré : {ligne(v[0], 0)} | {ligne(v[1], 0)}")
    print(f"pente : {f(np.sum(u * v), 0)} / {f(np.sum(u * u), 0)} = {f(b)} ; effets fixes {ligne(y.mean(1) - b * x.mean(1), 1)}")
    dx, dy = np.array([3, 1.0]), np.array([5, 3.0])
    print(f"variations : sans effet d'année {f(np.sum(dx * dy) / np.sum(dx * dx), 1)}, avec {f((dy[0] - dy[1]) / (dx[0] - dx[1]), 1)}")


# Trois chemins, une seule pente : centrer ; une constante par pays ; la moyenne du pays ajoutée à la régression (Mundlak).
def partie2():
    n, T = X.shape
    b = estimer(centrer(X), centrer(Y), n)[0]
    print(f"centrer : {f(b, 4)}")
    A = np.zeros((n + 1, n + 1))
    A[:n, :n], A[:n, n], A[n, :n], A[n, n] = T * np.eye(n), X.sum(1), X.sum(1), np.sum(X * X)
    s = np.linalg.solve(A, np.append(Y.sum(1), np.sum(X * Y)))
    print(f"une constante par pays : {f(s[n], 4)}")
    Z = np.stack([np.ones(X.size), X.ravel(), np.repeat(X.mean(1), T)])
    print(f"avec la moyenne du pays : {f(np.linalg.solve(Z @ Z.T, Z @ Y.ravel())[1], 4)}")
    a = s[:n] - s[:n].mean()
    o = np.argsort(a)
    print("effets fixes les plus bas : " + ", ".join(f"{NOM[i]} {f(a[i])}" for i in o[:3]))
    print("effets fixes les plus hauts : " + ", ".join(f"{NOM[i]} {f(a[i])}" for i in o[::-1][:3]))
    print(f"Algérie : {f(a[ALG])}, rang {np.sum(a > a[ALG]) + 1} sur {n} ; corrélation entre l'effet du pays et son PIB moyen : {f(np.corrcoef(a, X.mean(1))[0, 1])}")


def partie3():
    n, T = X.shape
    b = estimer(centrer2(X), centrer2(Y), n + T - 1)[0]
    print(f"pays seulement {f(estimer(centrer(X), centrer(Y), n)[0], 3)} ; pays et années {f(b, 3)}")
    a = (centrer(Y) - b * centrer(X)).mean(0)
    print("effet de l'année, 1990 = 0 : " + ", ".join(f"{1990 + j} {f(a[j] - a[0], 3)}" for j in (10, 20, 30, 32)))


def partie4():
    n, T = X.shape
    for nom, c, p in (("pays", centrer, n), ("pays et années", centrer2, n + T - 1)):
        b, s, g = estimer(c(X), c(Y), p)
        print(f"{nom} : pente {f(b, 3)} ; erreur type naïve {f(s, 3)}, groupée par pays {f(g, 3)} ; intervalle de {f(b - 1.96 * g)} à {f(b + 1.96 * g)}")


# Un seul pays peut-il décider ? On retire chaque pays, l'un après l'autre. h = 0 : effets fixes ; h = 1 : variation d'une année à la suivante.
def partie5():
    for nom, h in (("effets fixes", 0), ("variation sur 1 an", 1)):
        g = lambda k: estimer(*((centrer2(Z[k]) if h == 0 else variation(Z[k], h)) for Z in (X, Y)), 0)
        q = np.array([g(np.arange(len(X)) != i)[0] for i in range(len(X))])
        i = np.argmax(np.abs(q - g(np.arange(len(X)))[0]))
        t = np.delete(q, i)
        print(f"{nom} : avec tous {f(g(np.arange(len(X)))[0], 3)} ; sans {NOM[i]} {f(q[i], 3)} ; sans un autre pays, de {f(t.min(), 3)} à {f(t.max(), 3)}")
    k = [0, 1, 2, 3, 4]
    print(f"Koweït, 1990 à 1994 : PIB {ligne(np.exp(X[KWT, k]), 0)} ; CO2 {ligne(np.exp(Y[KWT, k]), 0)}")


def partie6():
    for h in (1, 2, 5, 10, 20, 32):
        r = [estimer(variation(X[k], h), variation(Y[k], h), 0) for k in (np.arange(len(X)), SANS)]
        print(f"écart de {h} an{'s' if h > 1 else ''} : {f(r[0][0], 3)} ({f(r[0][2], 3)}) ; sans le Koweït {f(r[1][0], 3)} ({f(r[1][2], 3)})")
    r = estimer(centrer2(X[SANS]), centrer2(Y[SANS]), 0)
    print(f"effets fixes, sans le Koweït : {f(r[0], 3)} ({f(r[2], 3)})")


# Simulation : le PIB est le vrai, le CO2 est fabriqué ; la vraie pente vaut 0.5. Quatre mondes, 50 tirages chacun.
def partie7():
    n, T = X.shape
    U = normales(820551, 50 * n * (1 + 2 * T))
    m, u = (X.mean(1, keepdims=True) - X.mean()), centrer(X)
    R = np.zeros((4, 2))
    for r in range(50):
        z = U[r * n * (1 + 2 * T):(r + 1) * n * (1 + 2 * T)]
        a, e, w = z[:n, None], 0.2 * z[n:n + n * T].reshape(n, T), z[n + n * T:].reshape(n, T)
        base = 0.5 * X + e
        mondes = [(X, base + 0.5 * a), (X, base + 0.5 * a + 0.8 * m), (X, base + 0.5 * a + 0.8 * m + 0.3 * u), (X + 0.2 * w, base + 0.5 * a + 0.8 * m)]
        for j, (x, y) in enumerate(mondes):
            R[j] += [estimer(x - x.mean(), y - y.mean(), 0)[0] / 50, estimer(centrer(x), centrer(y), 0)[0] / 50]
    for nom, q in zip(("rien de caché", "une cause cachée fixe", "une cause cachée qui change avec le PIB", "un PIB mal mesuré"), R):
        print(f"{nom} : tout mélangé {f(q[0])}, effets fixes {f(q[1])}")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
