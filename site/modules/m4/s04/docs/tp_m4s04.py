# ============================================================================================
#  Module 4, séance 4.4 — Les réseaux qui doutent
#  Plusieurs réseaux au lieu d'un, dropout : séparer le bruit et le doute
#  Partie 1 : nombres inventés ; 2 et 3 : SIMULATION ; 4 à 7 : données RÉELLES (IPC d'Alger, ONS et Banque d'Algérie)
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy et SciPy
#  python tp_m4s04.py        toutes les parties ;   python tp_m4s04.py 5    une seule partie
# ============================================================================================
import datetime as dt
import math
import sys
import numpy as np
from scipy.special import ndtri

M = 2147483647


def f(v, k=3):
    if math.isinf(v):
        return "infini"
    v = 0.0 if abs(v) < 0.5 * 10.0**-k else v; return f"{v:.{k}f}"


# Générateur de Park et Miller : x <- 16807 x mod (2^31 - 1) ; dix valeurs jetées. Uniformes, puis lois par inversion.
def uniformes(graine, n):
    x, u = graine, np.empty(n + 10)
    for i in range(n + 10):
        x = 16807 * x % M; u[i] = x / M
    return u[10:]


# Score d'intervalle à 80 % (séance 4.1), et bilan : part hors, largeur moyenne, score moyen.
def score(y, l, u, alpha=0.2):
    return (u - l) + 2 / alpha * (np.maximum(l - y, 0) + np.maximum(y - u, 0))


def bilan(y, l, u):
    return f"hors {f(100 * np.mean((y < l) | (y > u)), 1)} %, largeur {f(np.mean(u - l), 2)}, score {f(score(y, l, u).mean(), 2)}"


# Réseau à deux sorties : la prévision mu et le logarithme de la variance s (Nix et Weigend, 1994).
# Perte : 1/2 [ s + (y - mu)^2 / exp(s) ] ; gradient écrit à la main ; Adam sur tout l'échantillon ; decrois : pénalité sur les poids.
# Le pas de descente diminue jusqu'à zéro : l'apprentissage se pose, et les deux langages donnent le même résultat.
# Z : tirages normaux pour le départ. p > 0 : dropout, à chaque pas un masque éteint chaque neurone avec probabilité p (U : uniformes).
def nb_poids(d, H):
    return d * H + 3 * H


def reseau(X, y, H, pas, Z, echelle, decrois=0.0, p=0.0, U=None, taux=0.01):
    n, d = X.shape; w = [Z[:d * H].reshape(H, d).T * echelle, Z[d * H:d * H + H] * echelle, Z[d * H + H:].reshape(2, H).T * 0.3, np.array([y.mean(), math.log(np.mean((y - y.mean())**2))])]; m = [0 * a for a in w]; v = [0 * a for a in w]
    for k in range(1, pas + 1):
        a = (U[(k - 1) * H:k * H] >= p) / (1 - p) if p > 0 else 1.0
        T = np.tanh(X @ w[0] + w[1]); C = T * a; S = C @ w[2] + w[3]; e = y - S[:, 0]; q = np.exp(-S[:, 1])
        G = np.column_stack([-e * q, 0.5 * (1 - e**2 * q)]) / n; D = (G @ w[2].T) * a * (1 - T**2)
        for i, g in enumerate((X.T @ D + decrois * w[0], D.sum(0), C.T @ G + decrois * w[2], G.sum(0))):
            m[i] = 0.9 * m[i] + 0.1 * g; v[i] = 0.999 * v[i] + 0.001 * g**2; w[i] = w[i] - taux * (1 - (k - 1) / pas) * (m[i] / (1 - 0.9**k)) / (np.sqrt(v[i] / (1 - 0.999**k)) + 1e-8)
    return w


def sortie(w, X, a=1.0):
    S = (np.tanh(X @ w[0] + w[1]) * a) @ w[2] + w[3]; return S[:, 0], np.exp(S[:, 1])


# Réunir plusieurs avis : prévision = moyenne des mu ; bruit = moyenne des variances ; doute = variance des mu.
def reunir(L):
    mu = np.array([a[0] for a in L]); v = np.array([a[1] for a in L]); return mu.mean(0), v.mean(0), mu.var(0)


def bords(A, z=ndtri(0.9)):
    s = np.sqrt(A[1] + A[2]); return A[0] - z * s, A[0] + z * s


# Ensemble de K réseaux : mêmes données, départs différents. Dropout : un seul réseau, T passages, un masque par passage.
def ensemble(X, y, XT, K, H, pas, graine, echelle, decrois):
    Z = ndtri(uniformes(graine, K * nb_poids(X.shape[1], H))).reshape(K, -1); return [sortie(reseau(X, y, H, pas, z, echelle, decrois), XT) for z in Z]


def avec_dropout(X, y, XT, H, pas, graine, echelle, decrois, p, T=200):
    w = reseau(X, y, H, pas, ndtri(uniformes(graine, nb_poids(X.shape[1], H))), echelle, decrois, p, uniformes(graine + 1000, pas * H)); U = uniformes(graine + 2000, T * H).reshape(T, H)
    return [sortie(w, XT, (u >= p) / (1 - p)) for u in U]


# Calendrier hégirien arithmétique : date grégorienne du 1er jour d'un mois hégirien, puis part de Ramadan de chaque mois.
# r[0] = décembre 2001, r[t + 1] = mois t (t = 0 : janvier 2002).
def date_hegire(an, mois):
    jj = 1 + math.ceil(29.5 * (mois - 1)) + (an - 1) * 354 + math.floor((3 + 11 * an) / 30) + 1948439.5 - 1
    return dt.date.fromordinal(int(jj - 1721424.5))


def parts_ramadan(n):
    R = [(date_hegire(a, 9), date_hegire(a, 10)) for a in range(1420, 1451)]; out = []
    for k in range(n):
        an, q = 2002 + (k - 1) // 12, (k - 1) % 12 + 1; d0, d1 = dt.date(an, q, 1), dt.date(an + q // 12, q % 12 + 1, 1)
        out.append(sum(max(0, (min(d1, b) - max(d0, a)).days) for a, b in R) / (d1 - d0).days)
    return np.array(out)


# La série réelle : 297 mois, janvier 2002 à septembre 2026 ; pi = inflation mensuelle en %.
I = np.array([float(l.split(",")[1]) for l in open("ipc_alger_2002_2026.csv", encoding="utf-8").read().split()[1:]])
pi = np.r_[np.nan, 100 * (I[1:] / I[:-1] - 1)]; N = len(I); r = parts_ramadan(N + 13)


# La référence du projet (module 3) : 12 mois, deux retards, Ramadan du mois et du mois d'avant, par moindres carrés.
def reference(fin):
    t = np.arange(3, fin); X = np.column_stack([np.eye(12)[t % 12], pi[t - 1], pi[t - 2], r[t + 1], r[t]])
    b = np.linalg.solve(X.T @ X, X.T @ pi[t]); return b, math.sqrt(np.sum((pi[t] - X @ b)**2) / (len(t) - 16))


# Inflation cumulée prévue sur H mois à partir du mois o, et écart-type normal de son erreur : sigma x racine(somme des c_j^2),
# où c_j = psi_0 + ... + psi_j (les chocs s'additionnent dans le cumul).
def prevoir(b, s, o, H):
    y1, y2, J = pi[o - 1], pi[o - 2], 1.0
    for t in range(o, o + H):
        y1, y2 = b[t % 12] + b[12] * y1 + b[13] * y2 + b[14] * r[t + 1] + b[15] * r[t], y1; J *= 1 + y1 / 100
    psi = [1.0, b[12]]
    while len(psi) < H:
        psi.append(b[12] * psi[-1] + b[13] * psi[-2])
    return 100 * (J - 1), s * math.sqrt(np.sum(np.cumsum(psi[:H])**2))


# Les réseaux à Alger. Réestimés chaque janvier de 2018 à 2025, avec les seules données connues ; variables centrées et réduites.
#   H = 1 : les 16 variables de la référence ; H = 12 : l'inflation des 12 derniers mois seule, pour prévoir les 12 suivants.
# Réglages (6 neurones, 300 pas, pénalité 0,03, dropout 10 % avec 12 neurones) choisis avant 2021. Sorties : o, y, m et s de la référence, puis avis.
def cumul(o, H):
    return 100 * (I[o + H - 1] / I[o - 1] - 1)


def variables(t):
    return np.column_stack([np.eye(12)[t % 12], pi[t - 1], pi[t - 2], r[t + 1], r[t]])


def avis_alger(H, K=10):
    O, Y, F, E, D = [], [], [], [], []
    for f0 in range(192, 277, 12):
        o = np.arange(f0, min(f0 + 11, 288 - H) + 1); b = reference(f0)
        if H == 1:
            t = np.arange(3, f0); X, y, XT = variables(t), pi[t], variables(o)
        else:
            k = np.arange(13, f0 - H + 1); X, y, XT = cumul(k - 12, 12)[:, None], cumul(k, H), cumul(o - 12, 12)[:, None]
        m, s, my, sy = X.mean(0), X.std(0), y.mean(), y.std(); X, XT, y = (X - m) / s, (XT - m) / s, (y - my) / sy
        remettre = lambda L: [(my + sy * a[0], sy**2 * a[1]) for a in L]
        E.append(remettre(ensemble(X, y, XT, K, 6, 300, 4400 + f0, 0.3, 0.03))); D.append(remettre(avec_dropout(X, y, XT, 12, 300, 4401 + f0, 0.3, 0.03, 0.1)))
        O.append(o); Y.append(cumul(o, H)); F += [prevoir(*b, q, H) for q in o]
    coller = lambda L: [tuple(np.concatenate([a[k][j] for a in L]) for j in (0, 1)) for k in range(len(L[0]))]
    return np.concatenate(O), np.concatenate(Y), np.array(F), coller(E), coller(D)


PERIODES = ((192, 228, "2018-2020"), (228, 288, "2021-2025"))


def tableau(H):
    o, y, F, E, D = avis_alger(H)
    for a, b, p in PERIODES:
        w = (o >= a) & (o + H <= b)
        for nom, A in (("référence", (F[:, 0], F[:, 1]**2, 0 * y)), ("un réseau", reunir(E[:1])), ("ensemble", reunir(E)), ("dropout", reunir(D))):
            l, u = bords(A); print(f"{p}, {nom:<9} : {bilan(y[w], l[w], u[w])} ; bruit {f(math.sqrt(A[1][w].mean()), 2)}, doute {f(math.sqrt(A[2][w].mean()), 2)}, erreur {f(math.sqrt(np.mean((y - A[0])[w]**2)), 2)}")


# Un trou dans les données : y = sin(3 x) + 0,15 e ; 120 points entre -1 et -0,2 et entre 0,4 et 1 ; rien au milieu, rien au-delà de 1.
# Dix échantillons ; on juge avec 40 nouvelles observations en chacun des 121 points de la grille.
def F0(x):
    return np.sin(3 * x)


def echantillon(k):
    u = uniformes(4410 + k, 240).reshape(120, 2); x = np.where(u[:, 0] < 0.5, -1 + 1.6 * u[:, 0], 0.4 + 1.2 * (u[:, 0] - 0.5)); return x, F0(x) + 0.15 * ndtri(u[:, 1])


def avis_trou(k, g, K=10):
    x, y = echantillon(k); X, G = x[:, None], g[:, None]; return ensemble(X, y, G, K, 10, 1000, 4430 + k, 2, 0), avec_dropout(X, y, G, 20, 1000, 4450 + k, 2, 0, 0.1)


def partie1():
    mu = np.array([4.0, 4.4, 3.8, 4.6, 4.2]); A = reunir([(np.array([m]), np.array([0.36])) for m in mu]); l, u = bords(A); y = 4.5; z = ndtri(0.9)
    print(f"cinq réseaux : moyenne {f(A[0][0], 2)}, bruit {f(A[1][0], 2)}, doute {f(A[2][0], 2)} ; intervalle à 80 % : {f(l[0], 2)} à {f(u[0], 2)} (sans le doute : {f(4.2 - z * 0.6, 2)} à {f(4.2 + z * 0.6, 2)})")
    print(f"si y = 4,5 : erreur quadratique moyenne des réseaux {f(np.mean((y - mu)**2), 2)} ; de leur moyenne {f((y - mu.mean())**2, 2)} ; différence = doute {f(np.mean((y - mu)**2) - (y - mu.mean())**2, 2)}")
    s = np.array([1, 1 + 2 * 2, 1 + 2 * 1, 1 + 2 * 2 + 2 * 1]); print(f"dropout, quatre masques : sorties {' '.join(f(v, 0) for v in s)} ; moyenne {f(s.mean(), 0)}, variance {f(s.var(), 0)}")


def partie2():
    g = -1 + np.arange(121) / 48; z = np.digitize(g, (-0.2, 0.3999, 1.0001)); noms = ("données à gauche", "trou", "données à droite", "au-delà"); T = np.zeros((3, 4, 4))
    for k in range(1, 11):
        E, D = avis_trou(k, g); y = F0(g) + 0.15 * ndtri(uniformes(4470 + k, 40 * 121)).reshape(40, 121)
        for j, A in enumerate((reunir(E[:1]), reunir(E), reunir(D))):
            l, u = bords(A); h = np.mean((y < l) | (y > u), 0)
            for q in range(4):
                w = z == q; T[j, q] += np.array([h[w].mean(), A[1][w].mean(), A[2][w].mean(), np.mean((A[0] - F0(g))[w]**2)]) / 10
    for j, nom in enumerate(("un réseau", "ensemble", "dropout")):
        for q in range(4):
            print(f"{nom:<9}, {noms[q]} : hors {f(100 * T[j, q, 0], 1)} %, bruit {f(math.sqrt(T[j, q, 1]), 2)}, doute {f(math.sqrt(T[j, q, 2]), 2)}, erreur sur la vraie courbe {f(math.sqrt(T[j, q, 3]), 2)}")


# Combien de réseaux ? Même laboratoire, premier échantillon, ensembles de 1 à 20 réseaux.
def partie3():
    g = -1 + np.arange(121) / 48; L = avis_trou(1, g, 20)[0]; t = (g > -0.2) & (g < 0.3999)
    for K in (1, 2, 5, 10, 20):
        A = reunir(L[:K]); print(f"{K:2d} {"réseau " if K == 1 else "réseaux"} : doute dans le trou {f(math.sqrt(A[2][t].mean()), 3)}, doute dans les données {f(math.sqrt(A[2][~t & (g <= 1)].mean()), 3)} ; erreur dans le trou {f(math.sqrt(np.mean((A[0] - F0(g))[t]**2)), 3)}")


def partie4():
    tableau(1)


# Combien de réseaux à Alger ? Un mois, 2021-2025. Erreur moyenne des réseaux = erreur de l'ensemble + doute.
def partie5():
    o, y, _, E, _ = avis_alger(1, 20); w = o >= 228
    for K in (1, 2, 5, 10, 20):
        A = reunir(E[:K]); l, u = bords(A); e1 = np.mean([np.mean((y - a[0])[w]**2) for a in E[:K]]); print(f"{K:2d} {"réseau " if K == 1 else "réseaux"} : {bilan(y[w], l[w], u[w])} ; erreur quadratique d'un réseau {f(e1, 2)} = ensemble {f(np.mean((y - A[0])[w]**2), 2)} + doute {f(A[2][w].mean(), 2)}")


def partie6():
    tableau(12)


# Le doute annonce-t-il l'erreur ? 96 mois de 2018 à 2025, coupés en deux selon le doute de l'ensemble.
def partie7():
    rangs = lambda v: np.argsort(np.argsort(v))
    for H in (1, 12):
        o, y, _, E, _ = avis_alger(H); A = reunir(E); d, e = np.sqrt(A[2]), np.abs(y - A[0]); h = d > np.sort(d)[len(d) // 2 - 1]
        print(f"{H:2d} mois : erreur absolue moyenne quand le doute est faible {f(e[~h].mean(), 2)}, quand il est fort {f(e[h].mean(), 2)} ; corrélation des rangs {f(np.corrcoef(rangs(d), rangs(e))[0, 1], 2)} ; doute moyen {f(d.mean(), 2)}")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
