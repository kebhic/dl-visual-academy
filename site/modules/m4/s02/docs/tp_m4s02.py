# ============================================================================================
#  Module 4, séance 4.2 — La régression quantile
#  Apprendre directement les deux bords d'un intervalle, avec une perte asymétrique
#  Partie 1 : nombres inventés ; 2 à 4 : SIMULATION ; 5 à 7 : données RÉELLES (IPC d'Alger, ONS et Banque d'Algérie)
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy et SciPy
#  python tp_m4s02.py        toutes les parties ;   python tp_m4s02.py 5    une seule partie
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


# Perte quantile au niveau tau : tau par point quand y dépasse q, 1 - tau par point quand y est dessous.
def perte(y, q, tau):
    return (y - q) * (tau - (y < q))


# Score d'intervalle à 80 % (séance 4.1), et bilan : part hors, largeur moyenne, score moyen.
def score(y, l, u, alpha=0.2):
    return (u - l) + 2 / alpha * (np.maximum(l - y, 0) + np.maximum(y - u, 0))


def bilan(y, l, u):
    return f"hors {f(100 * np.mean((y < l) | (y > u)), 1)} %, largeur {f(np.mean(u - l), 2)}, score {f(score(y, l, u).mean(), 2)}"


# Régression quantile exacte. La meilleure droite passe par p observations : on part de p observations indépendantes,
# puis on glisse d'une arête à l'autre tant que la perte baisse. h : les p observations où le résidu est nul.
def depart(X):
    Q, h = [], []
    for i, x in enumerate(X):
        v = x.astype(float)
        for q in Q:
            v = v - (q @ v) * q
        if math.sqrt(v @ v) > 1e-6 * max(1, math.sqrt(x @ x)):
            Q.append(v / math.sqrt(v @ v)); h.append(i)
        if len(h) == X.shape[1]:
            return np.array(h)


def regression_quantile(X, y, tau):
    h = depart(X); p = X.shape[1]; tau += 1e-6        # décalage infime : la solution devient unique quand n x tau est entier
    while True:
        B = np.linalg.inv(X[h]); b = B @ y[h]; r = y - X @ b; A = X @ B
        psi = tau - (r < 0); psi[h] = 0; g = -psi @ A
        pente = np.r_[g + 1 - tau, -g + tau]; k = int(np.argmin(pente))
        if pente[k] > -1e-9:                                               # aucune arête ne descend : fini
            return b
        j = k % p; a = A[:, j] * (1 if k < p else -1); a[h] = 0
        t = np.full(len(y), -1.0); q = np.abs(a) > 1e-12; t[q] = r[q] / a[q]; s = np.where(t > 0)[0]; s = s[np.argsort(t[s], kind="stable")]
        h[j] = s[np.argmax(pente[k] + np.cumsum(np.abs(a[s])) >= 0)]       # la perte remonte : on s'arrête là


# Réseau quantile : une couche cachée tanh, deux sorties. l = sortie 1 ; u = l + softplus(sortie 2) : les bords ne se croisent jamais.
# Perte : somme des pertes quantiles à 10 et 90 % ; gradient écrit à la main ; descente Adam sur tout l'échantillon.
def reseau_quantile(x, y, H, pas, graine, taux=0.01):
    Z = ndtri(uniformes(graine, 4 * H)); w = [Z[:H], Z[H:2 * H], Z[2 * H:].reshape(2, H).T * 0.3, np.array([-1.0, 1.0])]; m = [0 * a for a in w]; v = [0 * a for a in w]; n = len(y)
    for k in range(1, pas + 1):
        C = np.tanh(np.outer(x, w[0]) + w[1]); S = C @ w[2] + w[3]; l = S[:, 0]; u = l + np.log1p(np.exp(S[:, 1]))
        gl = ((y < l) - 0.1) / n; gu = ((y < u) - 0.9) / n; G = np.column_stack([gl + gu, gu / (1 + np.exp(-S[:, 1]))]); D = (G @ w[2].T) * (1 - C**2)
        for i, g in enumerate((D.T @ x, D.sum(0), C.T @ G, G.sum(0))):
            m[i] = 0.9 * m[i] + 0.1 * g; v[i] = 0.999 * v[i] + 0.001 * g**2; w[i] = w[i] - taux * (m[i] / (1 - 0.9**k)) / (np.sqrt(v[i] / (1 - 0.999**k)) + 1e-8)

    def predire(x):
        S = np.tanh(np.outer(x, w[0]) + w[1]) @ w[2] + w[3]; return np.column_stack([S[:, 0], S[:, 0] + np.log1p(np.exp(S[:, 1]))])
    return predire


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


# Trois intervalles à 80 % pour l'inflation cumulée des H mois suivants, chaque mois depuis janvier 2008 :
#   "normal"  : la référence du module 3, plus ou moins 1,28 écart-type ;
#   "complet" : régression quantile. H = 1 : les 16 variables de la référence, chaque janvier ;
#               H = 12 : une constante et l'inflation des 12 derniers mois, chaque mois ;
#   "sobre"   : la référence, plus les quantiles à 10 et 90 % de ses erreurs déjà connues (au moins 36).
# Colonnes : origine o (mois connus), observé y, puis bas et haut de chaque méthode.
DEBUT = 72; NOMS = ("normal", "complet", "sobre")


def cumul(o, H):
    return 100 * (I[o + H - 1] / I[o - 1] - 1)


def variables(t):
    return np.column_stack([np.eye(12)[t % 12], pi[t - 1], pi[t - 2], r[t + 1], r[t]])


def intervalles(H):
    O = np.arange(DEBUT, N - H + 1); y = cumul(O, H); A = {q: reference(q) for q in range(DEBUT, N, 12)}; z = ndtri(0.9)
    P = np.array([prevoir(*A[o - o % 12], o, H) for o in O]); e = y - P[:, 0]; L = np.full((len(O), 4), np.nan)
    for i, o in enumerate(O):
        if H == 1:
            if i == 0 or o % 12 == 0:
                t = np.arange(3, o); X = variables(t); b = np.column_stack([regression_quantile(X, pi[t], q) for q in (0.1, 0.9)])
            x = variables(np.array([o]))
        else:
            k = np.arange(13, o - H + 1); X = np.column_stack([np.ones(len(k)), cumul(k - 12, 12)]); b = np.column_stack([regression_quantile(X, cumul(k, H), q) for q in (0.1, 0.9)]); x = np.array([[1, cumul(o - 12, 12)]])
        L[i, :2] = np.sort((x @ b)[0])                                     # bords remis dans l'ordre s'ils se croisent
        if i >= 36 + H:
            c = e[:i - H + 1]; L[i, 2:] = P[i, 0] + np.array([regression_quantile(np.ones((len(c), 1)), c, q)[0] for q in (0.1, 0.9)])
    return np.column_stack([O, y, P[:, 0] - z * P[:, 1], P[:, 0] + z * P[:, 1], L])


# Comparer deux scores (Diebold et Mariano) : comme en 4.1 : écart moyen et t, avec H - 1 autocovariances (Bartlett).
def test_ecart(d, H):
    n = len(d); z = d - d.mean(); v = z @ z / n
    for k in range(1, H):
        v += 2 * (1 - k / H) * (z[k:] @ z[:-k]) / n
    return d.mean(), d.mean() / math.sqrt(v / n)


def tableau(H):
    T = intervalles(H)
    for a, b, p in ((192, 228, "2018-2020"), (228, 288, "2021-2025")):
        for j, m in enumerate(NOMS):
            w = (T[:, 0] >= a) & (T[:, 0] + H <= b); y, l, u = T[w, 1], T[w, 2 * j + 2], T[w, 2 * j + 3]; s = score(y, l, u); fin = ""
            if j == 0:
                s1 = s
            else:
                q = test_ecart(s - s1, H); fin = f" ; écart au normal {f(q[0], 2)}, t = {f(q[1], 2)}"
            print(f"{p}, {m:<7} : {bilan(y, l, u)} ; dessous {f(100 * np.mean(y < l), 1)} %, dessus {f(100 * np.mean(y > u), 1)} %{fin}")


def partie1():
    y = np.array([1.0, 2, 3, 5, 9])
    for tau in (0.5, 0.7, 0.9):
        print(f"tau = {f(tau, 1)} : perte totale en q = 1, 2, 3, 5, 9 : {' '.join(f(perte(y, q, tau).sum(), 1) for q in y)} ; régression quantile : {f(regression_quantile(np.ones((5, 1)), y, tau)[0], 1)}")


# Éventail : y = 1 + 2 x + (0,5 + x) e, avec x entre 0 et 2 et e normale. 400 observations, puis 20 000 nouvelles.
def partie2():
    def tirer(graine, n):
        u = uniformes(graine, 2 * n).reshape(n, 2); x = 2 * u[:, 0]; return x, 1 + 2 * x + (0.5 + x) * ndtri(u[:, 1])
    (x, y), (xt, yt) = tirer(4201, 400), tirer(4202, 20000); X, XT = np.column_stack([np.ones(400), x]), np.column_stack([np.ones(20000), xt]); b = {}; z = ndtri(0.9)
    for tau in (0.1, 0.5, 0.9):
        v = b[tau] = regression_quantile(X, y, tau); print(f"tau = {f(tau, 1)} : constante {f(v[0], 2)} (vraie {f(1 + 0.5 * ndtri(tau), 2)}), pente {f(v[1], 2)} (vraie {f(2 + ndtri(tau), 2)})")
    m = np.linalg.solve(X.T @ X, X.T @ y); s = math.sqrt(np.sum((y - X @ m)**2) / 398); print(f"moindres carrés : constante {f(m[0], 2)}, pente {f(m[1], 2)}, écart-type {f(s, 2)}")
    for k, l, u in (("normal", XT @ m - z * s, XT @ m + z * s), ("quantile", XT @ b[0.1], XT @ b[0.9]), ("vrai", 1 + 2 * xt - z * (0.5 + xt), 1 + 2 * xt + z * (0.5 + xt))):
        h = (yt < l) | (yt > u); print(f"{k:<8} : {bilan(yt, l, u)} ; hors pour x < 0,5 : {f(100 * h[xt < 0.5].mean(), 1)} %, pour x > 1,5 : {f(100 * h[xt > 1.5].mean(), 1)} %")


# Une courbe : y = sin(2 pi x) + (0,1 + 0,6 x) e, avec x entre 0 et 1. Droites quantiles contre réseau quantile.
def partie3():
    def tirer(graine, n):
        u = uniformes(graine, 2 * n).reshape(n, 2); x = u[:, 0]; return x, np.sin(2 * math.pi * x) + (0.1 + 0.6 * x) * ndtri(u[:, 1])
    (x, y), (xt, yt) = tirer(4203, 400), tirer(4204, 20000); X, XT = np.column_stack([np.ones(400), x]), np.column_stack([np.ones(20000), xt])
    g = reseau_quantile(4 * x - 2, y, 10, 3000, 4205)(4 * xt - 2); c = np.sin(2 * math.pi * xt); s = ndtri(0.9) * (0.1 + 0.6 * xt)
    for k, l, u in (("droites", XT @ regression_quantile(X, y, 0.1), XT @ regression_quantile(X, y, 0.9)), ("réseau", g[:, 0], g[:, 1]), ("vrai", c - s, c + s)):
        h = (yt < l) | (yt > u); print(f"{k:<7} : {bilan(yt, l, u)} ; hors par quart de x : {' '.join(f(100 * h[np.minimum(4 * xt, 3).astype(int) == q].mean(), 1) for q in range(4))}")


# Trop de coefficients : y est un bruit normal sans lien avec les 15 variables. Part hors de l'intervalle, sur l'échantillon et en dehors.
def partie4(reps=100):
    for p in (2, 16):
        for n in (60, 120, 240, 480):
            z = ndtri(uniformes(4206, reps * (n + 50) * p)).reshape(reps, n + 50, p); a = d = 0
            for V in z:
                y = V[:, -1]; X = np.column_stack([np.ones(n + 50), V[:, :-1]]); l, u = (X @ regression_quantile(X[:n], y[:n], q) for q in (0.1, 0.9)); h = (y < l) | (y > u)
                a += np.mean(h[:n] & (np.abs(y - l)[:n] > 1e-9) & (np.abs(y - u)[:n] > 1e-9)); d += h[n:].mean()
            print(f"{p:2d} coefficients, n = {n:3d} : hors {f(100 * a / reps, 1)} % sur l'échantillon, {f(100 * d / reps, 1)} % sur de nouvelles données")


def partie5():
    tableau(1)


def partie6():
    tableau(12)


# Les pentes : inflation des 12 mois suivants selon l'inflation des 12 derniers mois, sur toutes les données (origines de janvier 2003 à septembre 2025).
def partie7():
    k = np.arange(13, N - 12 + 1); x, y = cumul(k - 12, 12), cumul(k, 12); print(f"{len(k)} observations qui se chevauchent")
    for tau in (0.1, 0.25, 0.5, 0.75, 0.9):
        b = regression_quantile(np.column_stack([np.ones(len(k)), x]), y, tau); print(f"tau = {f(tau, 2)} : constante {f(b[0], 2)}, pente {f(b[1], 2)} ; quantile prévu si l'inflation passée vaut 2, 5, 9 % : {' '.join(f(b[0] + b[1] * v, 1) for v in (2, 5, 9))}")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
