# ============================================================================================
#  Module 4, séance 4.5 — Les ruptures de niveau
#  Surveiller les erreurs (CUSUM), tester une rupture (sup-F), suivre un niveau qui bouge (filtre de Kalman)
#  Partie 1 : nombres inventés ; 2 et 3 : SIMULATION ; 4 à 7 : données RÉELLES (IPC d'Alger, ONS et Banque d'Algérie)
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy et SciPy
#  python tp_m4s05.py        toutes les parties ;   python tp_m4s05.py 5    une seule partie
# ============================================================================================
import datetime as dt
import math
import sys
import numpy as np
from scipy.special import ndtri
from scipy.stats import f as loi_F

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


# Surveillance CUSUM (Page, 1954) des erreurs réduites z. haut : somme des dépassements vers le haut ; bas : vers le bas.
# k : tolérance par mois ; h : seuil d'alarme. Après une alarme, les deux compteurs repartent de zéro.
def cusum(z, k, h):
    a = b = 0.0; H, B, alarme = [], [], []
    for x in z:
        a, b = max(0.0, a + x - k), max(0.0, b - x - k); H.append(a); B.append(b); alarme.append(1 if a > h else -1 if b > h else 0)
        if alarme[-1]:
            a = b = 0.0
    return np.array(H), np.array(B), np.array(alarme)


# Test sup-F (Quandt ; Andrews, 1993) : une rupture de la constante à une date inconnue, entre 15 % et 85 % de l'échantillon.
# X : régresseurs qui restent stables. Pour chaque date, F compare la régression avec et sans la marche ; on garde le plus grand.
def marches(X):
    n = len(X); d = np.arange(math.floor(0.15 * n), math.floor(0.85 * n)); D = (np.arange(n)[:, None] >= d).astype(float)     # d : premier mois du nouveau niveau
    E = D - X @ np.linalg.solve(X.T @ X, X.T @ D); return d, E, (E**2).sum(0), n, X.shape[1], X


def sup_F(m, y):
    d, E, s, n, p, X = m; u = y - X @ np.linalg.solve(X.T @ X, X.T @ y); g = (E.T @ u)**2 / s; F = g / ((u @ u - g) / (n - p - 1)); return F.max(), d[np.argmax(F)], F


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


# Niveau mobile (Harvey, 1989) : pi_t = niveau_t + saison + Ramadan + bruit ; niveau_t = niveau_(t-1) + choc. q = variance du choc / variance du bruit.
# État : le niveau, 11 effets de mois (somme nulle), 2 effets du Ramadan. Départ très vague ; les 17 premiers mois ne comptent pas dans la vraisemblance.
# Sortie, pour chaque mois : état estimé, sa variance (en unités de bruit), variance du bruit, log-vraisemblance cumulée.
rm0 = r[1:200].mean()


def regresseurs(t):
    D = np.eye(12)[t % 12]; return np.column_stack([np.ones(len(t)), D[:, 1:] - D[:, :1], r[t + 1] - rm0, r[t] - rm0])


def kalman(q):
    G = regresseurs(np.arange(N)); a = np.zeros(14); P = np.eye(14) * 1e4; ss = ll = 0.0; m = 0; A = {}
    for t in range(1, N):
        P = P.copy(); P[0, 0] += (t > 1) * q; g = G[t]; v = pi[t] - g @ a; Pg = P @ g; F = g @ Pg + 1; K = Pg / F
        a = a + K * v; P = P - np.outer(K, Pg)
        if t > 17:
            ss += v**2 / F; ll += math.log(F); m += 1
        A[t + 1] = a, P, ss / max(m, 1), -0.5 * (m * math.log(ss / m) + ll) if m else math.nan      # clé : nombre de mois connus
    return A


QS = (0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)


def prevoir_niveau(A, q, o, H):                              # inflation cumulée des H mois suivants, et écart-type de l'erreur
    G = regresseurs(np.arange(o, o + H)); a, P, s2, _ = A[o]; c = G.sum(0); return 100 * (np.prod(1 + G @ a / 100) - 1), math.sqrt(s2 * (c @ P @ c + H + q * np.sum(np.arange(1, H + 1)**2)))


# Erreurs à un mois de la référence, réduites par l'écart-type annoncé : origines de janvier 2008 à août 2026.
def cumul(o, H):
    return 100 * (I[o + H - 1] / I[o - 1] - 1)


def nom_mois(t):                                             # t : rang du mois, 1 = janvier 2002
    return f"{(t - 1) % 12 + 1:02d}/{2002 + (t - 1) // 12}"


def erreurs_reduites():
    A = {q: reference(q) for q in range(72, N, 12)}; P = [prevoir(*A[o - o % 12], o, 1) for o in range(72, N)]; return np.array([(cumul(o, 1) - p[0]) / p[1] for o, p in zip(range(72, N), P)])


# Régresseurs stables du sup-F : les douze mois et les deux effets du Ramadan.
def stables(t):
    return np.column_stack([np.eye(12)[t % 12], r[t + 1], r[t]])


def partie1():
    H, _, al = cusum([0.8, 1.5, -0.2, 1.9, 1.2, 1.1], 0.5, 3); print(f"CUSUM, k = 0,5, h = 3 : compteur {' '.join(f(v, 1) for v in H)} ; alarme au mois {np.argmax(al != 0) + 1}")
    a, P = 4.0, 1.0
    for y in (6, 5.5, 3.75):
        K = P / (P + 3); a += K * (y - a); P = (1 - K) * P + 0.25; print(f"Kalman, observation {f(y, 2)} : gain {f(K, 2)}, niveau {f(a, 2)}, variance avant le mois suivant {f(P, 2)}")


# Laboratoire CUSUM : 2000 histoires de 120 mois. Sans rupture : part des histoires avec une fausse alarme. Avec une hausse de delta écarts-types
# dès le premier mois : délai médian, part détectée en 12 et 24 mois.
def partie2(reps=2000):
    z = ndtri(uniformes(4501, reps * 120)).reshape(reps, 120)

    def premiere(z, k, h):
        a = b = np.zeros(len(z)); T = np.full(len(z), np.inf)
        for i in range(120):
            a, b = np.maximum(0, a + z[:, i] - k), np.maximum(0, b - z[:, i] - k); T[np.isinf(T) & ((a > h) | (b > h))] = i + 1
        return T
    for k, h in ((0.5, 4), (0.5, 5), (0.25, 8)):
        print(f"k = {f(k, 2)}, h = {f(h, 0)} : fausse alarme en dix ans {f(100 * np.mean(premiere(z, k, h) <= 120), 1)} %")
        for d in (0.5, 1, 2):
            T = premiere(z + d, k, h); print(f"   hausse de {f(d, 1)} écart-type : délai médian {f(np.sort(T)[reps // 2 - 1], 0)} mois, détectée en 12 mois {f(100 * np.mean(T <= 12), 1)} %, en 24 mois {f(100 * np.mean(T <= 24), 1)} %")


# Laboratoire sup-F, avec les mois et le Ramadan d'Alger comme régresseurs (295 mois). Seuil à 5 % sans rupture ; puissance avec trois ruptures.
def partie3(reps=1000):
    t = np.arange(2, N); n = len(t); m = marches(stables(t)); z = ndtri(uniformes(4502, reps * n)).reshape(reps, n); S = np.array([sup_F(m, y)[0] for y in z]); s = np.sort(S)[math.ceil(0.95 * reps) - 1]; s1 = loi_F.ppf(0.95, 1, n - 15)
    print(f"{n} mois, {len(m[0])} dates essayées ; seuil du sup-F à 5 % : {f(s, 2)} ; seuil si la date était connue : {f(s1, 2)} ; sup-F dépasse ce dernier dans {f(100 * np.mean(S > s1), 1)} % des cas")
    for a, b, d, nom in ((150, n, 0.5, "durable, au milieu"), (226, n, 0.5, "durable, depuis décembre 2020"), (226, 261, 0.5, "36 mois seulement, puis retour"), (226, 261, 1, "36 mois seulement, puis retour")):
        w = np.zeros(n); w[a - 1:b] = d; print(f"hausse de {f(d, 1)} écart-type, {nom} : rupture détectée {f(100 * np.mean([sup_F(m, y + w)[0] > s for y in z]), 1)} %")


def partie4():
    z = erreurs_reduites(); o = np.arange(72, N)
    for k, h in ((0.5, 4), (0.5, 5), (0.25, 8)):
        a = cusum(z, k, h)[2]; print(f"k = {f(k, 2)}, h = {f(h, 0)} : alarmes " + ", ".join(nom_mois(q + 1) + (" (hausse)" if v > 0 else " (baisse)") for q, v in zip(o, a) if v))
    an = 2002 + o // 12
    for b in ((2008, 2017), (2018, 2020), (2021, 2023), (2024, 2025)):
        print(f"{b[0]}-{b[1]} : erreur réduite moyenne {f(z[(an >= b[0]) & (an <= b[1])].mean(), 2)}")


def partie5():
    for a, b in ((3, N), (3, 228), (121, N)):
        t = np.arange(a - 1, b); F = sup_F(marches(stables(t)), pi[t]); fin = f" ; F en 09/2020 : {f(F[2][225 - a - math.floor(0.15 * len(t))], 2)}" if b == N else ""; print(f"{nom_mois(a)} à {nom_mois(b)} : sup-F {f(F[0], 2)}, meilleure date {nom_mois(t[F[1]] + 1)}{fin}")


def partie6():
    A = [kalman(q) for q in QS]
    for fin in (192, 228, 252, N):
        L = np.array([a[fin][3] for a in A]); print(f"données jusqu'à {nom_mois(fin)} : q le plus vraisemblable {np.format_float_positional(QS[int(np.argmax(L))], trim='-')} ; perte de log-vraisemblance pour q = 0 : {f(L.max() - L[0], 2)}, pour q = 0,01 : {f(L.max() - L[5], 2)}")
    for o in (192, 228, 240, 252, 264, 276, 288, N):
        print(f"niveau en {nom_mois(o)}, en % par an : q = 0 : {f(12 * A[0][o][0][0], 1)} ; q = 0,001 : {f(12 * A[3][o][0][0], 1)} ; q = 0,01 : {f(12 * A[5][o][0][0], 1)}")


# Prévisions de 2018 à 2025 : la référence, puis le niveau mobile avec q estimé chaque janvier, puis avec q fixé.
def partie7():
    A = [kalman(q) for q in QS]; B = {q: reference(q) for q in range(72, N, 12)}; z = ndtri(0.9); choix = lambda o: int(np.argmax([a[o - o % 12][3] for a in A]))
    for H in (1, 12):
        o = np.arange(192, 288 - H + 1); y = cumul(o, H); L = [("référence", [prevoir(*B[k - k % 12], k, H) for k in o]), ("q estimé", [prevoir_niveau(A[choix(k)], QS[choix(k)], k, H) for k in o])]
        L += [(nom, [prevoir_niveau(A[j], QS[j], k, H) for k in o]) for j, nom in ((0, "q = 0"), (3, "q = 0.001"), (5, "q = 0.01"), (7, "q = 0.1"))]
        for nom, P in L:
            P = np.array(P); l, u = P[:, 0] - z * P[:, 1], P[:, 0] + z * P[:, 1]; a, b = o + H <= 228, o >= 228; print(f"{H:2d} mois, {nom:<9} : 2018-2020 {bilan(y[a], l[a], u[a])} ; 2021-2025 {bilan(y[b], l[b], u[b])}")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
