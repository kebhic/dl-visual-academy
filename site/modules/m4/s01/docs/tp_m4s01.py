# ============================================================================================
#  Module 4, séance 4.1 — Que vaut un intervalle ?
#  Couverture, largeur, score d'intervalle : juger une prévision qui dit son incertitude
#  Partie 1 : nombres inventés ; 2 et 3 : SIMULATION ; 4 : calcul exact ; 5 à 7 : données RÉELLES (IPC d'Alger, ONS et Banque d'Algérie)
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy et SciPy
#  python tp_m4s01.py        toutes les parties ;   python tp_m4s01.py 5    une seule partie
# ============================================================================================
import datetime as dt
import math
import sys
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import binom, chi2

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


# Score d'intervalle : largeur, plus une amende de 2/alpha par point de dépassement. Plus il est petit, mieux c'est.
def largeur(l, u):
    return u - l


def amende(y, l, u, alpha):
    return 2 / alpha * (np.maximum(l - y, 0) + np.maximum(y - u, 0))


def score(y, l, u, alpha):
    return largeur(l, u) + amende(y, l, u, alpha)


# Score attendu quand y suit une loi normale centrée réduite et que l'intervalle est [-c ; c].
# Dépassement moyen d'un côté : phi(c) - c (1 - Phi(c)).
def score_theorique(c, alpha):
    return 2 * c + 2 / alpha * 2 * (np.exp(-c**2 / 2) / math.sqrt(2 * math.pi) - c * ndtr(-c))


# Deux tests sur la suite des sorties h (1 = hors de l'intervalle), par rapport de vraisemblance, loi du khi-deux à 1 degré :
# fréquence (Kupiec) : la part de sorties est-elle alpha ?  indépendance (Christoffersen) : une sortie en annonce-t-elle une autre ?
def xlog(n, p):
    return 0.0 if n == 0 else n * math.log(p)


def test_frequence(h, alpha):
    n, x = len(h), int(h.sum()); LR = 2 * (xlog(x, x / n) + xlog(n - x, 1 - x / n) - xlog(x, alpha) - xlog(n - x, 1 - alpha))
    return chi2.sf(LR, 1)


def test_independance(h):
    a, b = h[:-1], h[1:]; n01, n00, n11, n10 = (int(v.sum()) for v in (~a & b, ~a & ~b, a & b, a & ~b))
    p0, p1, p = n01 / (n00 + n01), n11 / (n10 + n11), (n01 + n11) / len(b)
    LR = 2 * (xlog(n01, p0) + xlog(n00, 1 - p0) + xlog(n11, p1) + xlog(n10, 1 - p1) - xlog(n01 + n11, p) - xlog(n00 + n10, 1 - p))
    return p0, p1, chi2.sf(LR, 1)


# Comparer deux scores (Diebold et Mariano) : moyenne des écarts divisée par son erreur-type, avec H - 1 autocovariances (Bartlett).
def test_ecart(d, H):
    n = len(d); z = d - d.mean(); v = z @ z / n
    for k in range(1, H):
        v += 2 * (1 - k / H) * (z[k:] @ z[:-k]) / n
    return d.mean(), d.mean() / math.sqrt(v / n)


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


# Trois prévisions de l'inflation cumulée sur H mois, faites chaque mois depuis janvier 2008, avec leur écart-type d'erreur :
#   "référence" : le modèle du module 3, réestimé chaque janvier ;
#   "moyenne"   : la moyenne des mêmes mois des années passées ; écart-type des écarts à ces moyennes ;
#   "naïve"     : la même période un an avant ; racine de la moyenne des carrés des erreurs passées de cette règle.
# Colonnes : origine o (mois connus), valeur observée y, prévision m, écart-type s.
DEBUT, TEST = 72, 228


def previsions(H, methode):
    x = 100 * (I[H:] / I[:-H] - 1); A = {q: reference(q) for q in range(DEBUT, N, 12)}; out = []      # x[k] : k + 1 mois connus
    for o in range(DEBUT, N - H + 1):
        k = np.arange(o - H); g = k % 12
        if methode == "référence":
            m, s = prevoir(*A[o - o % 12], o, H)
        elif methode == "moyenne":
            M12 = np.array([x[k][g == j].mean() for j in range(12)]); m, s = M12[(o - 1) % 12], math.sqrt(np.sum((x[k] - M12[g])**2) / (len(k) - 12))
        else:
            j = np.arange(12, o - H); m, s = x[o - 13], math.sqrt(np.mean((x[j] - x[j - 12])**2))
        out.append((o, x[o - 1], m, s))
    return np.array(out)


# Notes d'une méthode sur une période : sorties h, largeurs l, amendes a ; puis le tableau comparatif.
METHODES = ("référence", "moyenne", "naïve"); PERIODES = ((192, 228, "2018-2020"), (228, 288, "2021-2025"))


def fenetre(P, H, p):
    return P[(P[:, 0] >= p[0]) & (P[:, 0] + H <= p[1])]


def noter(P, alpha, k=1):
    q = k * ndtri(1 - alpha / 2) * P[:, 3]; return np.abs(P[:, 1] - P[:, 2]) > q, 2 * q, amende(P[:, 1], P[:, 2] - q, P[:, 2] + q, alpha)


def tableau(H, alpha):
    for p in PERIODES:
        for m in METHODES:
            h, l, a = noter(fenetre(previsions(H, m), H, p), alpha); s = l + a; fin = ""
            if m == "référence":
                ref = s
            else:
                q = test_ecart(s - ref, H); fin = f" ; écart à la référence {f(q[0], 2)}, t = {f(q[1], 2)}"
            print(f"{p[2]}, {m:<9} : {len(h)} prévisions, hors {f(100 * h.mean(), 1)} %, largeur {f(l.mean(), 2)} + amende {f(a.mean(), 2)} = score {f(s.mean(), 2)}{fin}")


def partie1():
    y = np.array([3.2, 5.0, 1.5, 4.1, 2.6]); A, B = score(y, 2, 4, 0.2), score(y, 1, 6, 0.2); t = lambda v: " ".join(f(x, 1) for x in v)
    print("observations : " + t(y)); print(f"A = [2 ; 4] : scores {t(A)} ; moyenne {f(A.mean(), 1)}, couverture {f(100 * np.mean((y >= 2) & (y <= 4)), 0)} %")
    print(f"B = [1 ; 6] : scores {t(B)} ; moyenne {f(B.mean(), 1)}, couverture {f(100 * np.mean((y >= 1) & (y <= 6)), 0)} %")


def partie2(n=20000):
    y = ndtri(uniformes(4101, n))
    for c in (0.5, 0.8, 1, 1.28, 1.6, 2, 3):
        t = score_theorique(c, 0.2); print(f"c = {f(c, 2)} : couverture {f(100 * (1 - 2 * ndtr(-c)), 1)} %, largeur {f(2 * c, 2)} + amende {f(t - 2 * c, 2)} = score {f(t, 2)} ; simulé {f(score(y, -c, c, 0.2).mean(), 2)}")
    c = np.arange(1, 401) / 100; print(f"minimum en c = {f(c[np.argmin(score_theorique(c, 0.2))], 2)} ; quantile normal à 90 % : {f(ndtri(0.9), 4)}")


# Trois prévisionnistes, une même couverture de 80 %. L'écart-type vaut 0,5 les mois calmes et 1,5 les mois agités.
def partie3(n=20000):
    u = uniformes(4102, 3 * n).reshape(n, 3); s = np.where(u[:, 0] < 0.5, 0.5, 1.5); y = s * ndtri(u[:, 1])
    bas, haut = 0.0, 5.0
    for _ in range(60):
        m = (bas + haut) / 2
        if 1 - ndtr(-m / 0.5) - ndtr(-m / 1.5) < 0.8:
            bas = m
        else:
            haut = m
    print(f"demi-largeur constante qui couvre 80 % en moyenne : {f(m, 3)}")
    for k, q in (("attentif", ndtri(0.9) * s), ("constant", np.full(n, m)), ("tricheur", np.where(u[:, 2] < 0.8, 10.0, 0.0))):
        d = np.abs(y) <= q; print(f"{k:<8} : couverture {f(100 * d.mean(), 1)} % (mois calmes {f(100 * d[s == 0.5].mean(), 1)}, agités {f(100 * d[s == 1.5].mean(), 1)}), largeur {f(np.mean(2 * q), 2)}, score {f(score(y, -q, q, 0.2).mean(), 2)}")


def partie4():
    for n in (36, 60, 120, 600):
        a, b = int(binom.ppf(0.025, n, 0.2)), int(binom.ppf(0.975, n, 0.2)); puis = lambda p: 1 - (binom.cdf(b, n, p) - binom.cdf(a - 1, n, p))
        print(f"n = {n} : entre {a} et {b} sorties ({f(100 * a / n, 1)} à {f(100 * b / n, 1)} %), rien à dire ; chances de voir 30 % au lieu de 20 : {f(100 * puis(0.3), 0)} %, 40 % : {f(100 * puis(0.4), 0)} %")


def partie5():
    tableau(1, 0.2)
    for m in METHODES:
        h = noter(fenetre(previsions(1, m), 1, PERIODES[1]), 0.2)[0]; q = test_independance(h)
        print(f"2021-2025, {m:<9} : {h.sum()} sorties sur {len(h)} ; p (fréquence) {f(test_frequence(h, 0.2), 3)} ; sortie après un mois dedans {f(100 * q[0], 1)} %, après une sortie {f(100 * q[1], 1)} %, p (indépendance) {f(q[2], 3)}")


def partie6():
    tableau(12, 0.2)


def partie7():
    for H in (1, 12):
        P = previsions(H, "référence")
        for k in (0.5, 0.75, 1, 1.25, 1.5, 2, 3):
            t = []
            for p in PERIODES:
                h, l, a = noter(fenetre(P, H, p), 0.2, k); t.append(f"{p[2]} {f(100 * h.mean(), 1)} % hors, score {f(np.mean(l + a), 2)}")
            print(f"{H:2d} mois, largeur x {f(k, 2)} : " + " ; ".join(t))


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
