# ============================================================================================
#  Module 4, séance 4.3 — Les intervalles conformes
#  Trier les erreurs passées, lire un rang : une couverture garantie, et ses limites
#  Parties 1 à 4 : nombres inventés et données SIMULÉES ; parties 5 à 7 : données RÉELLES (IPC d'Alger, ONS et Banque d'Algérie)
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy et SciPy
#  python tp_m4s03.py        toutes les parties ;   python tp_m4s03.py 5    une seule partie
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


# Quantile conforme : le rang k = plafond de (n + 1)(1 - alpha) parmi les n scores triés ; infini si k > n.
# (Le terme 1e-9 évite qu'une erreur d'arrondi fasse passer un entier au rang suivant.)
def rang(n, alpha):
    return math.ceil((n + 1) * (1 - alpha) - 1e-9)


def quantile_conforme(scores, alpha):
    k = rang(len(scores), alpha)
    return math.inf if k > len(scores) else 0.0 if k < 1 else np.sort(scores)[k - 1]


# Trois lois d'erreurs simulées, toutes de moyenne nulle : normale, Student à 3 degrés de liberté, exponentielle centrée.
# La loi de Student à 3 degrés se fabrique avec quatre normales : z0 / racine((z1^2 + z2^2 + z3^2) / 3).
def erreurs_simulees(loi, u):
    if loi == "normale":
        return ndtri(u[..., 0])
    if loi == "exponentielle":
        return -np.log(u[..., 0]) - 1
    z = ndtri(u); return z[..., 0] / np.sqrt(np.sum(z[..., 1:4]**2, -1) / 3)


# Intervalles qui avancent dans le temps. e : erreurs ; h : délai avant de connaître une erreur (h mois).
# Pour chaque date i >= debut : demi-largeur q[i] calculée avec les seules erreurs connues (indices k <= i - h).
#   "fixe" : les erreurs connues à la date debut, pour toujours ; "croissant" : toutes les erreurs connues ;
#   "adaptatif" : comme "croissant", mais alpha bouge : alpha <- alpha + gamma (cible - 1 si l'erreur sort, 0 sinon).
def avancer(e, h, debut, alpha, methode, gamma=0.05):
    s = np.abs(e); n = len(e); q = np.full(n, np.nan); a = alpha
    for i in range(debut, n):
        if methode == "adaptatif" and i - h >= debut:
            a += gamma * (alpha - (s[i - h] > q[i - h]))
        connus = s[:(debut if methode == "fixe" else i) - h + 1]
        q[i] = math.inf if a <= 0 else 0.0 if a >= 1 else quantile_conforme(connus, a)
    return q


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


# Erreurs hors échantillon depuis janvier 2008 (mois 72) ; le modèle est réestimé chaque janvier.
DEBUT, TEST = 72, 228


def erreurs_alger(H):
    A = {q: reference(q) for q in range(DEBUT, N, 12)}; O = range(DEBUT, N - H + 1)
    P = [prevoir(*A[12 * (o // 12)], o, H) for o in O]
    return np.array([100 * (I[o + H - 1] / I[o - 1] - 1) for o in O]) - np.array([p[0] for p in P]), np.array([p[1] for p in P])


# Bilan d'une période : part des erreurs hors de l'intervalle, largeur médiane, part d'intervalles infinis.
def bilan(e, q):
    hors = np.abs(e) > q; return f"{f(100 * hors.mean(), 1)} % hors, largeur médiane {f(2 * float(np.median(q)), 2)}, infinis {f(100 * np.isinf(q).mean(), 1)} %"


# Tableau comparatif : normal et trois versions conformes, en validation (2018-2020) et au test (2021-2025).
def tableau(H, alphas):
    e, s = erreurs_alger(H); d = TEST - DEBUT; v = d - 36; fin = 288 - H + 1 - DEBUT
    for a, z in alphas:
        for nom in ("normal", "fixe", "croissant", "adaptatif"):
            q = z * s if nom == "normal" else np.r_[avancer(e, H, v, a, nom)[:d], avancer(e, H, d, a, nom)[d:]] if nom == "fixe" else avancer(e, H, v, a, nom)
            print(f"visé {f(100 * a, 0)} % hors, {nom:<9s} : 2018-2020 {bilan(e[v:d - H + 1], q[v:d - H + 1])} ; 2021-2025 {bilan(e[d:fin], q[d:fin])}")


def partie1():
    s = [0.7, 0.1, 1.4, 0.4, 2.1, 0.3, 0.8, 0.5, 1.0]; print("scores triés : " + " ".join(f(v, 1) for v in sorted(s)))
    for a in (0.5, 0.2, 0.1, 0.05):
        print(f"alpha {a} : rang {rang(9, a)}, demi-largeur {f(quantile_conforme(s, a), 1)}")
    for a in (0.2, 0.1, 0.05, 0.01):
        print(f"alpha {a} : il faut au moins {math.ceil(1 / a - 1e-9) - 1} erreurs passées")


def partie2(reps=4000):
    for loi in ("normale", "Student", "exponentielle"):
        for n in (19, 99):
            u = uniformes(4301, reps * (n + 1) * 4).reshape(reps, n + 1, 4); e = erreurs_simulees(loi, u); c, x = e[:, :n], np.abs(e[:, n])
            for a, z in ((0.20, 1.2815515655446004), (0.05, 1.959963984540054)):
                normal = np.mean(x <= z * np.sqrt(np.mean(c**2, 1))); conf = np.mean(x <= np.sort(np.abs(c), 1)[:, rang(n, a) - 1])
                print(f"{loi}, n = {n}, visé {f(100 * (1 - a), 0)} % : normal {f(100 * normal, 1)} %, conforme {f(100 * conf, 1)} %")


def partie3(reps=2000):
    for n in (19, 99, 499):
        k = rang(n, 0.2); u = uniformes(4302, reps * n).reshape(reps, n); c = np.sort(u, 1)[:, k - 1]      # couverture réelle de chaque tirage
        q = np.sort(c)[[reps // 20 - 1, reps - reps // 20 - 1]]
        print(f"n = {n}, rang {k} : couverture moyenne {f(100 * c.mean(), 1)} % (théorie {f(100 * k / (n + 1), 1)}) ; neuf calibrations sur dix entre {f(100 * q[0], 1)} et {f(100 * q[1], 1)} %")


def partie4(reps=200):
    z = ndtri(uniformes(4303, reps * 400)).reshape(reps, 400); z[:, 200:] += 1.5
    for nom in ("fixe", "croissant", "adaptatif"):
        h = np.array([np.abs(e) > avancer(e, 1, 100, 0.2, nom) for e in z])
        print(f"{nom:<9s} : hors de l'intervalle avant {f(100 * h[:, 100:200].mean(), 1)} %, dans les 50 dates après la rupture {f(100 * h[:, 200:250].mean(), 1)} %, ensuite {f(100 * h[:, 250:].mean(), 1)} %")


def partie5():
    e, s = erreurs_alger(1); print(f"{len(e)} erreurs à 1 mois, janvier 2008 à septembre 2026 ; dont {TEST - DEBUT} avant 2021")
    c = np.abs(e[:TEST - DEBUT]); print(f"quantiles conformes à fin 2020 : 80 % -> {f(quantile_conforme(c, 0.2), 2)} (rang {rang(len(c), 0.2)}), 95 % -> {f(quantile_conforme(c, 0.05), 2)} (rang {rang(len(c), 0.05)})")
    tableau(1, ((0.2, 1.2815515655446004), (0.05, 1.959963984540054)))
    x = np.abs(e[288 - DEBUT:]); print(f"neuf mois de 2026, intervalles fixes : {int(np.sum(x > quantile_conforme(c, 0.2)))} hors des 80 %, {int(np.sum(x > quantile_conforme(c, 0.05)))} hors des 95 % ; mars : erreur {f(e[290 - DEBUT], 2)}")


def partie6():
    e, s = erreurs_alger(12); print(f"{len(e)} erreurs à 12 mois ; demi-largeur conforme à fin 2020 : {f(avancer(e, 12, TEST - DEBUT, 0.2, 'fixe')[TEST - DEBUT], 2)}")
    tableau(12, ((0.2, 1.2815515655446004),))
    for a, b, nom in ((192, 217, "2018-2020"), (228, 252, "départs 2021-2022"), (252, 277, "départs 2023 à janvier 2025")):
        print(f"erreur moyenne, {nom} : {f(e[a - DEBUT:b - DEBUT].mean(), 2)}")


def partie7():
    for H in (1, 12):
        e, _ = erreurs_alger(H); d, v = TEST - DEBUT, TEST - DEBUT - 36; fin = 288 - H + 1 - DEBUT
        for g in (0.0, 0.02, 0.05, 0.1):
            q = avancer(e, H, v, 0.2, "adaptatif", g); print(f"{H:2d} mois, gamma {f(g, 2)} : 2021-2025 {bilan(e[d:fin], q[d:fin])}")
    for g in (0.02, 0.05, 0.1):
        print(f"gamma {f(g, 2)} : borne de Gibbs et Candès sur 60 mois, écart à la cible au plus {f(100 * (0.8 + g) / (60 * g), 0)} points ; sur 600 mois, {f(100 * (0.8 + g) / (600 * g), 0)}")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
