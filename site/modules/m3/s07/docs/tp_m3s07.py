# ============================================================================================
#  Module 3, séance 3.7 — Qu'est-ce qui annonce un changement de niveau ?
#  Les huit groupes de l'indice ; expliquer et prévoir avec la monnaie et le dinar (ARDL)
#  Données RÉELLES (ONS, Banque d'Algérie), sauf la partie 4 et les bornes de la partie 6 (SIMULÉES)
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy et SciPy
#  python tp_m3s07.py        toutes les parties ;   python tp_m3s07.py 5    une seule partie
# ============================================================================================
import datetime as dt
import math
import sys
import numpy as np
from scipy import stats
from scipy.special import ndtri

M = 2147483647


def f(v, k=3):
    v = 0.0 if abs(v) < 0.5 * 10.0**-k else v; return f"{v:.{k}f}"


def ligne(nom, v, k=3):
    print(nom + " : " + " ".join(f(x, k) for x in np.atleast_1d(v)))


# Générateur de Park et Miller : x <- 16807 x mod (2^31 - 1) ; dix valeurs jetées ; loi normale par l'inverse de sa
# fonction de répartition.
def normales(graine, n):
    x, u = graine, np.empty(n + 10)
    for i in range(n + 10):
        x = 16807 * x % M; u[i] = x / M
    return ndtri(u[10:])


# Calendrier hégirien arithmétique (tabulaire) : 354 ou 355 jours, 11 années abondantes sur 30.
# Date grégorienne du 1er jour d'un mois hégirien ; 1948439,5 = 1er muharram de l'an 1 (jour julien).
def date_hegire(an, mois):
    jj = 1 + math.ceil(29.5 * (mois - 1)) + (an - 1) * 354 + math.floor((3 + 11 * an) / 30) + 1948439.5 - 1
    return dt.date.fromordinal(int(jj - 1721424.5))


# Part de Ramadan de chaque mois : r[0] = décembre 2001, r[t + 1] = mois t (t = 0 : janvier 2002).
def parts_ramadan(n):
    R = [(date_hegire(a, 9), date_hegire(a, 10)) for a in range(1420, 1451)]; out = []
    for k in range(n):
        an, q = 2002 + (k - 1) // 12, (k - 1) % 12 + 1; d0, d1 = dt.date(an, q, 1), dt.date(an + q // 12, q % 12 + 1, 1)
        out.append(sum(max(0, (min(d1, b) - max(d0, a)).days) for a, b in R) / (d1 - d0).days)
    return np.array(out)


# Les huit groupes de l'indice (297 mois, janvier 2002 à septembre 2026) et leurs poids ; w somme à 1.
x = [l.split(",") for l in open("ipc_groupes_2002_2026.csv", encoding="utf-8").read().split("\n")[:299]]
GROUPES = x[0][1:9]; w = np.array([float(v) for v in x[1][1:9]]) / 1000
G = np.array([[float(v) for v in l[1:9]] for l in x[2:]]); I = np.array([float(l[9]) for l in x[2:]])
r = parts_ramadan(len(I) + 13)


# La monnaie M2 (jusqu'à décembre 2024) et le dinar, en logarithmes ; panier : moitié dollar, moitié euro.
x = [l.split(",") for l in open("monnaie_change_2001_2026.csv", encoding="utf-8").read().split("\n")[13:310]]
P = np.log(I); m2 = np.array([math.log(float(l[1])) for l in x if l[1]])
e = np.array([(math.log(float(l[2])) + math.log(float(l[3]))) / 2 for l in x])


# Taux de variation mensuel en % ; racine de l'erreur quadratique moyenne ; variation cumulée en %.
def taux(J):
    return np.r_[np.nan, 100 * (J[1:] / J[:-1] - 1)]


def rmse(v):
    return math.sqrt(np.mean(np.square(v)))


def cumul(q):
    return 100 * (np.prod(1 + np.asarray(q) / 100) - 1)


pi = taux(I); pg = np.column_stack([taux(G[:, g]) for g in range(8)])


# Moindres carrés : coefficients, écarts-types, somme des carrés des résidus, nombre d'observations.
def mco(X, y):
    S = np.linalg.solve(X.T @ X, np.column_stack([X.T @ y, np.eye(X.shape[1])])); b = S[:, 0]; scr = float(np.sum((y - X @ b)**2)); n, k = X.shape
    return {"b": b, "se": np.sqrt(scr / (n - k) * np.diag(S[:, 1:])), "scr": scr, "n": n, "k": k}


# La référence du projet : 12 mois, deux retards, r_t et r_{t-1} ; estimée sur les fin premiers mois.
def reference(y, fin):
    t = np.arange(3, fin); return mco(np.column_stack([np.eye(12)[t % 12], y[t - 1], y[t - 2], r[t + 1], r[t]]), y[t])


# Prévision itérée de la référence à partir du mois o, sur H mois.
def prevoir(b, y, o, H):
    y1, y2 = y[o - 1], y[o - 2]; out = []
    for t in range(o, o + H):
        y1, y2 = b[t % 12] + b[12] * y1 + b[13] * y2 + b[14] * r[t + 1] + b[15] * r[t], y1; out.append(y1)
    return np.array(out)


# Somme des groupes : on prévoit chaque indice de groupe, on additionne avec les poids, puis on calcule le taux d'ensemble.
def prevoir_groupes(B, o, H):
    J = sum(w[g] * G[o - 1, g] * np.cumprod(1 + prevoir(B[g], pg[:, g], o, H) / 100) for g in range(8))
    return taux(np.r_[G[o - 1] @ w, J])[1:]


# Statistique t de la moyenne d'un écart d_t, avec la variance de Newey et West (h - 1 retards).
def t_nw(d, h):
    n = len(d); u = d - d.mean(); v = u @ u / n + sum(2 * (1 - l / h) * (u[l:] @ u[:n - l]) / n for l in range(1, h))
    return d.mean() / math.sqrt(v / n)


# Modèle ARDL sous forme à correction d'erreur. À gauche : 100 (p_t - p_{t-1}). À droite : 12 mois, r_t, r_{t-1}, les trois
# niveaux p, m, e du mois précédent (si niveaux), puis j1 variations passées de p, j2 variations de m et j3 de e
# (en commençant par celle du mois). Même premier mois (t = 7) pour tous les choix de j.
def colonnes(j, t, p, m, e, niveaux=True):
    X = [(t % 12 == k) * 1.0 for k in range(12)] + [r[t + 1], r[t]]
    if niveaux:
        X += [p[t - 1], m[t - 1], e[t - 1]]
    X += [100 * (p[t - k] - p[t - k - 1]) for k in range(1, j[0] + 1)]
    X += [100 * (m[t - k] - m[t - k - 1]) for k in range(j[1])] + [100 * (e[t - k] - e[t - k - 1]) for k in range(j[2])]
    return np.array(X, dtype=float).T


def ardl(j, debut, fin, niveaux=True):
    t = np.arange(max(debut, 7), fin); return mco(colonnes(j, t, P, m2, e, niveaux), 100 * (P[t] - P[t - 1]))


# Résumé : coefficient de rappel alpha (en part du déséquilibre par mois), son t, élasticités de long terme, F des trois niveaux.
def resume(j, debut, fin):
    A = ardl(j, debut, fin); S = ardl(j, debut, fin, False); F = ((S["scr"] - A["scr"]) / 3) / (A["scr"] / (A["n"] - A["k"]))
    return {"alpha": A["b"][14] / 100, "t": A["b"][14] / A["se"][14], "theta": -A["b"][15:17] / A["b"][14], "F": F, "n": A["n"], "A": A}


# Choix des retards : critère d'Akaike n ln(SCR/n) + 2k, sur 2002-2020 seulement.
def choisir(fin):
    C = [(j1, j2, j3) for j1 in range(6) for j2 in range(5) for j3 in range(5)]
    A = [ardl(j, 0, fin) for j in C]; aic = [a["n"] * math.log(a["scr"] / a["n"]) + 2 * a["k"] for a in A]
    return C[int(np.argmin(aic))], len(C)


# Prévision de l'inflation cumulée sur H mois. avenir = False : dinar inchangé, M2 au rythme de ses douze derniers mois ;
# avenir = True : on donne au modèle les vraies valeurs futures de M2 et du dinar.
def prevoir_ardl(b, j, o, H, avenir=False):
    p = np.r_[P[:o], np.zeros(H)]; h = np.arange(1, H + 1)
    m = m2[:o + H] if avenir else np.r_[m2[:o], m2[o - 1] + h * (m2[o - 1] - m2[o - 13]) / 12]
    c = e[:o + H] if avenir else np.r_[e[:o], np.repeat(e[o - 1], H)]
    for t in range(o, o + H):
        p[t] = p[t - 1] + (colonnes(j, np.array([t]), p, m, c) @ b)[0] / 100
    return 100 * (math.exp(p[-1] - p[o - 1]) - 1)


# Bornes simulées : p est une marche au hasard sans lien avec les deux autres variables, qui sont des bruits blancs (borne basse)
# ou des marches au hasard (borne haute). On calcule F à chaque fois ; ses quantiles sont les valeurs critiques.
def bornes(n=228, reps=2000):
    z = normales(3702, 3 * n * reps).reshape(reps, 3, n); out = {}
    for nom in ("basse", "haute"):
        F = []
        for q in z:
            y = np.cumsum(q[0]); x = q[1:] if nom == "basse" else np.cumsum(q[1:], 1); d = q[0][1:]
            X = np.column_stack([np.ones(n - 1), y[:-1], x[0][:-1], x[1][:-1], np.diff(x[0]), np.diff(x[1])]); s1, s0 = mco(X, d)["scr"], mco(X[:, [0, 4, 5]], d)["scr"]
            F.append(((s0 - s1) / 3) / (s1 / (n - 7)))
        F = np.sort(F); out[nom] = [F[int(reps * q) - 1] for q in (0.90, 0.95, 0.99)]
    return out


# Trois périodes : validation 2018-2020, test 2021-2025, neuf mois de 2026. Modèles réestimés chaque janvier.
PERIODES = {"validation 2018-2020": (192, 228), "test 2021-2025": (228, 288), "neuf mois de 2026": (288, 297)}
JOUR = None                                             # les retards choisis (calculés une seule fois)


def retards():
    global JOUR
    if JOUR is None:
        JOUR = choisir(228)
    return JOUR


def partie1():
    print("Données réelles (ONS, Banque d'Algérie)")
    print(f"moyenne pondérée des groupes, écart maximal avec l'indice publié : {f(np.max(np.abs(G @ w - I)))}")
    for nom, t in (("janvier 2002", 0), ("décembre 2025", 287)):
        ligne(f"poids effectifs, {nom}", 100 * w * G[t] / I[t], 1)
    for a in range(2019, 2027):
        k = 12 * (a - 2002); n = 12 if a < 2026 else 9; J, K = G[k:k + n].mean(0), G[k - 12:k - 12 + n].mean(0); c = 100 * w * (J - K) / (K @ w)
        print(f"{a}{'' if n == 12 else ' (9 mois)'} : alimentation {f(c[0], 2)}, divers {f(c[7], 2)}, six autres {f(c[1:7].sum(), 2)}, ensemble {f(c.sum(), 2)}")


def partie2():
    for g in range(9):
        A = reference(pi if g == 8 else pg[:, g], 228); s = math.sqrt(A["scr"] / (A["n"] - 16)); b, t = A["b"][12:], A["b"][12:] / A["se"][12:]
        print(f"{'ensemble' if g == 8 else GROUPES[g]:<12s} phi_1 {f(b[0], 2)}, phi_2 {f(b[1], 2)}, Ramadan {f(b[2], 2)} (t = {f(t[2], 1)}), mois suivant {f(b[3], 2)} (t = {f(t[3], 1)}), sigma {f(s, 2)}")


def partie3():
    for nom, (a, b) in PERIODES.items():
        for H in (1, 3, 12):
            O = range(a, b - H + 1)
            if len(O) < 2:
                continue
            A = {q: (reference(pi, q)["b"], [reference(pg[:, g], q)["b"] for g in range(8)]) for q in {12 * (o // 12) for o in O}}
            v = np.array([cumul(pi[o:o + H]) for o in O])
            d = v - np.array([cumul(prevoir(A[12 * (o // 12)][0], pi, o, H)) for o in O]); s = v - np.array([cumul(prevoir_groupes(A[12 * (o // 12)][1], o, H)) for o in O])
            print(f"{nom}, {H:2d} mois ({len(O)} prévisions) : ensemble {f(rmse(d))}, somme des groupes {f(rmse(s))}, t du gain {f(t_nw(d**2 - s**2, H), 2)}")


def partie4():
    n, reps = 228, 500; z = normales(3701, 2 * n * reps).reshape(reps, 2, n)
    for nom, D in (("marches au hasard, en niveau", np.cumsum(z, 2)), ("les mêmes, en variations", z)):
        t, R2 = [], []
        for y, x in D:
            A = mco(np.column_stack([np.ones(n), x]), y); t.append(abs(A["b"][1] / A["se"][1])); R2.append(1 - A["scr"] / np.sum((y - y.mean())**2))
        print(f"{nom} (simulées) : |t| > 1.96 dans {f(100 * np.mean(np.array(t) > 1.959964), 1)} % des cas ; R2 médian {f(np.median(R2))}, R2 > 0.5 dans {f(100 * np.mean(np.array(R2) > 0.5), 1)} %")
    t = np.arange(0, 228); A = mco(np.column_stack([np.ones(228), m2[t], e[t]]), P[t]); u = P[t] - np.column_stack([np.ones(228), m2[t], e[t]]) @ A["b"]
    print(f"données réelles, p sur m et e, 2002-2020 : coefficients {f(A['b'][1])} et {f(A['b'][2])}, R2 {f(1 - A['scr'] / np.sum((P[t] - P[t].mean())**2))}, autocorrélation des résidus {f(u[1:] @ u[:-1] / (u @ u))}")


def partie5():
    j, n = retards(); Z = resume(j, 0, 228); A = Z["A"]
    print(f"{n} choix essayés sur 2002-2020 ; retenu : {j[0]} variation passée de p, {j[1]} de m, {j[2]} de e")
    print(f"observations {Z['n']}, coefficients {A['k']}, sigma {f(math.sqrt(A['scr'] / (A['n'] - A['k'])))}")
    ligne("Ramadan : r_t, r_{t-1}", A["b"][12:14]); ligne("niveaux p, m, e", A["b"][14:17]); ligne("t des niveaux", A["b"][14:17] / A["se"][14:17], 2)
    ligne("variations de m", A["b"][17:]); print(f"rappel : alpha {f(Z['alpha'], 4)} par mois (t = {f(Z['t'], 2)}), demi-vie {f(math.log(0.5) / math.log(1 + Z['alpha']), 1)} mois")
    print(f"long terme : élasticité à M2 {f(Z['theta'][0])}, au dinar {f(Z['theta'][1])} ; F des trois niveaux {f(Z['F'], 2)}")


def partie6():
    B = bornes()
    for nom, table in (("basse", (3.17, 3.79, 5.15)), ("haute", (4.14, 4.85, 6.36))):
        print(f"borne {nom} à 10, 5 et 1 % : simulée {' '.join(f(v, 2) for v in B[nom])} ; table de Pesaran, Shin et Smith {' '.join(f(v, 2) for v in table)}")
    j, _ = retards()
    for nom, a, b in (("2002-2020", 0, 228), ("2002-2024", 0, 276), ("2011-2021", 108, 240)):
        Z = resume(j, a, b); v = "au-dessus de la borne haute à 10 %" if Z["F"] > 4.14 else "sous la borne basse à 10 %" if Z["F"] < 3.17 else "entre les deux bornes à 10 %"
        print(f"{nom} : F = {f(Z['F'], 2)}, {v}")


def partie7():
    j, _ = retards()
    for nom, a, b in (("validation 2018-2020", 192, 228), ("test 2021-2025", 228, 288)):
        for H in (1, 3, 12):
            O = [o for o in range(a, b - H + 1) if o <= 276]; Q = {q: (reference(pi, q)["b"], ardl(j, 0, q)["b"]) for q in {12 * (o // 12) for o in O}}
            v = np.array([cumul(pi[o:o + H]) for o in O]); E = [v - np.array([g(Q[12 * (o // 12)], o) for o in O]) for g in (lambda q, o: cumul(prevoir(q[0], pi, o, H)), lambda q, o: prevoir_ardl(q[1], j, o, H))]
            print(f"{nom}, {H:2d} mois ({len(O)} prévisions) : référence {f(rmse(E[0]), 2)}, ARDL {f(rmse(E[1]), 2)}, t du gain {f(t_nw(E[0]**2 - E[1]**2, H), 2)} ; erreurs moyennes {f(E[0].mean(), 2)} et {f(E[1].mean(), 2)}")
    for nom, a, b in (("validation", 192, 228), ("test", 228, 276)):
        O = range(a, b - 11); Q = {q: (reference(pi, q)["b"], ardl(j, 0, q)["b"]) for q in {12 * (o // 12) for o in O}}; v = np.array([cumul(pi[o:o + 12]) for o in O])
        s = [rmse(v - np.array([g(Q[12 * (o // 12)], o) for o in O])) for g in (lambda q, o: cumul(prevoir(q[0], pi, o, 12)), lambda q, o: prevoir_ardl(q[1], j, o, 12), lambda q, o: prevoir_ardl(q[1], j, o, 12, True))]
        print(f"{nom}, 12 mois, {len(O)} prévisions où l'avenir de M2 est connu : référence {f(s[0], 2)}, ARDL {f(s[1], 2)}, ARDL qui connaît l'avenir de M2 et du dinar {f(s[2], 2)}")


def partie8():
    j, _ = retards()
    for a in range(2014, 2025):
        Z = resume(j, 0, 12 * (a - 2001)); print(f"jusqu'à décembre {a} : alpha {f(Z['alpha'], 3)} (t = {f(Z['t'], 2)}), élasticités {f(Z['theta'][0], 2)} et {f(Z['theta'][1], 2)}, F {f(Z['F'], 2)}")
    b = ardl(j, 0, 228)["b"]; print("prix en décembre, écart à la relation de long terme de 2002-2020 (en %, moyenne 2002-2020 nulle) :")
    u = P[:276] + (b[15] * m2 + b[16] * e[:276]) / b[14]; u = 100 * (u - u[:228].mean()); print(" ".join(f"{a}: {f(u[12 * (a - 2002) + 11], 1)}" for a in range(2016, 2025)))


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7, partie8]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 9)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
