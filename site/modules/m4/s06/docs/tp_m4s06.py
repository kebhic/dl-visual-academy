# ============================================================================================
#  Module 4, séance 4.6 — L'année entière
#  Des trajectoires plutôt que des mois ; une prévision pour 2027, figée avant de connaître la réponse
#  Partie 1 : nombres inventés ; 2 à 7 : données RÉELLES (IPC d'Alger, ONS et Banque d'Algérie), et tirages simulés à partir des modèles
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy et SciPy
#  python tp_m4s06.py        toutes les parties ;   python tp_m4s06.py 5    une seule partie
# ============================================================================================
import datetime as dt
import hashlib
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


# Calendrier hégirien arithmétique : date grégorienne du 1er jour d'un mois hégirien, puis part de Ramadan de chaque mois.
# r[0] = décembre 2001, r[t + 1] = mois t (t = 0 : janvier 2002).
def date_hegire(an, mois):
    jj = 1 + math.ceil(29.5 * (mois - 1)) + (an - 1) * 354 + math.floor((3 + 11 * an) / 30) + 1948439.5 - 1
    return dt.date.fromordinal(int(jj - 1721424.5))


def parts_ramadan(n):
    R = [(date_hegire(a, 9), date_hegire(a, 10)) for a in range(1420, 1452)]; out = []
    for k in range(n):
        an, q = 2002 + (k - 1) // 12, (k - 1) % 12 + 1; d0, d1 = dt.date(an, q, 1), dt.date(an + q // 12, q % 12 + 1, 1)
        out.append(sum(max(0, (min(d1, b) - max(d0, a)).days) for a, b in R) / (d1 - d0).days)
    return np.array(out)


# La série réelle : 298 mois, janvier 2002 à octobre 2026 (octobre 2026 est calculé à partir des taux publiés) ; pi = inflation mensuelle en %.
I = np.array([float(l.split(",")[1]) for l in open("ipc_alger_2002_2026.csv", encoding="utf-8").read().split()[1:]])
pi = np.r_[np.nan, 100 * (I[1:] / I[:-1] - 1)]; N = len(I); r = parts_ramadan(N + 15)


# La référence du projet (module 3) : 12 mois, deux retards, Ramadan du mois et du mois d'avant, par moindres carrés.
def reference(fin):
    t = np.arange(3, fin); X = np.column_stack([np.eye(12)[t % 12], pi[t - 1], pi[t - 2], r[t + 1], r[t]])
    b = np.linalg.solve(X.T @ X, X.T @ pi[t]); return b, math.sqrt(np.sum((pi[t] - X @ b)**2) / (len(t) - 16))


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


# Trajectoires : H mois à venir après le mois o, une colonne par histoire. Z : tirages normaux, H lignes.
#   référence : prévision + effet des chocs, qui se transmettent par les deux retards ;
#   niveau mobile (q = 0,01) : loi normale jointe des H mois ; le niveau et ses chocs sont communs à tous les mois.
Q0 = 0.01; A0 = kalman(Q0)


def traj_reference(o, Z):
    H = len(Z); b, s = reference(o); y = [pi[o - 2], pi[o - 1]]
    for t in range(o, o + H):
        y.append(b[t % 12] + b[12] * y[-1] + b[13] * y[-2] + b[14] * r[t + 1] + b[15] * r[t])
    psi = [1.0, b[12]]
    while len(psi) < H:
        psi.append(b[12] * psi[-1] + b[13] * psi[-2])
    L = np.array([[psi[i - j] if j <= i else 0.0 for j in range(H)] for i in range(H)]); return np.array(y[2:])[:, None] + s * L @ Z


def traj_niveau(o, Z):
    H = len(Z); G = regresseurs(np.arange(o, o + H)); a, P, s2, _ = A0[o]; k = np.arange(1, H + 1); V = s2 * (G @ P @ G.T + Q0 * np.minimum.outer(k, k) + np.eye(H)); return (G @ a)[:, None] + np.linalg.cholesky(V) @ Z


# Deux mesures annuelles pour l'année qui commence m mois après o (m = 2 : o est un mois d'octobre) : moyenne annuelle et glissement de décembre.
def annuel(o, T, m=2):
    X = np.vstack([np.repeat(I[o + m - 12:o, None], T.shape[1], 1), I[o - 1] * np.cumprod(1 + T / 100, 0)]); avant, apres = X[:12], X[12:24]
    return np.array([100 * (apres.sum(0) / avant.sum(0) - 1), 100 * (apres[11] / avant[11] - 1)])


def quantile_rang(x, p):
    return np.sort(x, -1)[..., math.ceil(p * x.shape[-1] - 1e-9) - 1]


def score(y, l, u, alpha=0.2):
    return (u - l) + 2 / alpha * (np.maximum(l - y, 0) + np.maximum(y - u, 0))


def tirages(n, H=14):
    return ndtri(uniformes(4601, 2 * n * H)).reshape(2 * n, H).T


def trois(o, Z):
    n = Z.shape[1] // 2; a, b = traj_reference(o, Z[:, :n]), traj_niveau(o, Z[:, n:]); return {"référence": a, "niveau": b, "mélange": np.hstack([a, b])}


def nom_mois(t):                                             # t : rang du mois, 1 = janvier 2002
    return f"{(t - 1) % 12 + 1:02d}/{2002 + (t - 1) // 12}"


# Lignes du fichier à figer. La prévision officielle de la séance est le mélange à parts égales. Un fichier texte, son empreinte MD5.
def lignes_figees(n=4000):
    L = ["mesure,modele,q025,q100,q500,q900,q975"]; g = lambda nom, k, x: f"{nom},{k}," + ",".join(f(quantile_rang(x, p), 2) for p in (0.025, 0.1, 0.5, 0.9, 0.975))
    for k, T in trois(N, tirages(n)).items():
        A = annuel(N, T); L += [g("moyenne annuelle 2027", k, A[0]), g("glissement decembre 2027", k, A[1])] + [g("mois " + nom_mois(N + i + 1), k, T[i]) for i in range(14)]
    return L


def partie1():
    x = np.array([100, 102, 104, 106.0]); print(f"année 1 : moyenne {f(x.mean(), 0)} ; si les prix ne bougent plus de 106 : hausse moyenne de l'année 2 = {f(100 * (106 / x.mean() - 1), 2)} % (l'acquis)")
    y = np.array([107, 108, 109, 110.0]); print(f"avec 107, 108, 109, 110 : moyenne annuelle {f(100 * (y.mean() / x.mean() - 1), 2)} %, glissement {f(100 * (110 / 106 - 1), 2)} %")
    for rho in (0, 0.3, 1):
        print(f"deux mois, écart-type 1 chacun, corrélation {f(rho, 1)} : écart-type de la somme {f(math.sqrt(2 + 2 * rho), 2)}")


# Ce que l'on sait déjà de 2027 : l'acquis à la fin d'octobre 2026 ; et le poids de chaque mois dans les deux mesures (effet d'un point de plus ce mois-là).
def partie2():
    z = np.zeros((14, 1)); a = annuel(N, z); print(f"indice d'octobre 2026 : {f(I[N - 1], 2)} ; si les prix ne bougeaient plus : moyenne annuelle de 2027 = {f(a[0, 0], 2)} %, glissement = {f(a[1, 0], 2)} %")
    w = (annuel(N, 0.01 * np.eye(14)) - a) / 0.01; print("poids dans la moyenne : " + ", ".join(f"{nom_mois(N + j + 1)} {f(w[0, j], 2)}" for j in range(14)))
    print(f"poids dans le glissement : novembre et décembre 2026 {f(w[1, 0], 2)}, chaque mois de 2027 {f(w[1, 13], 2)}")


def partie3(n=4000):
    for k, T in trois(N, tirages(n)).items():
        for x, nom in zip(annuel(N, T), ("moyenne annuelle", "glissement")):
            print(f"2027, {k:<9}, {nom:<16} : médiane {f(quantile_rang(x, 0.5), 1)} %, 80 % : {f(quantile_rang(x, 0.1), 1)} à {f(quantile_rang(x, 0.9), 1)}, 95 % : {f(quantile_rang(x, 0.025), 1)} à {f(quantile_rang(x, 0.975), 1)} ; probabilité de dépasser 5 % : {f(100 * np.mean(x > 5), 0)} %")


# Erreurs communes : bandes mois par mois, bande pour toute la trajectoire, et somme des mois.
def partie4(n=4000):
    for k, X in list(trois(N, tirages(n)).items())[:2]:
        l, u, m, s = quantile_rang(X, 0.1)[:, None], quantile_rang(X, 0.9)[:, None], X.mean(1)[:, None], X.std(1)[:, None]; E = (X - m) / s; c = quantile_rang(np.abs(E).max(0), 0.8); S = X.sum(0); C = E @ E.T / X.shape[1]
        print(f"{k:<9} : trajectoires entièrement dans les bandes mensuelles à 80 % : {f(100 * np.mean(np.all((X >= l) & (X <= u), 0)), 1)} % ; bande pour toute la trajectoire : {f(c, 2)} écarts-types au lieu de 1.28")
        print(f"            corrélation moyenne entre deux mois {f((C.sum() - 14) / 182, 2)} ; écart-type de la somme des 14 mois : {f(S.std(), 2)} ; si les mois étaient indépendants : {f(math.sqrt(np.sum(s**2)), 2)} ; si l'on ajoutait les écarts-types : {f(s.sum(), 2)}")


# Rejouer le passé : chaque fin octobre de 2008 à 2024, prévoir l'année suivante avec les seules données connues (q = 0,01 fixé, choisi en 4.5).
def partie5(n=1000):
    Z = tirages(n); an = np.arange(2009, 2026); O = 12 * (an - 2002) - 2; y = np.array([annuel(o, pi[o:o + 14][:, None])[:, 0] for o in O]); R = [{k: annuel(o, T) for k, T in trois(o, Z).items()} for o in O]
    print("moyenne annuelle : " + ", ".join(f"{a} {f(v, 1)}" for a, v in zip(an, y[:, 0])))
    for j, nom in enumerate(("moyenne annuelle, ", "glissement,       ")):
        for k in R[0]:
            B = np.array([[quantile_rang(q[k][j], p) for p in (0.1, 0.5, 0.9)] for q in R]); h = (y[:, j] < B[:, 0]) | (y[:, j] > B[:, 2]); s = score(y[:, j], B[:, 0], B[:, 2])
            print(f"{nom}{k:<9} : hors {h.sum()} sur 17 ({' '.join(map(str, an[h])) if h.any() else 'aucune'}), largeur {f(np.mean(B[:, 2] - B[:, 0]), 2)}, score {f(s.mean(), 2)}, erreur absolue moyenne {f(np.mean(np.abs(y[:, j] - B[:, 1])), 2)}")


def partie6():
    L = lignes_figees(); t = ("\n".join(L) + "\n").encode("utf-8"); open("previsions_2027_py.csv", "wb").write(t)
    print(f"{len(L) - 1} lignes ; empreinte MD5 : {hashlib.md5(t).hexdigest()}")
    for l in L:
        if "lange" in l:
            print(l)


# Juger : la règle, écrite d'avance, appliquée ici à une année déjà connue (2025, prévue fin octobre 2024).
def partie7(n=4000):
    o = 274; T = trois(o, tirages(n)); y = annuel(o, pi[o:o + 14][:, None])[:, 0]
    for j, nom in enumerate(("moyenne annuelle", "glissement      ")):
        for k, X in T.items():
            x = annuel(o, X)[j]; l, u = quantile_rang(x, 0.1), quantile_rang(x, 0.9); print(f"2025, {nom}, {k:<9} : prévu {f(quantile_rang(x, 0.5), 1)} [{f(l, 1)} ; {f(u, 1)}], observé {f(y[j], 1)}, score {f(score(y[j], l, u), 2)}")
    for k, X in T.items():
        l, u, v = quantile_rang(X, 0.1)[2:], quantile_rang(X, 0.9)[2:], pi[o + 2:o + 14]; print(f"2025, douze mois, {k:<9} : hors {np.sum((v < l) | (v > u))} sur 12, score moyen {f(score(v, l, u).mean(), 2)}")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
