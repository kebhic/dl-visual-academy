# Module 3, séance 3.6 — Rédiger et présenter : de la référence à la note de prévision
# TP en Python : NumPy et SciPy ; sorties identiques au programme R (R de base).
#
#     python tp_m3s06.py        exécute les huit parties (quelques secondes)
#     python tp_m3s06.py 4      exécute seulement la partie 4
#
# Données RÉELLES : indice des prix à la consommation de la ville d'Alger (ONS, base 2001 = 100), janvier 2002 à
# décembre 2025, d'après les classeurs de la Banque d'Algérie (fichier ipc_alger_2002_2025.csv de la séance 3.1).
# pi_t = 100 (I_t / I_{t-1} - 1), à partir de février 2002.
import datetime as dt
import math
import sys
import numpy as np
from scipy import stats

M = 2147483647


def f(v, k=4):
    return f"{v:.{k}f}"


def montrer(nom, v, k=4):
    v = np.atleast_1d(np.asarray(v, dtype=float)).copy()
    v[np.abs(v) < 0.5 * 10.0 ** -k] = 0.0                 # évite l'affichage -0.0000
    print(nom, ":", " ".join(f(x, k) for x in v))


class ParkMiller:
    """s <- 16807 s mod (2^31 - 1) ; dix valeurs jetées ; normale = somme de 12 uniformes - 6."""
    def __init__(self, graine):
        self.s = graine
        self.uniformes(10)

    def uniformes(self, n):
        u = np.empty(n)
        for i in range(n):
            self.s = (16807 * self.s) % M
            u[i] = self.s / M
        return u

    def normales(self, n):
        return np.array([self.uniformes(12).sum() - 6 for _ in range(n)])


# Calendrier hégirien arithmétique (tabulaire) : 354 ou 355 jours, 11 années abondantes sur 30.
# Jour julien d'une date hégirienne ; 1948439,5 = 1er muharram de l'an 1.
def jj_hegire(an, mois, jour):
    return jour + math.ceil(29.5 * (mois - 1)) + (an - 1) * 354 + math.floor((3 + 11 * an) / 30) + 1948439.5 - 1


def date_jj(jj):                                        # jour julien -> date grégorienne
    return dt.date.fromordinal(int(jj - 1721424.5))


# Premier jour de Ramadan (mois 9) et premier jour de Chawwal (mois 10), années 1420 à 1450 de l'hégire.
def ramadans(a0=1420, a1=1450):
    return [(date_jj(jj_hegire(a, 9, 1)), date_jj(jj_hegire(a, 10, 1))) for a in range(a0, a1 + 1)]


# Part des jours du mois (an, mois) qui tombent en Ramadan.
def part_ramadan(an, mois, P):
    d0, d1 = dt.date(an, mois, 1), dt.date(an + mois // 12, mois % 12 + 1, 1)
    return sum(max(0, (min(d1, b) - max(d0, a)).days) for a, b in P) / (d1 - d0).days


# La série réelle et la part de Ramadan. r[k] : part de Ramadan du mois k, compté depuis le décembre qui précède
# la série (r[0] = décembre 2001), et 12 mois au-delà.
def charger_serie(fichier="ipc_alger_2002_2025.csv"):
    x = [l.split(",") for l in open(fichier, encoding="utf-8").read().strip().split("\n")[1:]]
    I = np.array([float(c[1]) for c in x]); a0 = int(x[0][0][:4]); n = len(I); P = ramadans()
    pi = np.r_[np.nan, 100 * (I[1:] / I[:-1] - 1)]
    r = np.array([part_ramadan(a0 + (k - 1) // 12, (k - 1) % 12 + 1, P) for k in range(n + 13)])
    return pi, r, a0, "IPC d'Alger (ONS), données réelles"


def rmse(e):
    return math.sqrt(np.mean(np.square(e)))


# Référence du projet : 12 indicatrices de mois, pi_{t-1}, pi_{t-2}, r_t et r_{t-1} (16 coefficients), par MCO sur les fin
# premiers mois. Ici t = 0 désigne janvier 2002 ; r[t + 1] est la part de Ramadan du mois t ; premier mois utilisable : t = 3.
def matrice(y, r, T):
    T = np.asarray(T); return np.column_stack([np.eye(12)[T % 12], y[T - 1], y[T - 2], r[T + 1], r[T]])


# Estimation complète : coefficients, écarts-types, sigma (racine de SCR / ddl), résidus.
def estimer(y, r, fin):
    X = matrice(y, r, np.arange(3, fin)); b = np.linalg.solve(X.T @ X, X.T @ y[3:fin]); e = y[3:fin] - X @ b; ddl = len(e) - 16; s2 = e @ e / ddl
    return {"b": b, "se": np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X))), "sigma": math.sqrt(s2), "ddl": ddl, "e": e}


# Prévision itérée à H mois : chaque prévision sert de retard aux deux suivantes ; saison et Ramadan connus d'avance.
# chocs : erreurs ajoutées chaque mois (zéro pour la prévision, tirées au hasard pour le bootstrap).
def prevoir(b, r, hist, H, chocs=None):
    y1, y2 = hist[-1], hist[-2]; out = []
    for h in range(H):
        t = len(hist) + h; y = b[t % 12] + b[12] * y1 + b[13] * y2 + b[14] * r[t + 1] + b[15] * r[t] + (0 if chocs is None else chocs[h])
        y1, y2 = y, y1; out.append(y)
    return np.array(out)


# Écart-type de l'erreur à h mois d'un AR(2) : sigma x racine(psi_0^2 + ... + psi_{h-1}^2), avec psi_0 = 1,
# psi_1 = phi_1, puis psi_j = phi_1 psi_{j-1} + phi_2 psi_{j-2}.
def ecart_h(E, h):
    psi = [1.0, E["b"][12]]
    while len(psi) < h:
        psi.append(E["b"][12] * psi[-1] + E["b"][13] * psi[-2])
    return E["sigma"] * math.sqrt(np.sum(np.square(psi[:h])))


# Test de couverture de Kupiec (1995) : x sorties sur n quand on en attend une proportion p0 ; LR suit un khi-deux à 1 ddl.
def kupiec(x, n, p0):
    q = x / n; l0 = (n - x) * math.log(1 - p0) + x * math.log(p0)
    l1 = ((n - x) * math.log(1 - q) if q < 1 else 0.0) + (x * math.log(q) if x > 0 else 0.0)
    LR = max(0.0, -2 * (l0 - l1)); return LR, stats.chi2.sf(LR, 1)


# Indice des prix ; inflation annuelle en %, sur les m premiers mois : moyenne des mois comparée à celle des mêmes mois
# de l'année précédente, et glissement du dernier mois sur un an.
def indice(p, base):
    return base * np.cumprod(1 + np.asarray(p) / 100)


def annuel(J, J0):
    m = len(J); return 100 * (np.mean(J) / np.mean(J0[:m]) - 1), 100 * (J[-1] / J0[m - 1] - 1)


def lire_indice(fichier):
    return np.array([float(l.split(",")[1]) for l in open(fichier, encoding="utf-8").read().strip().split("\n")[1:]])


# Les données : 288 mois ; le test 2021-2025 a servi à juger ; la prévision porte sur les 12 mois de 2026.
pi, r, A0, SOURCE = charger_serie(); N, NV = len(pi), 228; AN = A0 + N // 12
I = lire_indice("ipc_alger_2002_2025.csv"); Z80, Z95 = stats.norm.ppf(0.90), stats.norm.ppf(0.975)
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre", "décembre"]
PISTES = {"reference": "référence", "cases": "MLP à 12 cases", "niveau": "correction de niveau", "hybride": "hybride"}


# Au test : le modèle de l'année est réestimé en janvier. Erreurs à h mois et écarts-types annoncés.
def erreurs_test(h):
    E = {f: estimer(pi, r, f) for f in range(NV, N, 12)}; o = range(NV, N - h + 1)
    return (np.array([pi[k + h - 1] - prevoir(E[12 * (k // 12)]["b"], r, pi[:k], h)[-1] for k in o]),
            np.array([ecart_h(E[12 * (k // 12)], h) for k in o]))


# Bootstrap des résidus : 999 trajectoires de l'indice sur 12 mois ; chaque mois, un résidu passé tiré au hasard (graine 3601).
def trajectoires(A, reps=999):
    g = ParkMiller(3601); n = len(A["e"])
    return np.array([indice(prevoir(A["b"], r, pi, 12, A["e"][np.floor(g.uniformes(12) * n).astype(int)]), I[-1]) for _ in range(reps)])


# Un tableau écrit par figer_2026 : une ligne par mois, une colonne par modèle.
def lire_tableau(fichier):
    return np.array([[float(v) for v in l.split(",")[1:]] for l in open(fichier, encoding="utf-8").read().strip().split("\n")[1:]])


# Les mois de 2026 déjà publiés (fichier ipc_alger_2026.csv). Le programme juge tous les mois présents : ajouter une
# ligne au fichier suffit pour mettre le verdict à jour.
def observe():
    J = lire_indice("ipc_alger_2026.csv"); return J, 100 * (J / np.r_[I[-1], J[:-1]] - 1)


def partie1():
    print(SOURCE)
    for fin, lib in ((NV, "2002-2020"), (N, "2002-2025")):
        E = estimer(pi, r, fin); montrer(lib + f" ({E['ddl']} ddl) : phi_1, phi_2, beta_0, beta_1, sigma", list(E["b"][12:]) + [E["sigma"]])
        montrer(lib + " : écarts-types de phi_1, phi_2, beta_0, beta_1", E["se"][12:])


def partie2():
    A = estimer(pi, r, N); p = prevoir(A["b"], r, pi, 12); print(f"prévision de {AN}, arrêtée en décembre {AN - 1} :")
    for h in range(1, 13):
        s = ecart_h(A, h); m = p[h - 1]
        print(f"  {MOIS[h - 1]:<9s} Ramadan {f(r[N + h], 3)}  prévision {f(m, 2)}  écart-type {f(s, 3)}  à 80 % [{f(m - Z80 * s, 2)} ; {f(m + Z80 * s, 2)}]  à 95 % [{f(m - Z95 * s, 2)} ; {f(m + Z95 * s, 2)}]")


def partie3():
    for h in (1, 12):
        e, s = erreurs_test(h)
        for niv, z in ((80, Z80), (95, Z95)):
            x = int(np.sum(np.abs(e) > z * s)); LR, p = kupiec(x, len(e), 1 - niv / 100)
            print(f"à {h:2d} mois, intervalle à {niv} % : {x:2d} hors sur {len(e)}, couverture {f(1 - x / len(e), 3)}, Kupiec LR = {f(LR, 3)}, p = {f(p, 3)}")


def partie4():
    for a in range(N // 12 - 7, N // 12):
        v = annuel(I[12 * a:12 * a + 12], I[12 * a - 12:12 * a]); print(f"{A0 + a} (observé) : moyenne annuelle {f(v[0], 2)} %, glissement de décembre {f(v[1], 2)} %")
    v = annuel(indice(prevoir(estimer(pi, r, N)["b"], r, pi, 12), I[-1]), I[-12:])
    print(f"{AN} (prévision) : moyenne annuelle {f(v[0], 2)} %, glissement de décembre {f(v[1], 2)} %")


def partie5():
    S = np.array([annuel(J, I[-12:]) for J in trajectoires(estimer(pi, r, N))])
    for j, nom in enumerate(("moyenne annuelle", "glissement de décembre")):
        s = np.sort(S[:, j])
        print(f"bootstrap, {nom} : médiane {f(np.median(s), 2)}, à 80 % [{f(s[99], 2)} ; {f(s[899], 2)}], à 95 % [{f(s[24], 2)} ; {f(s[974], 2)}]")


# Les prévisions figées, puis la question du protocole : combien de mois faudrait-il pour départager une piste et la
# référence, si le gain du test se répétait ? n = (2 s / moyenne)^2, avec d = e_reference^2 - e_piste^2 sur les 60 mois.
def partie6():
    P, E = lire_tableau("previsions_figees_2026.csv"), lire_tableau("erreurs_test_pistes.csv")
    print(f"écart maximal entre la référence figée et la partie 2 : {f(np.max(np.abs(P[:, 0] - prevoir(estimer(pi, r, N)['b'], r, pi, 12))), 3)}")
    for j, nom in enumerate(PISTES.values()):
        montrer(f"{nom:<20s} prévisions de {AN}", P[:, j], 2)
    for j, nom in enumerate(PISTES.values()):
        d = E[:, 0] ** 2 - E[:, j] ** 2; m, s = d.mean(), d.std(ddof=1) if j else 0.0
        suite = "" if j == 0 else f", gain moyen {f(m, 4)}, t = {f(m / s * math.sqrt(60), 2)}" + (f", mois nécessaires pour t = 2 : {math.ceil((2 * s / m) ** 2)}" if m > 0 else "")
        print(f"{nom:<20s} RMSE au test {f(rmse(E[:, j]), 3)}{suite}")


def partie7():
    J, obs = observe(); m = len(J); A = estimer(pi, r, N); p = prevoir(A["b"], r, pi, 12)[:m]; e = obs - p; s = np.array([ecart_h(A, h) for h in range(1, m + 1)])
    for h in range(m):
        etat = "hors de l'intervalle à 95 %" if abs(e[h]) > Z95 * s[h] else ("hors de l'intervalle à 80 %" if abs(e[h]) > Z80 * s[h] else "dans l'intervalle à 80 %")
        print(f"  {MOIS[h]:<9s} prévu {f(p[h], 2)}  observé {f(obs[h], 2)}  erreur {f(e[h], 2)}  {etat}")
    for niv, z in ((80, Z80), (95, Z95)):
        x = int(np.sum(np.abs(e) > z * s)); LR, q = kupiec(x, m, 1 - niv / 100); print(f"intervalle à {niv} % : {x} hors sur {m}, Kupiec LR = {f(LR, 3)}, p = {f(q, 3)}")
    v, w = annuel(J, I[-12:]), annuel(indice(p, I[-1]), I[-12:]); S = np.array([annuel(K[:m], I[-12:]) for K in trajectoires(A)])
    for j, nom in enumerate((f"moyenne des {m} premiers mois", f"{MOIS[m - 1]} sur un an")):
        k = np.sort(S[:, j]); print(f"{nom} : prévu {f(w[j], 2)} %, à 95 % [{f(k[24], 2)} ; {f(k[974], 2)}], observé {f(v[j], 2)} % ; part des trajectoires plus hautes : {f(100 * np.mean(S[:, j] > v[j]), 1)} %")


def partie8():
    _, obs = observe(); m = len(obs); P = lire_tableau("previsions_figees_2026.csv")[:m]; e0 = obs - P[:, 0]
    for j, nom in enumerate(PISTES.values()):
        e = obs - P[:, j]; bat = "" if j == 0 else f", mieux que la référence {int(np.sum(np.abs(e) < np.abs(e0)))} mois sur {m}"
        print(f"{nom:<20s} RMSE {f(rmse(e), 3)}, erreur moyenne {f(e.mean(), 3)}{bat}")
    for nom, q in (("naïf saisonnier", pi[N - 12:N - 12 + m]), ("constante", np.full(m, pi[1:].mean()))):
        print(f"{nom:<20s} RMSE {f(rmse(obs - q), 3)}, erreur moyenne {f(np.mean(obs - q), 3)}")
    print(f"moyenne de pi : 2002-2025 {f(pi[1:].mean(), 3)}, 2025 {f(pi[N - 12:].mean(), 3)}, {AN} ({m} mois) {f(obs.mean(), 3)}")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7, partie8]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, len(PARTIES) + 1)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
