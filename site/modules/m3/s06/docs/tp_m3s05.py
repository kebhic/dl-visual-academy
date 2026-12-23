# Module 3, séance 3.5 — Comprendre les erreurs : que reste-t-il à apprendre ?
# TP en Python : NumPy, SciPy et PyTorch (autograd, torch.optim.Adam) ; sorties identiques au programme R
# (R de base, réseau, gradient et Adam écrits à la main).
#
#     python tp_m3s05.py        exécute les sept parties (cinq à dix minutes, surtout la partie 6)
#     python tp_m3s05.py 4      exécute seulement la partie 4
#
# Données RÉELLES : indice des prix à la consommation de la ville d'Alger (ONS, base 2001 = 100), janvier 2002 à
# décembre 2025, d'après les classeurs de la Banque d'Algérie (fichier ipc_alger_2002_2025.csv de la séance 3.1).
# pi_t = 100 (I_t / I_{t-1} - 1), à partir de février 2002.
import datetime as dt
import math
import sys
import numpy as np
import torch
from scipy import stats

torch.set_default_dtype(torch.float64); torch.set_num_threads(1)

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


# Premier jour de Ramadan (mois 9) et premier jour de Chawwal (mois 10), années 1422 à 1450 de l'hégire.
def ramadans(a0=1422, a1=1450):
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


def mco(y, r, fin):
    X = matrice(y, r, np.arange(3, fin)); return np.linalg.solve(X.T @ X, X.T @ y[3:fin])


def residus(y, r, b, T):                          # réalisé moins prévu à un mois, coefficients b
    T = np.asarray(T); return y[T] - matrice(y, r, T) @ b


# Test de Diebold et Mariano (1995), correction de Harvey, Leybourne et Newbold (1997) ;
# poids de Bartlett (Newey et West, 1987) si la variance à poids rectangulaires n'est pas positive.
def diebold_mariano(e1, e2, h):
    d = e1 ** 2 - e2 ** 2; n = len(d); db = d.mean()
    g = [np.sum((d[k:] - db) * (d[:n - k] - db)) / n for k in range(h)]
    V = g[0] + 2 * sum(g[1:])
    if V <= 0:
        V = g[0] + 2 * sum((1 - k / h) * g[k] for k in range(1, h))
    s = db / math.sqrt(V / n) * math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return s, 2 * stats.t.sf(abs(s), n - 1)


# Les données : 288 mois ; ce qui est connu avant le test : 2002-2020 (228 mois) ; test 2021-2025 (60 mois).
PI, R_, A0, SOURCE = charger_serie()
N, NV = len(PI), 228
B0 = mco(PI, R_, NV); E0 = residus(PI, R_, B0, np.arange(3, NV))
SIGMA = math.sqrt(np.sum(E0 ** 2) / (len(E0) - 16))        # écart-type estimé du bruit


# Le laboratoire (série SIMULÉE) : la référence estimée sur 2002-2020, un bruit normal d'écart-type SIGMA, et, si
# pente > 0, un effet de seuil pente x max(pi_{t-1} - 0,7 ; 0). Même calendrier, mêmes effets de mois que la série réelle ;
RL = R_


def simuler(g, n, pente):
    e = SIGMA * g.normales(n); y = np.empty(n); prec = prec2 = PI[1:NV].mean()
    for t in range(n):
        y[t] = B0[t % 12] + B0[12] * prec + B0[13] * prec2 + B0[14] * RL[t + 1] + B0[15] * RL[t] + pente * max(prec - 0.7, 0) + e[t]
        prec, prec2 = y[t], prec
    return y


SER = {"A": PI, "B": simuler(ParkMiller(3501), N, 0.8)}
NOMS = {"A": "A (réelle)", "B": "B (simulée)"}


# Test de Ljung et Box (1978) sur les m premières autocorrélations des résidus.
def ljung_box(e, m=12):
    n = len(e); e = e - e.mean(); ac = np.array([np.sum(e[k:] * e[:-k]) / np.sum(e ** 2) for k in range(1, m + 1)])
    Q = n * (n + 2) * np.sum(ac ** 2 / (n - np.arange(1, m + 1)))
    return ac, Q, stats.chi2.sf(Q, m)


# Test F : les colonnes W ajoutent-elles quelque chose aux 16 régresseurs X ?
def test_f(y, X, W):
    scr = lambda M: np.sum((y - M @ np.linalg.lstsq(M, y, rcond=None)[0]) ** 2)
    s0 = scr(X); Z = np.column_stack([X, W]); s1 = scr(Z); q, d = W.shape[1], len(y) - Z.shape[1]
    F = ((s0 - s1) / q) / (s1 / d)
    return F, q, d, stats.f.sf(F, q, d)


# RESET (Ramsey, 1969) : carré et cube de l'ajustement.
def reset(y, r, fin):
    X = matrice(y, r, np.arange(3, fin)); h = X @ mco(y, r, fin); return test_f(y[3:fin], X, np.column_stack([h ** 2, h ** 3]))


# Teräsvirta, Lin et Granger (1993), forme F, adaptée aux petits échantillons : les sept termes d'ordre 2 et 3 des deux
# variables soupçonnées, u = pi_{t-1} et v = r_t (seuil dans l'inflation, effet du Ramadan variable avec l'inflation).
def terasvirta(y, r, fin):
    T = np.arange(3, fin); X = matrice(y, r, T); u, v = y[T - 1], r[T + 1]
    return test_f(y[T], X, np.column_stack([u ** 2, u * v, v ** 2, u ** 3, u ** 2 * v, u * v ** 2, v ** 3]))


# Le modèle hybride (Zhang, 2003) : prévision = référence + correction d'un MLP 4 -> 8 (tanh) -> 1 entraîné sur les
# résidus. Entrées du mois t : pi_{t-1} et pi_{t-2} centrés-réduits, r_t, r_{t-1}. Moyenne et
# écart-type : tous les mois sauf les 96 derniers (2002-2017 pour la série réelle, comme à la séance 3.3).
def moments(y):
    return np.nanmean(y[:-96]), np.nanstd(y[:-96])


def entrees(y, T):
    T = np.asarray(T); mu, sd = moments(y)
    return np.column_stack([(y[T - 1] - mu) / sd, (y[T - 2] - mu) / sd, RL[T + 1], RL[T]])


class MLP(torch.nn.Module):                      # 4 -> 8 (tanh) -> 1, 49 paramètres
    def __init__(self, graine, n=4, H=8):        # poids uniformes sur [-1/racine(n) ; 1/racine(n)], Park et Miller
        super().__init__()
        g = ParkMiller(graine); U = lambda k, fan: torch.tensor((2 * g.uniformes(k) - 1) / math.sqrt(fan))
        self.W1 = torch.nn.Parameter(U(H * n, n).reshape(H, n)); self.b1 = torch.nn.Parameter(U(H, n))
        self.w2 = torch.nn.Parameter(U(H, H)); self.b2 = torch.nn.Parameter(U(1, H))

    def forward(self, X):
        return torch.tanh(X @ self.W1.T + self.b1) @ self.w2 + self.b2


# Chaque janvier (fin mois connus) : référence estimée sur fin - 36 mois ; le réseau apprend ses résidus (Adam, pas 0,01,
# 300 pas) ; tous les 10 pas, RMSE de la référence corrigée sur les 36 derniers mois ; on garde le meilleur pas.
GRAINES = range(3501, 3506)
_reseaux = {}


def entrainer(nom, graine, fin):
    cle = (nom, graine, fin)
    if cle in _reseaux:
        return _reseaux[cle]
    y = SER[nom]; fe = fin - 36; sd = moments(y)[1]; b = mco(y, RL, fe); Te, Tv = np.arange(3, fe), np.arange(fe, fin)
    Xe, Ye = torch.tensor(entrees(y, Te)), torch.tensor(residus(y, RL, b, Te) / sd)
    Xv, Yv = torch.tensor(entrees(y, Tv)), torch.tensor(residus(y, RL, b, Tv) / sd)
    m = MLP(graine); opt = torch.optim.Adam(m.parameters(), lr=0.01); meilleur = (math.inf, 0, None)
    for k in range(1, 301):
        opt.zero_grad(); perte = torch.mean((m(Xe) - Ye) ** 2); perte.backward(); opt.step()
        if k % 10 == 0:
            with torch.no_grad():
                rv = math.sqrt(torch.mean((m(Xv) - Yv) ** 2).item()) * sd
            if rv < meilleur[0]:
                meilleur = (rv, k, {n: p.detach().clone() for n, p in m.state_dict().items()})
    m.load_state_dict(meilleur[2]); _reseaux[cle] = {"m": m, "pas": meilleur[1], "val": meilleur[0], "ref": rmse(residus(y, RL, b, Tv))}
    return _reseaux[cle]


def retenue(nom, fin):                            # graine de plus faible RMSE de validation
    return min(GRAINES, key=lambda g: entrainer(nom, g, fin)["val"])


def correction(nom, R, X):
    with torch.no_grad():
        return R["m"](torch.tensor(X)).numpy() * moments(SER[nom])[1]


# Au test, chaque année : la référence réestimée sur tous les mois connus, plus la correction du réseau de l'année.
def fins(nom):                                    # les cinq mois de janvier du test : 228, 240, 252, 264, 276 mois connus si 288 mois
    n = len(SER[nom]); return [n - 60 + 12 * j for j in range(5)]


TEST = np.arange(NV, N)


def erreurs_ref(nom):
    y = SER[nom]; return np.concatenate([residus(y, RL, mco(y, RL, fin), np.arange(fin, fin + 12)) for fin in fins(nom)])


def corrections(nom, X, graine=None):             # X : entrées des 60 mois de test ; graine imposée ou retenue
    return np.concatenate([correction(nom, entrainer(nom, graine or retenue(nom, fin), fin), X[12 * j:12 * j + 12]) for j, fin in enumerate(fins(nom))])


ENTREES = ["pi_{t-1}", "pi_{t-2}", "r_t", "r_{t-1}"]
GRILLE = [-0.5, 0, 0.5, 1, 1.5, 2]


# Importance par permutation (Breiman, 2001 ; Fisher, Rudin et Dominici, 2019) : hausse moyenne de la RMSE de test
# quand on mélange une entrée, 50 mélanges de Fisher et Yates tirés par Park et Miller (graine 3510).
def permutation(nom, reps=50):
    X = entrees(SER[nom], TEST); e0 = erreurs_ref(nom); base = rmse(e0 - corrections(nom, X)); g = ParkMiller(3510); n = len(X); imp = []
    for j in range(4):
        h = []
        for _ in range(reps):
            idx = list(range(n))
            for i in range(n - 1, 0, -1):
                u = math.floor(g.uniformes(1)[0] * (i + 1)); idx[i], idx[u] = idx[u], idx[i]
            Xp = X.copy(); Xp[:, j] = X[idx, j]; h.append(rmse(e0 - corrections(nom, Xp)) - base)
        imp.append(np.mean(h))
    return base, imp


# Dépendance partielle (Friedman, 2001) : pour chaque valeur x de pi_{t-1}, correction moyenne du dernier réseau
# (janvier 2025) sur les mois connus, quand on y remplace pi_{t-1} par x.
def dependance(nom):
    y = SER[nom]; X = entrees(y, np.arange(3, 276)); R = entrainer(nom, retenue(nom, 276), 276); out = []
    for x in GRILLE:
        Xg = X.copy(); Xg[:, 0] = (x - moments(y)[0]) / moments(y)[1]; out.append(correction(nom, R, Xg).mean())
    return out


# Le laboratoire répété : 40 séries par cas (graine 3503) ; l'hybride bat-il la référence sur les 60 derniers mois ?
def laboratoire(n, pente, reps=40):
    g = ParkMiller(3503); q = []
    for i in range(reps):
        nom = f"{n}_{pente}_{i}"; y = SER[nom] = simuler(g, n, pente); e0 = erreurs_ref(nom)
        eh = e0 - corrections(nom, entrees(y, np.arange(n - 60, n))); q.append((rmse(eh) / rmse(e0), diebold_mariano(eh, e0, 1)[1]))
    return np.array(q)


MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre", "décembre"]


def partie1():
    e = erreurs_ref("A"); o = np.argsort(-np.abs(e), kind="stable")
    print(f"{SOURCE} ; référence réestimée chaque janvier, test 2021-2025 : RMSE {f(rmse(e))}, erreur moyenne {f(e.mean())}, sans mai 2025 : RMSE {f(rmse(np.delete(e, 52)))}")
    for i in o[:6]:
        t = TEST[i]; print(f"  {MOIS[t % 12]} {A0 + t // 12} : réalisé {f(PI[t], 2)}, prévu {f(PI[t] - e[i], 2)}, erreur {f(e[i], 2)}, part de Ramadan {f(RL[t + 1], 2)}")
    print(f"part des six plus grandes erreurs dans la somme des carrés : {f(np.sum(e[o[:6]] ** 2) / np.sum(e ** 2), 3)}")
    ram = RL[TEST + 1] > 0
    print(f"mois touchés par le Ramadan ({ram.sum()}) : RMSE {f(rmse(e[ram]))}, erreur moyenne {f(e[ram].mean())} | autres mois ({(~ram).sum()}) : RMSE {f(rmse(e[~ram]))}, erreur moyenne {f(e[~ram].mean())}")


def partie2():
    m = np.arange(3, NV) % 12; montrer("série A, 2002-2020 : moyenne des résidus par mois, janvier ... décembre", [E0[m == k].mean() for k in range(12)], 3)
    print(f"série A : écart-type estimé du bruit {f(SIGMA)}")
    for nom, y in SER.items():
        e = residus(y, RL, mco(y, RL, NV), np.arange(3, NV)); ac, Q, p = ljung_box(e); F1, F2 = reset(y, RL, NV), terasvirta(y, RL, NV)
        print(f"série {NOMS[nom]} | Ljung-Box Q = {f(Q, 2)} (p = {f(p, 3)}) | RESET F({F1[1]}, {F1[2]}) = {f(F1[0], 2)} (p = {f(F1[3], 3)}) | Teräsvirta F({F2[1]}, {F2[2]}) = {f(F2[0], 2)} (p = {f(F2[3], 3)})")


# Puissance : part des séries simulées où le test de Teräsvirta rejette à 5 % (500 séries par cas, graine 3502).
def partie3(reps=500):
    for n in (84, 228):
        for pente in (0, 0.4, 0.8):
            g = ParkMiller(3502); k = sum(terasvirta(simuler(g, n, pente), RL, n)[3] < 0.05 for _ in range(reps))
            print(f"{n} mois, pente du seuil {f(pente, 1)} : le test rejette dans {f(100 * k / reps, 1)} % des séries")


def partie4():
    for nom, y in list(SER.items())[:2]:
        X = entrees(y, TEST); e0 = erreurs_ref(nom); eh = e0 - corrections(nom, X); d = diebold_mariano(eh, e0, 1); haut = y[TEST - 1] > 0.7
        for fin in fins(nom):
            g = retenue(nom, fin); R = entrainer(nom, g, fin)
            print(f"série {NOMS[nom]}, janvier {A0 + fin // 12} : graine retenue {g}, pas {R['pas']:3d}, validation : référence {f(R['ref'])}, hybride {f(R['val'])}")
        print(f"   test : référence {f(rmse(e0))}, hybride {f(rmse(eh))} ; Diebold-Mariano {f(d[0], 2)} (p = {f(d[1])})")
        print(f"   test, graine imposée 3501 à 3505 : " + " ".join(f(rmse(e0 - corrections(nom, X, g))) for g in GRAINES))
        for lib, m in (("pi_{t-1} <= 0,7", ~haut), ("pi_{t-1} > 0,7", haut)):
            print(f"   {lib} ({m.sum()} mois) : référence {f(rmse(e0[m]))}, hybride {f(rmse(eh[m]))}")


def partie5():
    for nom in ("A", "B"):
        base, imp = permutation(nom)
        print(f"série {NOMS[nom]} : RMSE de l'hybride {f(base)} ; hausse quand on mélange " + ", ".join(f"{n} {f(v)}" for n, v in zip(ENTREES, imp)))
        montrer(f"série {NOMS[nom]} : dépendance partielle en pi_{{t-1}} = " + " ; ".join(str(x).replace(".", ",") for x in GRILLE), dependance(nom), 3)


def partie6():
    for n, pente in ((144, 0.8), (288, 0), (288, 0.8)):
        q = laboratoire(n, pente); k = q[:, 0] < 1; s = q[:, 1] < 0.05
        print(f"{n} mois, pente {f(pente, 1)} : l'hybride gagne {k.sum()} fois sur 40 (dont {(k & s).sum()} avec p < 0,05), perd {(~k).sum()} fois (dont {(~k & s).sum()}) ; rapport de RMSE médian {f(np.median(q[:, 0]), 3)}")


# Le niveau : F de Fisher sur les 60 erreurs du test, une moyenne par année, puis une par période (2021-2023, 2024-2025) ;
# enfin, le test de Teräsvirta voit-il un changement de niveau ? (500 séries sans seuil, niveau +0,34 puis -0,15.)
def partie7(reps=500):
    e = erreurs_ref("A"); eh = e - corrections("A", entrees(PI, TEST)); un = np.ones((60, 1)); an = np.kron(np.eye(5), np.ones((12, 1)))[:, 1:]; hausse = (np.arange(60) < 36).astype(float)[:, None]
    for lib, x in (("référence", e), ("hybride", eh)):
        montrer(f"{lib} : erreur moyenne, 2021 ... 2025", x.reshape(5, 12).mean(axis=1), 3)
        for nom, W in (("une moyenne par année", an), ("2021-2023 contre 2024-2025", hausse)):
            v = test_f(x, un, W); print(f"{lib}, {nom} : F({v[1]}, {v[2]}) = {f(v[0], 2)} (p = {f(v[3])})")
    g = ParkMiller(3502); k = 0
    for _ in range(reps):
        y = simuler(g, N, 0); y[228:264] += 0.34; y[264:] -= 0.15; k += terasvirta(y, RL, N)[3] < 0.05
    print(f"changement de niveau simulé : le test de Teräsvirta rejette dans {f(100 * k / reps, 1)} % des séries")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, len(PARTIES) + 1)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
