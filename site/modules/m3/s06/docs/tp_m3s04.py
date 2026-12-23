# Module 3, séance 3.4 — Évaluer et tester : la référence tient-elle ?
# TP en Python : NumPy, SciPy et PyTorch (torch.nn.LSTM, torch.optim.Adam) ; sorties identiques au programme R
# (R de base, réseaux, gradients et Adam écrits à la main).
#
#     python tp_m3s04.py        exécute les huit parties (environ une minute)
#     python tp_m3s04.py 4      exécute seulement la partie 4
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

torch.set_default_dtype(torch.float64)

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


# Référence de la séance 3.2, par MCO : 12 indicatrices de mois, 2 retards et, avec Ramadan, r_t et r_{t-1}
# (ordre 2 choisi à la séance 3.2 sur la validation). Estimation sur les mois debut ... fin - 1.
def regresseurs(y, r, ram, t):
    return np.array(list(np.eye(12)[t % 12]) + [y[t - 1], y[t - 2]] + ([r[t + 1], r[t]] if ram else []))


def mco(y, r, ram, fin, debut=0):
    d = max(debut, 3)                                              # avril 2002 : premier mois dont les deux retards sont connus
    X = np.array([regresseurs(y, r, ram, t) for t in range(d, fin)])
    return np.linalg.solve(X.T @ X, X.T @ y[d:fin])


def prevoir_ar(b, r, ram, hist, h):
    y = list(hist)
    for _ in range(h):
        y.append(float(regresseurs(np.array(y + [0.0]), r, ram, len(y)) @ b))
    return y[-1]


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


# Les données : estimation 2002-2017 (191 mois), validation 2018-2020 (36), test 2021-2025 (60) ; fenêtres de L = 12
# mois, premier mois prévu DEB (février 2003). Série centrée-réduite par la moyenne et l'écart-type de l'estimation.
pi, r, A0, SOURCE = charger_serie()
NE, NV, N, L = 192, 228, len(pi), 12; DEB = L + 1
MU = pi[1:NE].mean(); SD = pi[1:NE].std()
Z = (pi - MU) / SD


# Calendrier du mois t (t = 0 : janvier de la première année) : sin et cos du mois, part de Ramadan.
def cal(t):
    a = 2 * math.pi * (t % 12) / 12
    return [math.sin(a), math.cos(a), r[t + 1]]


# Entrées d'une cible t. Réseaux récurrents : 12 pas j = t-12 ... t-1, chacun [z_j, calendrier du mois j+1].
# MLP : 12 valeurs passées, sin et cos du mois t, r_t et r_{t-1} (16 entrées).
def seq(z, t):
    return np.array([[z[j]] + cal(j + 1) for j in range(t - L, t)])


def plat(z, t):
    return np.array(list(z[t - 12:t]) + cal(t) + [r[t]])


# MLP à 12 cases : le même MLP, le mois codé par 12 indicatrices au lieu du sinus et du cosinus (26 entrées, séance 3.3).
def cases(z, t):
    return np.array(list(z[t - 12:t]) + list(np.eye(12)[t % 12]) + [r[t + 1], r[t]])


ENTREE = {"mlp": plat, "cases": cases, "lstm": seq, "tr": seq}


def donnees(typ, z, T):
    return torch.tensor(np.array([ENTREE[typ](z, t) for t in T])), torch.tensor(z[list(T)])


# Les trois réseaux ; poids de départ uniformes sur [-1/racine(n) ; 1/racine(n)], tirés par Park et Miller
# dans l'ordre des paramètres (n : nombre d'entrées de la couche ; 8 pour toutes les matrices du LSTM).
class MLP(torch.nn.Module):                      # 16 -> 16 (tanh) -> 1
    def __init__(self, graine, n=16, H=16):
        super().__init__()
        g = ParkMiller(graine); U = lambda k, fan: torch.tensor((2 * g.uniformes(k) - 1) / math.sqrt(fan))
        self.W1 = torch.nn.Parameter(U(H * n, n).reshape(H, n)); self.b1 = torch.nn.Parameter(U(H, n))
        self.w2 = torch.nn.Parameter(U(H, H)); self.b2 = torch.nn.Parameter(U(1, H))

    def forward(self, X):
        return torch.tanh(X @ self.W1.T + self.b1) @ self.w2 + self.b2


# LSTM : portes, état de cellule ; PyTorch calcule les gradients (séance 2.4).
class LSTMSerie(torch.nn.Module):               # 4 entrées par pas, 8 cellules ; porte d'oubli ouverte (+1)
    def __init__(self, graine, H=8, din=4):
        super().__init__()
        self.lstm = torch.nn.LSTM(din, H, batch_first=True)
        g = ParkMiller(graine); U = lambda k: torch.tensor((2 * g.uniformes(k) - 1) / math.sqrt(H))
        with torch.no_grad():
            self.lstm.weight_ih_l0.copy_(U(4 * H * din).reshape(4 * H, din))
            self.lstm.weight_hh_l0.copy_(U(4 * H * H).reshape(4 * H, H))
            bih = U(4 * H); bih[H:2 * H] += 1.0
            self.lstm.bias_ih_l0.copy_(bih); self.lstm.bias_hh_l0.copy_(U(4 * H))
        self.v = torch.nn.Parameter(U(H)); self.c = torch.nn.Parameter(U(1))

    def forward(self, X):
        sortie, _ = self.lstm(X)
        return sortie[:, -1, :] @ self.v + self.c


# Bloc Transformer : attention causale, puis réseau point par point (séance 2.6).
class TransformerSerie(torch.nn.Module):        # bloc de la séance 2.6 ; plongement 4 -> 8, d_ff = 16, masque causal
    def __init__(self, graine, d=8, dff=16, din=4):
        super().__init__()
        g = ParkMiller(graine); U = lambda k, fan: torch.tensor((2 * g.uniformes(k) - 1) / math.sqrt(fan))
        P = {"We": U(din * d, din).reshape(din, d), "be": U(d, din)}
        for k in ("Wq", "Wk", "Wv", "Wo"):
            P[k] = U(d * d, d).reshape(d, d)
        P["W1"] = U(d * dff, d).reshape(d, dff); P["c1"] = U(dff, d)
        P["W2"] = U(dff * d, dff).reshape(dff, d); P["c2"] = U(d, dff)
        P["ws"] = U(d, d); P["bs"] = U(1, d)
        self.P = torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in P.items()})
        pos = np.arange(L)[:, None]; i = np.arange(d // 2)[None, :]; PE = np.zeros((L, d))
        PE[:, 0::2] = np.sin(pos / 10000 ** (2 * i / d)); PE[:, 1::2] = np.cos(pos / 10000 ** (2 * i / d))
        self.PE = torch.tensor(PE); self.masque = torch.triu(torch.ones(L, L, dtype=torch.bool), 1)

    def forward(self, X):
        P = self.P; d = self.PE.shape[1]
        e = X @ P["We"] + P["be"] + self.PE
        a = torch.nn.functional.layer_norm(e, (d,), eps=1e-5)
        S = (a @ P["Wq"]) @ (a @ P["Wk"]).transpose(1, 2) / math.sqrt(d)
        h = e + (torch.softmax(S.masked_fill(self.masque, float("-inf")), dim=-1) @ (a @ P["Wv"])) @ P["Wo"]
        b = torch.nn.functional.layer_norm(h, (d,), eps=1e-5)
        g = h + torch.relu(b @ P["W1"] + P["c1"]) @ P["W2"] + P["c2"]
        return g[:, -1, :] @ P["ws"] + P["bs"]


# Départs, gradients et prédictions : ici, une classe PyTorch par réseau.
CLASSES = {"mlp": MLP, "cases": lambda g: MLP(g, 26), "lstm": LSTMSerie, "tr": TransformerSerie}


# Adam (pas 0,01) : estimation jusqu'au mois fe - 1, validation sur les 36 mois suivants. Tous les 10 pas, RMSE de
# validation ; on garde les poids du meilleur pas. 100 pas suffisent : avec les 300 de la séance 3.3, les choix sont les
# mêmes (contrôlé). Les réseaux entraînés sont gardés en mémoire.
RESEAUX = {}


def entrainer(typ, graine, fe=NE):
    if (typ, graine, fe) in RESEAUX:
        return RESEAUX[(typ, graine, fe)]
    Xe, Ye = donnees(typ, Z, range(DEB, fe)); Xv, Yv = donnees(typ, Z, range(fe, fe + 36))
    m = CLASSES[typ](graine); opt = torch.optim.Adam(m.parameters(), lr=0.01)
    meilleur, trace = (math.inf, 0, None), []
    for k in range(1, 101):
        opt.zero_grad(); perte = torch.mean((m(Xe) - Ye) ** 2); perte.backward(); opt.step()
        if k % 10 == 0:
            with torch.no_grad():
                rv = math.sqrt(torch.mean((m(Xv) - Yv) ** 2).item()) * SD
            trace.append((k, math.sqrt(perte.item()) * SD, rv))
            if rv < meilleur[0]:
                meilleur = (rv, k, {n: p.detach().clone() for n, p in m.state_dict().items()})
    m.load_state_dict(meilleur[2])
    RESEAUX[(typ, graine, fe)] = (m, meilleur[1], meilleur[0], trace)
    return RESEAUX[(typ, graine, fe)]


# Prévision itérée à h pas depuis l'origine o (historique 0 ... o-1) ; le calendrier est connu.
def prevoir(typ, m, o, h):
    z = list(Z[:o])
    with torch.no_grad():
        for _ in range(h):
            t = len(z); za = np.array(z + [0.0])
            x = torch.tensor(ENTREE[typ](za, t)[None])
            z.append(float(m(x)[0]))
    return z[-1] * SD + MU


# Erreurs de la référence (AR saisonnier + Ramadan) pour les mois de deb à fin - 1, à h pas, selon le mode d'estimation :
# fixe : 2002-2017 une fois pour toutes ; croissante : chaque janvier, tous les mois connus ; un nombre w : chaque
# janvier, les w derniers mois connus (fenêtre glissante). COEF garde les coefficients déjà estimés.
COEF = {}


def coefficients(mode, o):
    fin = NE if mode == "fixe" else 12 * (o // 12); d = fin - mode if isinstance(mode, int) else 0
    if (d, fin) not in COEF:
        COEF[(d, fin)] = mco(pi, r, True, fin, d)
    return COEF[(d, fin)]


def erreurs_ref(mode, h, deb=NV, fin=N):
    return np.array([pi[o + h - 1] - prevoir_ar(coefficients(mode, o), r, True, pi[:o], h) for o in range(deb, fin - h + 1)])


# Correction de niveau : on ajoute à la prévision une part a de l'erreur moyenne à un mois des 12 derniers mois connus.
def erreurs_corrigees(a, h, deb=NV, fin=N):
    e = []
    for o in range(deb, fin - h + 1):
        b = coefficients("croissante", o); recent = np.mean([pi[t] - prevoir_ar(b, r, True, pi[:t], 1) for t in range(o - 12, o)])
        e.append(pi[o + h - 1] - prevoir_ar(b, r, True, pi[:o], h) - a * recent)
    return np.array(e)


# Les réseaux de la séance 3.3, figés, ou réentraînés chaque janvier (suffixe _c) : les 36 derniers mois connus servent
# de validation, les mois d'avant à l'estimation ; la graine se choisit parmi 3301 ... 3305 sur cette validation.
GRAINES = range(3301, 3306)
NOMS = {"fixe": "référence figée", "croissante": "référence mise à jour", "mlp": "MLP figé", "mlp_c": "MLP mis à jour", "cases": "MLP à 12 cases figé",
        "cases_c": "MLP à 12 cases mis à jour", "lstm": "LSTM figé", "lstm_c": "LSTM mis à jour", "tr": "Transformer figé", "tr_c": "Transformer mis à jour"}


def choisie(typ, fe):
    return min(GRAINES, key=lambda g: entrainer(typ, g, fe)[2])


ERREURS = {}


def erreurs(nom, h=1):                            # erreurs (réalisé moins prévu) à h pas
    if (nom, h) not in ERREURS:
        typ = nom.split("_")[0]; e = []
        for o in range(NV, N - h + 1):
            if nom in ("fixe", "croissante"):
                p = prevoir_ar(coefficients(nom, o), r, True, pi[:o], h)
            else:
                fe = 12 * (o // 12) - 36 if nom.endswith("_c") else NE; p = prevoir(typ, entrainer(typ, choisie(typ, fe), fe)[0], o, h)
            e.append(pi[o + h - 1] - p)
        ERREURS[(nom, h)] = np.array(e)
    return ERREURS[(nom, h)]


# Les comparaisons : chaque réseau contre la référence estimée de la même façon.
PAIRES = [("mlp", "fixe"), ("cases", "fixe"), ("lstm", "fixe"), ("tr", "fixe"), ("mlp_c", "croissante"), ("cases_c", "croissante"), ("lstm_c", "croissante"), ("tr_c", "croissante")]


# Bootstrap par blocs mobiles : 10 blocs de 6 mois consécutifs, débuts tirés par Park et Miller (graine 3401),
# 999 tirages ; intervalle à 95 % de l'écart de RMSE (réseau moins référence) par les rangs 25 et 975.
def bootstrap(e_res, e_ref, B=999, l=6):
    g = ParkMiller(3401); n = len(e_ref); d = []
    for _ in range(B):
        idx = np.concatenate([np.arange(s, s + l) for s in np.floor(g.uniformes(n // l) * (n - l + 1)).astype(int)])
        d.append(rmse(e_res[idx]) - rmse(e_ref[idx]))
    d = np.sort(d)
    return d[24], d[974], np.mean(d < 0)


def partie1():
    for mode in ("fixe", "croissante", 120, 72):
        nom = mode if isinstance(mode, str) else f"glissante, {mode} mois"
        print(f"référence, {nom:19s} : validation {' '.join(f(rmse(erreurs_ref(mode, h, NE, NV))) for h in (1, 3, 12))}"
              f" | test {' '.join(f(rmse(erreurs_ref(mode, h))) for h in (1, 3, 12))}")
    for an in (2017, 2020, 2021, 2022, 2023, 2024):
        fin = 12 * (an - A0 + 1)
        montrer(f"données jusqu'à décembre {an} : phi_1, phi_2, beta_0, beta_1, toutes", mco(pi, r, True, fin)[12:], 3)
        montrer(f"données jusqu'à décembre {an} : phi_1, phi_2, beta_0, beta_1, 72 mois", mco(pi, r, True, fin, fin - 72)[12:], 3)


def partie2():
    for typ in ("mlp", "cases", "lstm", "tr"):
        for an in range(2020, 2025):
            fe = 12 * (an - A0 + 1) - 36; g = choisie(typ, fe); R = entrainer(typ, g, fe)
            print(f"{NOMS[typ + '_c']:26s} en janvier {an + 1} : graine {g}, pas {R[1]:3d}, validation {f(R[2])}")
        for k in (typ, typ + "_c"):
            print(f"{NOMS[k]:26s} : RMSE à 1, 3, 12 mois {' '.join(f(rmse(erreurs(k, h))) for h in (1, 3, 12))}")


def partie3():
    montrer("moyenne de pi : 2002-2017, puis 2021 ... 2025", [pi[1:NE].mean()] + [pi[NV + 12 * j:NV + 12 * j + 12].mean() for j in range(5)], 3)
    for k in NOMS:
        e = erreurs(k)
        print(f"{NOMS[k]:26s} RMSE, puis erreur moyenne, 2021 ... 2025 : {' '.join(f(rmse(e[12 * j:12 * j + 12]), 3) for j in range(5))}"
              f" | {' '.join(f(e[12 * j:12 * j + 12].mean(), 3) for j in range(5))} | ensemble {f(e.mean(), 3)}")


def partie4():
    for a in (0, 0.5, 1):
        print(f"correction de niveau, part {f(a, 1)} : validation {' '.join(f(rmse(erreurs_corrigees(a, h, NE, NV))) for h in (1, 3, 12))}"
              f" | test {' '.join(f(rmse(erreurs_corrigees(a, h))) for h in (1, 3, 12))}")
    e = erreurs_corrigees(1, 1); montrer("erreur moyenne avec la correction entière, 2021 ... 2025", [e[12 * j:12 * j + 12].mean() for j in range(5)], 3)


def partie5():
    y = pi[NV:N]
    for k in NOMS:
        e = erreurs(k); fc = y - e; X = np.column_stack([np.ones(len(y)), fc]); b = np.linalg.solve(X.T @ X, X.T @ y); u = y - X @ b
        F = ((np.sum(e ** 2) - u @ u) / 2) / (u @ u / (len(y) - 2))
        print(f"Mincer-Zarnowitz, {NOMS[k]:26s} a = {f(b[0], 3)}, b = {f(b[1], 3)}, F = {f(F, 3)}, p = {f(stats.f.sf(F, 2, len(y) - 2))}")


def partie6():
    for k, k0 in PAIRES:
        e0 = erreurs(k0); x = e0 - erreurs(k); lam = (x @ e0) / (x @ x); u = e0 - lam * x
        t = lam / math.sqrt(u @ u / (len(x) - 1) / (x @ x))
        print(f"{NOMS[k0]} et {NOMS[k]:26s} : lambda = {f(lam, 3)}, t = {f(t, 3)}, p = {f(2 * stats.t.sf(abs(t), len(x) - 1))}")


def partie7():
    for k, k0 in [("croissante", "fixe")] + PAIRES:
        e, e0 = erreurs(k), erreurs(k0); bas, haut, neg = bootstrap(e, e0); s, pv = diebold_mariano(e, e0, 1)
        print(f"{NOMS[k]:26s} moins {NOMS[k0]} : écart de RMSE {f(rmse(e) - rmse(e0))}, intervalle à 95 % [{f(bas)} ; {f(haut)}], "
              f"part négative {f(neg, 3)} | Diebold-Mariano {f(s, 2)}, p = {f(pv)}")


def partie8():
    for k, k0 in PAIRES:
        e, e0 = erreurs(k), erreurs(k0); rap = [rmse(e[j - 12:j]) / rmse(e0[j - 12:j]) for j in range(12, len(e) + 1)]
        print(f"{NOMS[k]:26s} / {NOMS[k0]} : rapport des RMSE sur 12 mois glissants, min {f(min(rap), 3)}, max {f(max(rap), 3)}, "
              f"fenêtres où le réseau gagne {sum(x < 1 for x in rap)} sur {len(rap)}")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7, partie8]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, len(PARTIES) + 1)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
