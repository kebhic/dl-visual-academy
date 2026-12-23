# Module 3, séance 3.3 — Les réseaux face à la référence.
# TP en Python : NumPy, SciPy et PyTorch (torch.nn.LSTM, torch.optim.Adam) ; sorties identiques au programme R
# (R de base, réseaux, gradients et Adam écrits à la main).
#
#     python tp_m3s03.py        exécute les sept parties (environ deux minutes)
#     python tp_m3s03.py 4      exécute seulement la partie 4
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
# (ordre 2 choisi à la séance 3.2 sur la validation).
def regresseurs(y, r, ram, t):
    return np.array(list(np.eye(12)[t % 12]) + [y[t - 1], y[t - 2]] + ([r[t + 1], r[t]] if ram else []))


def mco(y, r, ram, fin):
    d = 3                                               # avril 2002 : premier mois dont les deux retards sont connus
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


def donnees(typ, z, T):
    return torch.tensor(np.array([plat(z, t) if typ == "mlp" else seq(z, t) for t in T])), torch.tensor(z[list(T)])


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
CLASSES = {"mlp": MLP, "lstm": LSTMSerie, "tr": TransformerSerie}


# Adam (pas 0,01), 300 pas sur les fenêtres d'estimation (179 ; moins si deb > DEB) ; tous les 10 pas, RMSE de
# validation (36 fenêtres) ; on garde les poids du meilleur pas (arrêt précoce). Les réseaux entraînés sont gardés en mémoire.
RESEAUX = {}


def entrainer(typ, graine, deb=DEB):
    if (typ, graine, deb) in RESEAUX:
        return RESEAUX[(typ, graine, deb)]
    Xe, Ye = donnees(typ, Z, range(deb, NE)); Xv, Yv = donnees(typ, Z, range(NE, NV))
    m = CLASSES[typ](graine); opt = torch.optim.Adam(m.parameters(), lr=0.01)
    meilleur, trace = (math.inf, 0, None), []
    for k in range(1, 301):
        opt.zero_grad(); perte = torch.mean((m(Xe) - Ye) ** 2); perte.backward(); opt.step()
        if k % 10 == 0:
            with torch.no_grad():
                rv = math.sqrt(torch.mean((m(Xv) - Yv) ** 2).item()) * SD
            trace.append((k, math.sqrt(perte.item()) * SD, rv))
            if rv < meilleur[0]:
                meilleur = (rv, k, {n: p.detach().clone() for n, p in m.state_dict().items()})
    m.load_state_dict(meilleur[2])
    RESEAUX[(typ, graine, deb)] = (m, meilleur[1], meilleur[0], trace)
    return RESEAUX[(typ, graine, deb)]


# Prévision itérée à h pas depuis l'origine o (historique 0 ... o-1) ; le calendrier est connu.
def prevoir(typ, m, o, h):
    z = list(Z[:o])
    with torch.no_grad():
        for _ in range(h):
            t = len(z); za = np.array(z + [0.0])
            x = torch.tensor((plat(za, t) if typ == "mlp" else seq(za, t))[None])
            z.append(float(m(x)[0]))
    return z[-1] * SD + MU


def erreurs(nom, h):
    org = range(NV, N - h + 1)
    if nom == "naif":
        return np.array([pi[o + h - 1] - pi[o - 1] for o in org])
    if nom == "moyenne constante":
        return np.array([pi[o + h - 1] - MU for o in org])
    if nom == "naif saisonnier":
        return np.array([pi[o + h - 1] - pi[o + h - 13] for o in org])
    if nom in ("AR saisonnier", "AR saisonnier + Ramadan"):
        b = mco(pi, r, nom != "AR saisonnier", NE)
        return np.array([pi[o + h - 1] - prevoir_ar(b, r, nom != "AR saisonnier", pi[:o], h) for o in org])
    m = entrainer(nom, choisie(nom))[0]
    return np.array([pi[o + h - 1] - prevoir(nom, m, o, h) for o in org])


GRAINES = range(3301, 3306)


def choisie(typ):                                # la graine de plus faible RMSE de validation
    return min(GRAINES, key=lambda g: entrainer(typ, g)[2])


NOMS = {"mlp": "MLP", "lstm": "LSTM", "tr": "Transformer"}


def partie1():
    print("données :", SOURCE, "|", N, "mois")
    print("moyenne et écart-type de l'estimation :", f(MU), f(SD))
    print("fenêtres d'estimation, de validation :", len(range(DEB, NE)), len(range(NE, NV)))
    X = seq(Z, NE)
    for j in (9, 10, 11):
        montrer(f"cible janvier 2018, pas {j + 1} [z, sin, cos, r du mois suivant]", X[j])
    montrer("entrée du MLP pour janvier 2018 (12 valeurs, sin, cos, r_t, r_(t-1))", plat(Z, NE))
    for typ in ("mlp", "lstm", "tr"):
        print(f"{NOMS[typ]} : {sum(p.numel() for p in CLASSES[typ](3301).parameters())} paramètres")


def partie2():
    m, k, rv, trace = entrainer("mlp", 3301)
    for pas, re, v in trace[:5] + trace[9::5]:
        print(f"MLP 3301, pas {pas:3d} : RMSE d'estimation {f(re)}, de validation {f(v)}")
    print(f"pas retenu {k}, RMSE de validation {f(rv)}")
    print("mars 2024, prévu depuis février :", f(prevoir("mlp", m, 266, 1)), "| réalisé", f(pi[266]))


def partie3():
    for typ in ("lstm", "tr"):
        m, k, rv, trace = entrainer(typ, 3301)
        for pas, re, v in trace[1:10:2] + trace[14::5]:
            print(f"{NOMS[typ]} 3301, pas {pas:3d} : RMSE d'estimation {f(re)}, de validation {f(v)}")
        print(f"{NOMS[typ]} 3301 : pas retenu {k}, RMSE de validation {f(rv)}")
    b = mco(pi, r, True, NE)
    print("AR saisonnier + Ramadan : RMSE d'estimation", f(rmse([pi[t] - prevoir_ar(b, r, True, pi[:t], 1) for t in range(3, NE)])), "(189 mois)")
    print("AR saisonnier + Ramadan : RMSE de validation",
          f(rmse([pi[t] - prevoir_ar(mco(pi, r, True, NE), r, True, pi[:t], 1) for t in range(NE, NV)])))


def partie4():
    for typ in ("mlp", "lstm", "tr"):
        for g in GRAINES:
            m, k, rv, _ = entrainer(typ, g)
            e = np.array([pi[o] - prevoir(typ, m, o, 1) for o in range(NV, N)])
            print(f"{NOMS[typ]:11s} graine {g} : pas {k:3d}, validation {f(rv)}, test à 1 mois {f(rmse(e))}")
        print(f"{NOMS[typ]} : graine choisie sur la validation {choisie(typ)}")


def partie5():
    noms = ["moyenne constante", "naif", "naif saisonnier", "AR saisonnier", "AR saisonnier + Ramadan", "mlp", "lstm", "tr"]
    E = {(n, h): erreurs(n, h) for n in noms for h in (1, 3, 12)}
    ram = r[np.arange(NV, N) + 1] > 0
    for n in noms:
        print(f"{NOMS.get(n, n):24s} RMSE à 1, 3, 12 mois : {' '.join(f(rmse(E[(n, h)])) for h in (1, 3, 12)) }"
              f" | 1 mois, Ramadan {f(rmse(E[(n, 1)][ram]))}, autres {f(rmse(E[(n, 1)][~ram]))}")
    print("erreur moyenne à 1 mois (réalisé - prévu), référence, MLP, LSTM, Transformer :", " ".join(f(E[(n, 1)].mean()) for n in noms[4:]))
    ecarts = [np.std(pi[NV:N] - E[(n, 1)]) for n in noms[4:]] + [np.std(pi[NV:N])]
    print("écart-type des 60 prévisions à 1 mois, mêmes modèles, puis des 60 valeurs réalisées :", " ".join(f(x) for x in ecarts))
    c = {h: np.mean([E[(n, h)] for n in ("mlp", "lstm", "tr")], axis=0) for h in (1, 3, 12)}
    print(f"{'moyenne des 3 réseaux':24s} RMSE à 1, 3, 12 mois : {' '.join(f(rmse(c[h])) for h in (1, 3, 12))}")


def partie6():
    for n in ("mlp", "lstm", "tr", "moyenne"):
        ligne = []
        for h in (1, 3, 12):
            e = (np.mean([erreurs(x, h) for x in ("mlp", "lstm", "tr")], axis=0) if n == "moyenne" else erreurs(n, h))
            s, pv = diebold_mariano(e, erreurs("AR saisonnier + Ramadan", h), h); ligne.append(f"{f(s, 3)} (p = {f(pv)})")
        print(f"{NOMS.get(n, n)} contre AR saisonnier + Ramadan, h = 1, 3, 12 : " + " ; ".join(ligne))


def partie7():                                   # les 60 dernières fenêtres d'estimation (2013-2017), ou toutes ?
    for typ in ("mlp", "lstm", "tr"):
        for deb in (NE - 60, DEB):
            t1 = [rmse([pi[o] - prevoir(typ, entrainer(typ, g, deb)[0], o, 1) for o in range(NV, N)]) for g in GRAINES]
            v1 = [entrainer(typ, g, deb)[2] for g in GRAINES]
            print(f"{NOMS[typ]:11s} {NE - deb:3d} fenêtres : validation moyenne {f(np.mean(v1))} | test à 1 mois, cinq graines :",
                  " ".join(f(x) for x in t1), "| moyenne", f(np.mean(t1)))


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, len(PARTIES) + 1)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
