# Module 2, séance 2.8 — Application : prévoir l'inflation.
# TP en Python : NumPy, SciPy (loi de Student) et PyTorch (LSTM et bloc Transformer) ;
# sorties identiques au programme R (R de base).
#
#     python tp_m2s08.py        exécute les six parties (environ une minute)
#     python tp_m2s08.py 5      exécute seulement la partie 5
#
# Données : si un fichier serie_inflation.csv est présent dans le dossier (deux colonnes : date, variation
# mensuelle de l'indice des prix en %, à partir d'un mois de janvier), le programme l'utilise. Sinon, il produit
# une série SIMULÉE de 288 mois (janvier 2002 à décembre 2025) qui imite une inflation mensuelle : persistance,
# saison, deux chocs. Les nombres du cours et de la vidéo sont ceux de la série simulée ; ils ne décrivent
# aucune économie réelle.
import math
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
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


PROFIL = np.array([0.3, -0.1, 0.0, 0.2, -0.2, -0.3, 0.1, 0.4, 0.2, -0.1, -0.2, -0.3])   # janvier ... décembre


# La série : le fichier serie_inflation.csv s'il existe, sinon la série SIMULÉE
# pi_t = 0,40 + profil(mois) + choc_t + u_t, u_t = 0,5 u_{t-1} + 0,25 e_t ; chocs en 2012 et de 2022 à mi-2023.
def charger_serie(fichier="serie_inflation.csv"):
    if os.path.exists(fichier):
        return np.loadtxt(fichier, delimiter=",", skiprows=1, usecols=1), "fichier " + fichier
    e = ParkMiller(2801).normales(288); pi = np.empty(288); u = 0.0
    for t in range(288):
        an, mois = 2002 + t // 12, t % 12 + 1
        choc = 0.35 if an == 2012 else (0.30 if (an == 2022 or (an == 2023 and mois <= 6)) else 0.0)
        u = 0.5 * u + 0.25 * e[t]
        pi[t] = 0.40 + PROFIL[mois - 1] + choc + u
    return pi, "série SIMULÉE (Park et Miller, graine 2801)"


# Glissement annuel (%) : 100 * (produit des 12 derniers (1 + pi/100) - 1).
def annuelle(pi):
    return np.array([100 * (np.prod(1 + pi[t - 11:t + 1] / 100) - 1) for t in range(11, len(pi))])


def fenetres(v, L):
    return np.array([v[t - L:t] for t in range(L, len(v))]), v[L:]


rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))
mae = lambda e: float(np.mean(np.abs(e)))


# AR(p) par MCO (constante + p retards) ; prévision itérée à h pas.
def ar_mco(y, p):
    X, Y = fenetres(y, p)
    return np.linalg.lstsq(np.column_stack([np.ones(len(X)), X]), Y, rcond=None)[0]


def ar_prevoir(b, hist, h):
    hist = list(hist); p = len(b) - 1
    for _ in range(h):
        hist.append(b[0] + np.dot(b[1:], hist[-1:-p - 1:-1]))
    return hist[-1]


# AR(p) saisonnier : 12 indicatrices mensuelles (sans constante) + p retards ; y[0] est un mois de janvier.
def ars_mco(y, p):
    t = np.arange(p, len(y))
    X = np.column_stack([np.eye(12)[t % 12]] + [y[t - k] for k in range(1, p + 1)])
    return np.linalg.lstsq(X, y[t], rcond=None)[0]


def ars_prevoir(b, hist, h):
    hist = list(hist); p = len(b) - 12
    for _ in range(h):
        t = len(hist); hist.append(b[t % 12] + sum(b[12 + k - 1] * hist[-k] for k in range(1, p + 1)))
    return hist[-1]


# Petit LSTM (8 cellules) de PyTorch ; poids tirés par Park et Miller dans l'ordre W_ih, W_hh, b_ih, b_hh, v, c,
# uniformes sur [-1/racine(8) ; 1/racine(8)] ; porte d'oubli ouverte au départ (+1, séance 2.4).
class LSTMSerie(torch.nn.Module):
    def __init__(self, graine, H=8):
        super().__init__()
        self.lstm = torch.nn.LSTM(1, H, batch_first=True)
        g = ParkMiller(graine); U = lambda n: (2 * g.uniformes(n) - 1) / math.sqrt(H)
        with torch.no_grad():
            self.lstm.weight_ih_l0.copy_(torch.tensor(U(4 * H)).reshape(4 * H, 1))
            self.lstm.weight_hh_l0.copy_(torch.tensor(U(4 * H * H)).reshape(4 * H, H))
            bih = U(4 * H); bih[H:2 * H] += 1.0
            self.lstm.bias_ih_l0.copy_(torch.tensor(bih)); self.lstm.bias_hh_l0.copy_(torch.tensor(U(4 * H)))
        self.v = torch.nn.Parameter(torch.tensor(U(H))); self.c = torch.nn.Parameter(torch.tensor(U(1)))

    def forward(self, X):
        sortie, _ = self.lstm(X[..., None])
        return sortie[:, -1, :] @ self.v + self.c


# Bloc Transformer de la séance 2.6 (d = 8, d_ff = 16, une tête, masque causal, pre-LN).
class TransformerSerie(torch.nn.Module):
    NOMS = ["we", "be", "Wq", "Wk", "Wv", "Wo", "W1", "c1", "W2", "c2", "ws", "bs"]

    def __init__(self, graine, d=8, dff=16, L=24):
        super().__init__()
        g = ParkMiller(graine); U = lambda n, fan: (2 * g.uniformes(n) - 1) / math.sqrt(fan)
        P = dict(we=U(d, 1), be=U(d, 1))
        for k in ("Wq", "Wk", "Wv", "Wo"):
            P[k] = U(d * d, d).reshape(d, d)
        P["W1"] = U(d * dff, d).reshape(d, dff); P["c1"] = U(dff, d)
        P["W2"] = U(dff * d, dff).reshape(dff, d); P["c2"] = U(d, dff)
        P["ws"] = U(d, d); P["bs"] = U(1, d)
        self.P = torch.nn.ParameterDict({k: torch.nn.Parameter(torch.tensor(P[k])) for k in self.NOMS})
        pos = np.arange(L)[:, None]; i = np.arange(d // 2)[None, :]; PE = np.zeros((L, d))
        PE[:, 0::2] = np.sin(pos / 10000 ** (2 * i / d)); PE[:, 1::2] = np.cos(pos / 10000 ** (2 * i / d))
        self.PE = torch.tensor(PE); self.masque = torch.triu(torch.ones(L, L, dtype=torch.bool), 1)

    def forward(self, X):
        P = self.P; d = self.PE.shape[1]
        e = X[..., None] * P["we"] + P["be"] + self.PE
        a = F.layer_norm(e, (d,), eps=1e-5)
        S = (a @ P["Wq"]) @ (a @ P["Wk"]).transpose(1, 2) / math.sqrt(d)
        h = e + (torch.softmax(S.masked_fill(self.masque, float("-inf")), dim=-1) @ (a @ P["Wv"])) @ P["Wo"]
        b = F.layer_norm(h, (d,), eps=1e-5)
        g = h + torch.relu(b @ P["W1"] + P["c1"]) @ P["W2"] + P["c2"]
        return g[:, -1, :] @ P["ws"] + P["bs"]


# Les données : estimation 2002-2017 (192 mois), validation 2018-2020, test 2021-2025 ;
# série centrée-réduite par la moyenne et l'écart-type de l'estimation ; fenêtres de 24 mois.
def donnees():
    pi, origine = charger_serie(); mu, sd = pi[:192].mean(), pi[:192].std()
    z = (pi - mu) / sd; X, Y = fenetres(z, 24); t = np.arange(24, len(pi))
    return dict(pi=pi, origine=origine, mu=mu, sd=sd, z=z, X=X, Y=Y, e=t < 192, v=(t >= 192) & (t < 228))


# Adam (pas 0,01), 500 pas sur toutes les fenêtres d'estimation ; tous les 25 pas, RMSE de validation ;
# on garde les poids du meilleur pas (arrêt précoce).
_RESEAUX = {}


def entrainer(typ, graine, D):
    if (typ, graine) in _RESEAUX:
        return _RESEAUX[(typ, graine)]
    R = LSTMSerie(graine) if typ == "lstm" else TransformerSerie(graine)
    opt = torch.optim.Adam(R.parameters(), lr=0.01)
    Xe, Ye, Xv, Yv = (torch.tensor(a) for a in (D["X"][D["e"]], D["Y"][D["e"]], D["X"][D["v"]], D["Y"][D["v"]]))
    meilleur, trace = (math.inf, 0, None), []
    for k in range(1, 501):
        opt.zero_grad(); perte = torch.mean((R(Xe) - Ye) ** 2); perte.backward(); opt.step()
        if k % 25 == 0:
            with torch.no_grad():
                rv = math.sqrt(torch.mean((R(Xv) - Yv) ** 2).item())
            trace.append((k, math.sqrt(perte.item()) * D["sd"], rv * D["sd"]))
            if rv < meilleur[0]:
                meilleur = (rv, k, {n: p.detach().clone() for n, p in R.state_dict().items()})
    R.load_state_dict(meilleur[2])
    _RESEAUX[(typ, graine)] = (R, meilleur[1], meilleur[0] * D["sd"], trace)
    return _RESEAUX[(typ, graine)]


# Prévisions itérées d'un réseau, à h pas, depuis les origines 228 ... n - h (fin décembre 2020 ...).
def prev_reseau(R, D, h):
    n = len(D["pi"]); W = torch.tensor(np.array([D["z"][o - 24:o] for o in range(228, n - h + 1)]))
    with torch.no_grad():
        for _ in range(h):
            W = torch.cat([W[:, 1:], R(W)[:, None]], dim=1)
    return W[:, -1].numpy() * D["sd"] + D["mu"]


# Test de Diebold et Mariano (1995), correction de Harvey, Leybourne et Newbold (1997) ;
# poids de Bartlett (Newey et West, 1987) si la variance à poids rectangulaires n'est pas positive.
def diebold_mariano(e1, e2, h=1):
    d = np.asarray(e1) ** 2 - np.asarray(e2) ** 2; n = len(d); db = d.mean()
    gam = [np.sum((d[k:] - db) * (d[:n - k] - db)) / n for k in range(h)]
    V = gam[0] + 2 * sum(gam[1:])
    if V <= 0:
        V = gam[0] + 2 * sum((1 - k / h) * gam[k] for k in range(1, h))
    dm = db / math.sqrt(V / n); hln = dm * math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return hln, 2 * stats.t.sf(abs(hln), n - 1)


# Choix sur la validation : AR(p), p = 1..13, et AR saisonnier, p = 0..3 (erreur à 1 pas, 2018-2020).
def choisir(pi):
    va = {p: rmse([pi[t] - ar_prevoir(ar_mco(pi[:192], p), pi[:t], 1) for t in range(192, 228)]) for p in range(1, 14)}
    vs = {p: rmse([pi[t] - ars_prevoir(ars_mco(pi[:192], p), pi[:t], 1) for t in range(192, 228)]) for p in range(0, 4)}
    return min(va, key=va.get), min(vs, key=vs.get), va, vs


def partie1():
    pi, origine = charger_serie()
    print("données :", origine, ";", len(pi), "mois")
    montrer("janvier à juin 2002 (variation mensuelle, %)", pi[:6], 3)
    A = annuelle(pi)
    montrer("glissement annuel en décembre 2011, 2012, 2021, 2022, 2025 (%)", [A[12 * (y - 2002)] for y in (2011, 2012, 2021, 2022, 2025)], 2)
    montrer("moyenne et écart-type sur 2002-2025", [pi.mean(), pi.std()], 3)
    montrer("moyenne par mois, janvier à décembre (2002-2017)", [pi[:192][m::12].mean() for m in range(12)], 3)
    montrer("autocorrélations d'ordre 1 et 12", [np.corrcoef(pi[1:], pi[:-1])[0, 1], np.corrcoef(pi[12:], pi[:-12])[0, 1]], 3)


def partie2():
    pi, _ = charger_serie(); pa, ps, va, vs = choisir(pi)
    montrer("AR(p), RMSE de validation pour p = 1, 2, 3, 6, 12, 13", [va[p] for p in (1, 2, 3, 6, 12, 13)])
    print("AR(p) retenu : p =", pa)
    montrer("AR saisonnier, RMSE de validation pour p = 0, 1, 2, 3", [vs[p] for p in range(4)])
    print("AR saisonnier retenu : p =", ps)
    b = ars_mco(pi[:192], ps)
    montrer("AR saisonnier : effets des mois, janvier à décembre", b[:12], 3)
    montrer("AR saisonnier : coefficients des retards", b[12:], 3)
    print("paramètres : AR(p)", pa + 1, "; AR saisonnier", 12 + ps)


def reseau(typ, nom):
    D = donnees(); R, k, rv, trace = entrainer(typ, 2801, D)
    for pas, re, rvv in trace:                     # au-delà de 300 pas, les arrondis divergent d'un logiciel à l'autre
        if pas % 100 == 0 and pas <= 300:
            montrer(f"{nom}, pas {pas} : RMSE estimation, validation", [re, rvv])
    print(f"meilleure validation au pas {k}")
    montrer(f"{nom} : RMSE de validation retenue, RMSE au test (h = 1)", [rv, rmse(D["pi"][228:] - prev_reseau(R, D, 1))])
    print(f"{nom} : paramètres", sum(p.numel() for p in R.parameters()))


def partie3():
    reseau("lstm", "LSTM")


def partie4():
    reseau("tr", "Transformer")


def partie5():
    D = donnees(); pi = D["pi"]; n = len(pi); pa, ps, _, _ = choisir(pi)
    ba, bs = ar_mco(pi[:192], pa), ars_mco(pi[:192], ps)
    q = np.mean(np.abs(pi[12:192] - pi[:180]))
    montrer("échelle q de la MASE (naïf saisonnier, 2002-2017)", q)
    print("ordre des modèles : naïf, naïf saisonnier, AR(p), AR saisonnier, LSTM, Transformer")
    for h in (1, 3, 12):
        o = np.arange(228, n - h + 1); c = pi[o + h - 1]
        E = [c - pi[o - 1], c - pi[o + h - 13], c - np.array([ar_prevoir(ba, pi[:t], h) for t in o]),
             c - np.array([ars_prevoir(bs, pi[:t], h) for t in o]),
             c - prev_reseau(entrainer("lstm", 2801, D)[0], D, h), c - prev_reseau(entrainer("tr", 2801, D)[0], D, h)]
        montrer(f"h = {h} ({len(o)} prévisions) : RMSE", [rmse(e) for e in E])
        montrer(f"h = {h} : MASE", [mae(e) / q for e in E], 3)
        montrer(f"h = {h} : DM corrigé et p, LSTM contre AR saisonnier", diebold_mariano(E[4], E[3], h))
        montrer(f"h = {h} : DM corrigé et p, Transformer contre AR saisonnier", diebold_mariano(E[5], E[3], h))


def partie6():
    D = donnees()
    for typ, nom in (("lstm", "LSTM"), ("tr", "Transformer")):
        L = []
        for g in range(2801, 2806):
            R, k, rv, _ = entrainer(typ, g, D)
            L.append((g, k, rv, rmse(D["pi"][228:] - prev_reseau(R, D, 1))))
            print(f"{nom}, graine {g} : meilleur pas {k} ; validation, test (h = 1) : {f(rv)} {f(L[-1][3])}")
        montrer(f"{nom} : test minimal, médian, maximal", [min(x[3] for x in L), np.median([x[3] for x in L]), max(x[3] for x in L)])
        g = min(L, key=lambda x: x[2])
        print(f"{nom} : graine choisie par la validation {g[0]}, test {f(g[3])}")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, len(PARTIES) + 1)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
