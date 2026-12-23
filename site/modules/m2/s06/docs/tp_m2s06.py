"""Module 2, séance 2.6 — Auto-attention et Transformer.
TP en Python : NumPy et PyTorch (calcul en double précision).

    python tp_m2s06.py        exécute les six parties (la partie 6 prend une dizaine de secondes)
    python tp_m2s06.py 6      exécute seulement la partie 6

Données SIMULÉES : la série "saison12" de la séance 2.5 (tendance + profil mensuel fixe + bruit),
produite par le programme lui-même (générateur de Park et Miller, graine 2501). Aucune valeur ne décrit
une économie réelle.
"""
import sys
import numpy as np
import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)
M = 2147483647


def f(v, k=4):
    """Un nombre écrit avec k décimales (même affichage qu'en R)."""
    return f"{v:.{k}f}"


def montrer(nom, v, k=4):
    """Affiche "nom : v1 v2 ..." avec k décimales."""
    v = np.ravel(np.asarray(v, dtype=float))
    v = np.where(np.abs(v) < 0.5 * 10**-k, 0.0, v)  # évite l'affichage -0.0000
    print(f"{nom} : " + " ".join(f(a, k) for a in v))


class ParkMiller:
    """Générateur de Park et Miller : s <- 16807 s mod (2^31 - 1) ; dix valeurs jetées."""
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


def auto_attention(X, masque=False):
    """Auto-attention avec W_Q = W_K = W_V = I : chaque date est requête, clé et valeur."""
    X = torch.as_tensor(X)
    S = X @ X.T / np.sqrt(X.shape[1])
    if masque:
        S = S.masked_fill(torch.triu(torch.ones(S.shape, dtype=torch.bool), 1), float("-inf"))
    A = torch.softmax(S, dim=1)
    return S.numpy(), A.numpy(), (A @ X).numpy()


def encodage_position(L, d):
    """Encodage sinusoïdal : PE(t, 2i) = sin(t / 10000^(2i/d)), PE(t, 2i+1) = cos(t / 10000^(2i/d)), t = 0, 1, ..."""
    pos = np.arange(L)[:, None]; i = np.arange(d // 2)[None, :]
    PE = np.zeros((L, d))
    PE[:, 0::2] = np.sin(pos / 10000 ** (2 * i / d)); PE[:, 1::2] = np.cos(pos / 10000 ** (2 * i / d))
    return PE


def fenetres(L=24):
    """Série "saison12" centrée-réduite (moyenne et écart-type des mois 1 à 200), fenêtres de L mois
    dont on retire la moyenne ; cible : le mois suivant, moins la même moyenne."""
    g = ParkMiller(2501)
    profil = g.normales(12); profil = 1.5 * (profil - profil.mean())
    bruit = g.normales(300); t = np.arange(1, 301)
    y = 10 + 0.02 * t + profil[(t - 1) % 12] + 0.6 * bruit
    mu, sd = y[:200].mean(), y[:200].std()
    z = (y - mu) / sd
    idx = np.arange(L, 300)
    W = np.stack([z[i - L:i] for i in idx]); mw = W.mean(axis=1)
    return W - mw[:, None], z[idx] - mw, idx + 1, sd


NOMS = ["we", "be", "Wq", "Wk", "Wv", "Wo", "W1", "c1", "W2", "c2", "ws", "bs"]


def poids_depart(d=8, dff=16, graine=2601):
    """Uniformes sur [-1/racine(n_entrée) ; 1/racine(n_entrée)], tirés dans l'ordre de NOMS (comme en R)."""
    g = ParkMiller(graine)
    U = lambda n, fan: (2 * g.uniformes(n) - 1) / np.sqrt(fan)
    P = dict(we=U(d, 1), be=U(d, 1))
    for k in ("Wq", "Wk", "Wv", "Wo"):
        P[k] = U(d * d, d).reshape(d, d)
    P["W1"] = U(d * dff, d).reshape(d, dff); P["c1"] = U(dff, d)
    P["W2"] = U(dff * d, dff).reshape(dff, d); P["c2"] = U(d, dff)
    P["ws"] = U(d, d); P["bs"] = U(1, d)[0]
    return {k: torch.tensor(np.asarray(v, dtype=float), requires_grad=True) for k, v in P.items()}


def bloc(P, X, PE):
    """Un bloc Transformer : jetons, normalisation, auto-attention masquée, résidu, normalisation, MLP, résidu."""
    L, d = PE.shape
    e = X[..., None] * P["we"] + P["be"] + PE                     # jetons : valeur plongée + position
    a = F.layer_norm(e, (d,), eps=1e-5)
    S = (a @ P["Wq"]) @ (a @ P["Wk"]).transpose(1, 2) / np.sqrt(d)
    A = torch.softmax(S.masked_fill(torch.triu(torch.ones(L, L, dtype=torch.bool), 1), float("-inf")), dim=-1)
    h = e + (A @ (a @ P["Wv"])) @ P["Wo"]                         # résidu 1
    b = F.layer_norm(h, (d,), eps=1e-5)
    g = h + torch.relu(b @ P["W1"] + P["c1"]) @ P["W2"] + P["c2"]  # résidu 2
    return g[:, -1, :] @ P["ws"] + P["bs"], A                      # prévision lue sur le dernier jeton


def perte(P, X, Y, PE, m):
    return torch.sum((bloc(P, X, PE)[0] - Y) ** 2 * m) / m.sum()


def partie1():
    X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    S, A, Y = auto_attention(X)
    for i in range(3):
        montrer(f"scores, ligne {i + 1}", S[i])
    for i in range(3):
        montrer(f"poids, ligne {i + 1}", A[i])
    for i in range(3):
        montrer(f"sortie, date {i + 1}", Y[i])
    o = F.scaled_dot_product_attention(torch.tensor(X)[None], torch.tensor(X)[None], torch.tensor(X)[None])
    montrer("bibliothèque : sortie, date 3", o[0, 2].numpy())


def partie2():
    X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]); P = np.array([[0.0, 1, 0], [1, 0, 0], [0, 0, 1]])
    _, _, Y = auto_attention(X); _, _, Y2 = auto_attention(P @ X)
    montrer("dates 1 et 2 échangées : sortie, date 1", Y2[0])
    print("Y(PX) = P Y(X) à 1e-12 près :", "oui" if np.max(np.abs(Y2 - P @ Y)) < 1e-12 else "non")
    PE = encodage_position(3, 2)
    for i in range(3):
        montrer(f"encodage de position, date {i + 1}", PE[i])
    _, _, Yp = auto_attention(X + PE); _, _, Yp2 = auto_attention(P @ X + PE)
    montrer("avec position : sortie, date 1", Yp[0])
    montrer("avec position, dates échangées : sortie, date 1", Yp2[0])
    montrer("écart maximal entre Y(PX + PE) et P Y(X + PE)", np.max(np.abs(Yp2 - P @ Yp)))


def partie3():
    X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    _, A, Y = auto_attention(X, masque=True)
    for i in range(3):
        montrer(f"poids masqués, ligne {i + 1}", A[i])
    montrer("sortie masquée, date 2", Y[1])
    o = F.scaled_dot_product_attention(torch.tensor(X)[None], torch.tensor(X)[None], torch.tensor(X)[None], is_causal=True)
    montrer("bibliothèque (is_causal=True) : sortie, date 2", o[0, 1].numpy())


def partie4():
    x = torch.tensor([1.0, 2.0, 3.0, 6.0])
    montrer("jeton normalisé", F.layer_norm(x, (4,), eps=1e-5).numpy())
    P = poids_depart()
    n = [P["we"].numel() + P["be"].numel(), sum(P[k].numel() for k in ("Wq", "Wk", "Wv", "Wo")),
         sum(P[k].numel() for k in ("W1", "c1", "W2", "c2")), P["ws"].numel() + P["bs"].numel()]
    print("paramètres : entrée, attention, MLP, sortie, total :", " ".join(map(str, n + [sum(n)])))
    X, Y, t, sd = fenetres()
    PE = torch.tensor(encodage_position(24, 8))
    with torch.no_grad():
        s, A = bloc(P, torch.tensor(X), PE)
    montrer("au départ : prévisions des fenêtres 1 à 3", s[:3].numpy())
    montrer("au départ : poids du dernier jeton, retards 1 à 4", A[0, -1, [23, 22, 21, 20]].numpy())


def partie5():
    P = poids_depart(); X, Y, t, sd = fenetres()
    X, Y = torch.tensor(X), torch.tensor(Y); m = torch.tensor((t <= 200).astype(float))
    PE = torch.tensor(encodage_position(24, 8))
    L0 = perte(P, X, Y, PE, m); L0.backward()
    montrer("perte au départ", L0.item(), 6)
    cibles = [("Wq", (0, 0)), ("Wo", (1, 2)), ("c1", (3,)), ("ws", (7,)), ("be", (0,))]
    montrer("gradient de W_q[1,1], W_o[2,3], c_1[4], w_s[8], b_e[1]", [P[k].grad[i].item() for k, i in cibles], 6)
    e = 1e-6; ecart = 0.0
    for k, i in cibles:                          # contrôle indépendant : différences finies centrées
        with torch.no_grad():
            P[k][i] += e; lp = perte(P, X, Y, PE, m).item(); P[k][i] -= 2 * e; lm = perte(P, X, Y, PE, m).item(); P[k][i] += e
        ecart = max(ecart, abs((lp - lm) / (2 * e) - P[k].grad[i].item()))
    print("contrôle indépendant : écart maximal inférieur à 1e-6 :", "oui" if ecart < 1e-6 else "non")


def partie6():
    P = poids_depart(); X, Y, t, sd = fenetres()
    X, Y = torch.tensor(X), torch.tensor(Y)
    est, val, te = t <= 200, (t > 200) & (t <= 250), t > 250
    m = torch.tensor(est.astype(float)); PE = torch.tensor(encodage_position(24, 8))
    opt = torch.optim.Adam(list(P.values()), lr=0.01)
    meilleur = (np.inf, 0, 0.0, None)
    for k in range(1, 501):
        opt.zero_grad(); perte(P, X, Y, PE, m).backward(); opt.step()
        if k % 25 == 0:
            with torch.no_grad():
                s, A = bloc(P, X, PE)
            r = [float(np.sqrt(np.mean((s.numpy() - Y.numpy())[q] ** 2)) * sd) for q in (est, val, te)]
            if k % 100 == 0:
                montrer(f"pas {k} : RMSE estimation, validation, test", r)
            if r[1] < meilleur[0]:
                meilleur = (r[1], k, r[2], A[:, -1, :][torch.tensor(te)].mean(0).numpy())
    print(f"meilleure validation au pas {meilleur[1]}")
    montrer("RMSE validation, test à ce pas", [meilleur[0], meilleur[2]])
    a = meilleur[3]; o = np.argsort(-a)[:3]
    print("dernier jeton, retards les plus regardés :", " ".join(str(24 - j) for j in o))
    montrer("leurs poids moyens (fenêtres de test)", a[o])


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6]

if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, len(PARTIES) + 1)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
