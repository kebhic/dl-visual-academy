"""Module 2, séance 2.4 — LSTM et GRU.
TP en Python : NumPy et PyTorch (calcul en double précision).

    python tp_m2s04.py        exécute les six parties (la partie 6 prend environ une minute)
    python tp_m2s04.py 3      exécute seulement la partie 3

Données SIMULÉES : la tâche de mémoire de la séance 2.3 (générateur de Park et Miller,
graines 2301 et 2302), produite par le programme lui-même. Aucune valeur ne décrit une économie réelle.

Disposition des poids de PyTorch. LSTM : portes dans l'ordre i, f, g, o ; GRU : r, z, n.
Chaque couche a deux vecteurs de biais (bias_ih et bias_hh), qui s'additionnent.
"""
import sys
import numpy as np
import torch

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


def donnees_memoire(L, N, graine):
    """Tâche de mémoire de la séance 2.3 : signal (+1 ou -1) à la date 1, bruit N(0 ; 1) à chaque date."""
    g = ParkMiller(graine)
    s = np.where(g.uniformes(N) < 0.5, 1.0, -1.0)
    X = np.zeros((N, L, 2))
    X[:, 0, 0] = s
    X[:, :, 1] = g.normales(N * L).reshape(N, L)
    return X, s


sig = lambda a: 1 / (1 + np.exp(-a))


def pas_lstm(x, h, c, u, w, b):
    """Un pas de LSTM scalaire, porte par porte ; u, w, b : dictionnaires indexés par i, f, g, o."""
    a = {k: u[k] * x + w[k] * h + b[k] for k in "ifgo"}
    i, fo, g, o = sig(a["i"]), sig(a["f"]), np.tanh(a["g"]), sig(a["o"])
    c2 = fo * c + i * g                 # garder une part de l'ancienne cellule, ajouter du nouveau
    return o * np.tanh(c2), c2, dict(i=i, f=fo, g=g, o=o)


def pas_gru(x, h, u, w, b):
    """Un pas de GRU scalaire (convention PyTorch) ; u, w, b indexés par r, z, n."""
    r = sig(u["r"] * x + w["r"] * h + b["r"])
    z = sig(u["z"] * x + w["z"] * h + b["z"])
    n = np.tanh(u["n"] * x + b["n"] + r * (w["n"] * h))
    return (1 - z) * n + z * h, dict(r=r, z=z, n=n)


class Reseau(torch.nn.Module):
    """LSTM de PyTorch (H = 4) suivi d'une sortie linéaire sur le dernier état."""
    def __init__(self, H=4, d=2, graine=31, bf=0.0):
        super().__init__()
        self.lstm = torch.nn.LSTM(d, H, batch_first=True)
        g = ParkMiller(graine)                       # mêmes tirages qu'en R : W_hh, W_ih, v
        with torch.no_grad():
            self.lstm.weight_hh_l0.copy_(torch.tensor(g.uniformes(4 * H * H) - 0.5).reshape(4 * H, H))
            self.lstm.weight_ih_l0.copy_(torch.tensor(g.uniformes(4 * H * d) - 0.5).reshape(4 * H, d))
            self.lstm.bias_ih_l0.zero_()
            self.lstm.bias_hh_l0.zero_()
            self.lstm.bias_ih_l0[H:2 * H] = bf      # biais de départ de la porte d'oubli
        self.v = torch.nn.Parameter(torch.tensor(g.uniformes(H) - 0.5))
        self.c = torch.nn.Parameter(torch.tensor(0.0))

    def forward(self, X):
        sortie, (h, c) = self.lstm(torch.as_tensor(X))
        return sortie[:, -1, :] @ self.v + self.c, h[0], c[0]


def poids_numpy(R):
    """Les poids du réseau PyTorch, en tableaux NumPy."""
    return {k: p.detach().numpy().copy() for k, p in R.named_parameters()}


def arriere_main(P, X, y):
    """Rétropropagation dans le temps du LSTM, écrite à la main (NumPy), mêmes noms que PyTorch."""
    N, L, _ = X.shape
    Wih, Whh, b = P["lstm.weight_ih_l0"], P["lstm.weight_hh_l0"], P["lstm.bias_ih_l0"] + P["lstm.bias_hh_l0"]
    H = Whh.shape[1]
    h, c, mem = np.zeros((N, H)), np.zeros((N, H)), []
    for t in range(L):                                       # passage avant : on garde tout
        a = X[:, t] @ Wih.T + h @ Whh.T + b
        i, fo, g, o = sig(a[:, :H]), sig(a[:, H:2 * H]), np.tanh(a[:, 2 * H:3 * H]), sig(a[:, 3 * H:])
        c2 = fo * c + i * g
        mem.append((X[:, t], h, c, i, fo, g, o, c2))
        h, c = o * np.tanh(c2), c2
    d = 2 * (h @ P["v"] + P["c"] - y) / N
    G = {k: np.zeros_like(v) for k, v in P.items()}
    G["v"], G["c"] = h.T @ d, d.sum()
    dh, dc = np.outer(d, P["v"]), np.zeros((N, H))
    for x, hp, cp, i, fo, g, o, c2 in reversed(mem):        # passage arrière
        tc = np.tanh(c2)
        dc = dc + dh * o * (1 - tc ** 2)                     # la cellule reçoit aussi le gradient de h
        da = np.hstack([dc * g * i * (1 - i), dc * cp * fo * (1 - fo), dc * i * (1 - g ** 2), dh * tc * o * (1 - o)])
        G["lstm.weight_ih_l0"] += da.T @ x
        G["lstm.weight_hh_l0"] += da.T @ hp
        G["lstm.bias_ih_l0"] += da.sum(0)
        G["lstm.bias_hh_l0"] += da.sum(0)
        dh, dc = da @ Whh, dc * fo                           # le chemin de la cellule : multiplié par f
    return G


def rapport_cellule(L, bf):
    """|dL/dc_1| / |dL/dc_L| au départ, par la différentiation automatique de PyTorch."""
    R = Reseau(bf=bf)
    X, y = donnees_memoire(L, 200, 2301)
    cellule = torch.nn.LSTMCell(2, 4)
    with torch.no_grad():
        for nom in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
            getattr(cellule, nom).copy_(getattr(R.lstm, nom + "_l0"))
    X = torch.tensor(X)
    h, c, cs = torch.zeros(200, 4), torch.zeros(200, 4), []
    for t in range(L):
        h, c = cellule(X[:, t], (h, c))
        c.retain_grad()
        cs.append(c)
    perte = torch.mean((h @ R.v + R.c - torch.tensor(y)) ** 2)
    perte.backward()
    return float(cs[0].grad.norm() / cs[-1].grad.norm())


def entrainer(L, bf, graine=31, pas=0.1, etapes=200, ecretage=1.0, tous=100):
    """Descente de gradient avec écrêtage de la norme ; affiche perte et précision au test tous les `tous` pas."""
    X, y = donnees_memoire(L, 200, 2301)
    Xt, yt = donnees_memoire(L, 200, 2302)
    R = Reseau(graine=graine, bf=bf)
    y = torch.tensor(y)
    for k in range(1, etapes + 1):
        R.zero_grad()
        perte = torch.mean((R(X)[0] - y) ** 2)
        perte.backward()
        with torch.no_grad():
            norme = torch.sqrt(sum(torch.sum(p.grad ** 2) for p in R.parameters()))
            for p in R.parameters():
                if norme > ecretage:
                    p.grad *= ecretage / norme
                p -= pas * p.grad
        if k % tous == 0:
            with torch.no_grad():
                precision = np.mean(np.sign(R(Xt)[0].numpy()) == yt)
            print(f"b_f = {f(bf, 0)}, pas {k} : perte {f(perte.item())}, précision au test {f(precision, 3)}")


def partie1():
    u = dict(i=1.0, f=1.0, g=1.0, o=1.0); w = dict(i=0.0, f=0.0, g=0.0, o=0.0); b = dict(i=-1.0, f=1.0, g=0.0, o=0.0)
    h1, c1, p = pas_lstm(1.0, 0.0, 0.5, u, w, b)
    montrer("portes f, i, o et candidat g", [p["f"], p["i"], p["o"], p["g"]])
    montrer("garder f c_0, ajouter i g", [p["f"] * 0.5, p["i"] * p["g"]])
    montrer("c_1, tanh(c_1), h_1", [c1, np.tanh(c1), h1])
    for bf in (-3.0, 5.0):
        montrer(f"c_1 si b_f = {f(bf, 0)}", pas_lstm(1.0, 0.0, 0.5, u, w, dict(b, f=bf))[1])
    cellule = torch.nn.LSTMCell(1, 1)
    with torch.no_grad():
        cellule.weight_ih.copy_(torch.tensor([[1.0], [1.0], [1.0], [1.0]]))
        cellule.weight_hh.zero_()
        cellule.bias_ih.copy_(torch.tensor([-1.0, 1.0, 0.0, 0.0]))
        cellule.bias_hh.zero_()
        h, c = cellule(torch.tensor([[1.0]]), (torch.tensor([[0.0]]), torch.tensor([[0.5]])))
    montrer("cellule complète : h_1, c_1", [h.item(), c.item()])


def partie2():
    u = dict(r=1.0, z=1.0, n=1.0); w = dict(r=0.0, z=0.0, n=1.0); b = dict(r=0.0, z=-1.0, n=0.0)
    h1, p = pas_gru(1.0, 0.5, u, w, b)
    montrer("portes r, z et candidat n", [p["r"], p["z"], p["n"]])
    montrer("h_1 = (1 - z) n + z h_0", h1)
    cellule = torch.nn.GRUCell(1, 1)
    with torch.no_grad():
        cellule.weight_ih.copy_(torch.tensor([[1.0], [1.0], [1.0]]))
        cellule.weight_hh.copy_(torch.tensor([[0.0], [0.0], [1.0]]))
        cellule.bias_ih.copy_(torch.tensor([0.0, -1.0, 0.0]))
        cellule.bias_hh.zero_()
        h = cellule(torch.tensor([[1.0]]), torch.tensor([[0.5]]))
    montrer("cellule complète : h_1", h.item())
    for H, d in ((4, 2), (64, 1)):
        n = [sum(p.numel() for p in m(d, H).parameters()) for m in (torch.nn.RNN, torch.nn.GRU, torch.nn.LSTM)]
        print(f"paramètres RNN, GRU, LSTM (H = {H}, d = {d}, deux biais) : " + " ".join(map(str, n)))


def partie3():
    R = Reseau(bf=3.0)
    X, y = donnees_memoire(5, 200, 2301)
    with torch.no_grad():
        s, h, c = R(X)
    montrer("séquence 1 : h_5", h[0].numpy())
    montrer("séquence 1 : c_5", c[0].numpy())
    montrer("sorties des séquences 1 à 3", s[:3].numpy())
    montrer("signaux des séquences 1 à 3", y[:3])


def partie4():
    R = Reseau(bf=3.0)
    X, y = donnees_memoire(5, 200, 2301)
    perte = torch.mean((R(X)[0] - torch.tensor(y)) ** 2)
    perte.backward()
    montrer("perte", perte.item())
    montrer("dL/dv", R.v.grad.numpy(), 6)
    montrer("dL/db_f (biais de la porte d'oubli)", R.lstm.bias_ih_l0.grad[4:8].numpy(), 6)
    G = arriere_main(poids_numpy(R), X, y)
    ecart = max(np.max(np.abs(G[k] - p.grad.numpy())) for k, p in R.named_parameters())
    print("contrôle indépendant : écart maximal inférieur à 1e-6 :", "oui" if ecart < 1e-6 else "non")


def partie5():
    for bf in (0.0, 3.0):
        for L in (10, 40):
            print(f"b_f = {f(bf, 0)}, L = {L} : |dL/dc_1| / |dL/dc_L| = {rapport_cellule(L, bf):.3e}")
    print(f"produit de 39 portes d'oubli : sigma(0)^39 = {sig(0.0) ** 39:.3e}, sigma(3)^39 = {sig(3.0) ** 39:.3e}")


def partie6():
    for bf in (0.0, 3.0):
        entrainer(60, bf)


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6]

if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, len(PARTIES) + 1)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
