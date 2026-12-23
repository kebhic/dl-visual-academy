"""Module 2, séance 2.3 — Rétropropagation dans le temps.
TP en Python (NumPy seul).

    python tp_m2s03.py        exécute les six parties
    python tp_m2s03.py 5      exécute seulement la partie 5

Données SIMULÉES (générateur de Park et Miller, comme aux modules 0 et 1) :
- parties 4 et 5 : la tâche de mémoire, produite ici même (graines 2301 et 2302) ;
- partie 6 : serie_ar1_bruitee_simulee.csv, la série de la séance 2.2.
Aucune valeur ne décrit une économie réelle.
"""
import sys
import numpy as np

M = 2147483647


def f(v, k=4):
    """Un nombre écrit avec k décimales (même affichage qu'en R)."""
    return f"{v:.{k}f}"


def montrer(nom, v, k=4):
    """Affiche "nom : v1 v2 ..." avec k décimales."""
    v = np.ravel(np.asarray(v, dtype=float))
    v = np.where(np.abs(v) < 0.5 * 10**-k, 0.0, v)  # évite l affichage -0.0000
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


def perte_scalaire(w, u=1.0, v=1.0, x=(1.0, 0.0, 0.0), cible=1.0):
    """Exemple scalaire : h_t = tanh(w h_(t-1) + u x_t), h_0 = 0, sortie v h_T, perte (sortie - cible)^2.
    Renvoie la perte et les états (h_0, ..., h_T)."""
    h = [0.0]
    for xt in x:
        h.append(np.tanh(w * h[-1] + u * xt))
    return (v * h[-1] - cible) ** 2, np.array(h)


def arriere_scalaire(w, u=1.0, v=1.0, x=(1.0, 0.0, 0.0), cible=1.0):
    """Rétropropagation dans le temps de l'exemple scalaire.
    Renvoie (dl/dw, dl/du, dl/dv) et le tableau des dates : t, g_t, delta_t, delta_t h_(t-1)."""
    perte, h = perte_scalaire(w, u, v, x, cible)
    T = len(x)
    g = 2 * (v * h[T] - cible) * v                  # g_T = dl/dh_T
    dw = du = 0.0
    lignes = []
    for t in range(T, 0, -1):
        delta = g * (1 - h[t] ** 2)                 # traverser la tangente
        dw += delta * h[t - 1]
        du += delta * x[t - 1]
        lignes.append([t, g, delta, delta * h[t - 1]])
        g = delta * w                               # traverser le poids récurrent
    return np.array([dw, du, 2 * (v * h[T] - cible) * h[T]]), np.array(lignes)


def donnees_memoire(L, N, graine):
    """N séquences de longueur L, deux entrées par date : le signal (+1 ou -1) à la date 1 puis 0,
    et un bruit N(0 ; 1) à chaque date. Cible : le signal."""
    g = ParkMiller(graine)
    s = np.where(g.uniformes(N) < 0.5, 1.0, -1.0)
    X = np.zeros((N, L, 2))
    X[:, 0, 0] = s
    X[:, :, 1] = g.normales(N * L).reshape(N, L)
    return X, s


def poids_depart(H=4, d=2, graine=31):
    """Poids uniformes sur [-0,5 ; 0,5] (Park-Miller), dans l'ordre W, U, v ; biais nuls."""
    g = ParkMiller(graine)
    return dict(W=(g.uniformes(H * H) - 0.5).reshape(H, H), U=(g.uniformes(H * d) - 0.5).reshape(H, d),
                b=np.zeros(H), v=g.uniformes(H) - 0.5, c=0.0)


def avant(P, X):
    """Passage avant pour N séquences à la fois ; renvoie les états (h_0, ..., h_L) et la sortie finale."""
    Hs = [np.zeros((X.shape[0], len(P["b"])))]
    for t in range(X.shape[1]):
        Hs.append(np.tanh(Hs[-1] @ P["W"].T + X[:, t, :] @ P["U"].T + P["b"]))
    return Hs, Hs[-1] @ P["v"] + P["c"]


def gradient(P, X, y):
    """Rétropropagation dans le temps de la perte quadratique moyenne.
    Renvoie le gradient, la perte et la norme de dL/dh_t pour t = L, ..., 1."""
    L = X.shape[1]
    Hs, sortie = avant(P, X)
    d = 2 * (sortie - y) / len(y)
    G = dict(W=np.zeros_like(P["W"]), U=np.zeros_like(P["U"]), b=np.zeros_like(P["b"]), v=Hs[-1].T @ d, c=d.sum())
    dH = np.outer(d, P["v"])
    normes = []
    for t in range(L, 0, -1):
        normes.append(np.sqrt(np.sum(dH ** 2)))
        dA = dH * (1 - Hs[t] ** 2)
        G["W"] += dA.T @ Hs[t - 1]
        G["U"] += dA.T @ X[:, t - 1, :]
        G["b"] += dA.sum(axis=0)
        dH = dA @ P["W"]
    return G, np.mean((sortie - y) ** 2), np.array(normes)


def entrainer(L, graine=31, ecretage=0.0, pas=0.1, etapes=2000):
    """Descente de gradient sur 200 séquences ; écrêtage de la norme si ecretage > 0.
    Renvoie la perte finale et la précision au test."""
    X, y = donnees_memoire(L, 200, 2301)
    Xt, yt = donnees_memoire(L, 200, 2302)
    P = poids_depart(graine=graine)
    for _ in range(etapes):
        G, perte, _ = gradient(P, X, y)
        norme = np.sqrt(sum(np.sum(np.asarray(a) ** 2) for a in G.values()))
        if ecretage > 0 and norme > ecretage:
            G = {k: a * ecretage / norme for k, a in G.items()}
        for k in P:
            P[k] = P[k] - pas * G[k]
    return perte, np.mean(np.sign(avant(P, Xt)[1]) == yt)


def lire(fichier="serie_ar1_bruitee_simulee.csv"):
    return np.loadtxt(fichier, delimiter=",", skiprows=1)[:, 1]


def rnn_serie(y, H=4, pas=0.05, etapes=3000, tous=250, echelle=3.0):
    """RNN tanh appris par rétropropagation dans le temps sur la série (cibles des dates 2 à 200) ;
    affiche les RMSE d'estimation, de validation et de test tous les `tous` pas."""
    g = ParkMiller(31)
    P = dict(W=(g.uniformes(H * H) - 0.5).reshape(H, H), U=g.uniformes(H) - 0.5, b=np.zeros(H), v=g.uniformes(H) - 0.5, c=0.0)
    x, cible, t = y[:299] / echelle, y[1:] / echelle, np.arange(2, 301)
    m = (t <= 200).astype(float)
    for k in range(1, etapes + 1):
        hs = np.zeros((300, H))                     # hs[i] : état après i dates
        for i in range(299):
            hs[i + 1] = np.tanh(P["W"] @ hs[i] + P["U"] * x[i] + P["b"])
        prev = hs[1:] @ P["v"] + P["c"]             # prev[i] prévoit y_(i+2)
        dp = 2 * (prev - cible) * m / m.sum()
        G = dict(W=np.zeros((H, H)), U=np.zeros(H), b=np.zeros(H), v=hs[1:].T @ dp, c=dp.sum())
        dh = np.zeros(H)
        for i in range(299, 0, -1):
            dh = dh + dp[i - 1] * P["v"]
            da = dh * (1 - hs[i] ** 2)
            G["W"] += np.outer(da, hs[i - 1])
            G["U"] += da * x[i - 1]
            G["b"] += da
            dh = P["W"].T @ da
        for kk in P:
            P[kk] = P[kk] - pas * G[kk]
        if k % tous == 0:
            hs = np.zeros((300, H))
            for i in range(299):
                hs[i + 1] = np.tanh(P["W"] @ hs[i] + P["U"] * x[i] + P["b"])
            pr = echelle * (hs[1:] @ P["v"] + P["c"])
            r = lambda sel: np.sqrt(np.mean((y[1:][sel] - pr[sel]) ** 2))
            montrer(f"pas {k} : RMSE estimation, validation, test", [r(t <= 200), r((t > 200) & (t <= 250)), r(t > 250)])


def partie1():
    perte, h = perte_scalaire(0.5)
    montrer("états h_1, h_2, h_3", h[1:])
    montrer("perte", perte)


def partie2():
    grad, lignes = arriere_scalaire(0.5)
    for t, g, delta, contrib in lignes:
        montrer(f"date {int(t)} : g_t, delta_t, delta_t h_(t-1)", [g, delta, contrib])
    montrer("rétropropagation : dl/dw, dl/du, dl/dv", grad, 6)
    e = 1e-5
    df = [(perte_scalaire(0.5 + e)[0] - perte_scalaire(0.5 - e)[0]) / (2 * e),
          (perte_scalaire(0.5, 1 + e)[0] - perte_scalaire(0.5, 1 - e)[0]) / (2 * e),
          (perte_scalaire(0.5, 1, 1 + e)[0] - perte_scalaire(0.5, 1, 1 - e)[0]) / (2 * e)]
    montrer("différences finies : dl/dw, dl/du, dl/dv", df, 6)
    print("écart maximal inférieur à 1e-8 :", "oui" if np.max(np.abs(grad - df)) < 1e-8 else "non")


def partie3():
    _, h = perte_scalaire(0.5)
    facteurs = 0.5 * (1 - h[[3, 2]] ** 2)
    grad, lignes = arriere_scalaire(0.5)
    montrer("facteurs w(1 - h_t^2), t = 3 puis 2", facteurs)
    montrer("g_3 x produit des facteurs, g_1", [lignes[0, 1] * facteurs.prod(), lignes[2, 1]])
    montrer("a^20 pour a = 0,5 ; 0,9 ; 0,99", [0.5 ** 20, 0.9 ** 20, 0.99 ** 20], 7)
    montrer("1,5^20", 1.5 ** 20, 1)
    W = np.array([[0.5, -0.3], [0.2, 0.4]])
    montrer("valeurs singulières de W", np.linalg.svd(W, compute_uv=False))
    print("norme de W^20 :", f"{np.linalg.norm(np.linalg.matrix_power(W, 20), 2):.3e}")


def partie4():
    X, y = donnees_memoire(5, 200, 2301)
    montrer("première séquence, signal puis bruit (5 dates)", np.concatenate([X[0, :, 0], X[0, :, 1]]))
    P = poids_depart()
    for L in (2, 5, 10, 20, 40):
        X, y = donnees_memoire(L, 200, 2301)
        _, perte, normes = gradient(P, X, y)
        print(f"L = {L} : perte de départ {f(perte)}, rapport |dL/dh_1| / |dL/dh_L| = {normes[-1] / normes[0]:.3e}")


def partie5():
    for L, ec in ((10, 0.0), (10, 1.0), (30, 1.0)):
        perte, precision = entrainer(L, 31, ec)
        print(f"L = {L}, écrêtage {f(ec, 1)} : perte finale {f(perte)}, précision au test {f(precision, 3)}")


def partie6():
    rnn_serie(lire())


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6]

if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, len(PARTIES) + 1)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
