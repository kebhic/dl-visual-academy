"""Module 2, séance 2.2 — Le réseau récurrent.
TP en Python (NumPy seul).

    python tp_m2s02.py        exécute les six parties
    python tp_m2s02.py 4      exécute seulement la partie 4

Données : serie_ar1_bruitee_simulee.csv, 300 dates SIMULÉES (simuler_series.py) :
un signal s_t = 0,9 s_(t-1) + e_t observé avec une erreur de mesure, y_t = s_t + 1,5 n_t.
La colonne signal n'est utilisée qu'à la partie 6, à titre d'illustration.
Découpage chronologique : estimation t <= 200, validation 201 à 250, test 251 à 300.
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


def lire(colonne=1, fichier="serie_ar1_bruitee_simulee.csv"):
    """Colonne 1 : la série observée y ; colonne 2 : le signal s (simulé, invisible en pratique)."""
    return np.loadtxt(fichier, delimiter=",", skiprows=1)[:, colonne]


def rmse(a, b):
    """Racine de l'erreur quadratique moyenne."""
    return np.sqrt(np.mean((a - b) ** 2))


def autocorr(y, k=1):
    """Autocorrélation d'ordre k (même définition que acf de R)."""
    d = y - y.mean()
    return np.sum(d[k:] * d[:-k]) / np.sum(d * d)


def fenetres(y, p):
    """Fenêtres glissantes : ligne t = (y_(t-p), ..., y_(t-1)), pour t = p+1, ..., n."""
    return np.array([y[t - p:t] for t in range(p, len(y))])


def mco(X, y):
    """Moindres carrés avec constante : (a, b_1, ..., b_p)."""
    A = np.column_stack([np.ones(len(y)), X])
    return np.linalg.solve(A.T @ A, A.T @ y)


def prevoir(b, X):
    """Prévision d'un modèle linéaire estimé par mco."""
    return b[0] + X @ b[1:]


def etats(x, W, U, b=None):
    """Passage avant d'un réseau récurrent : h_t = tanh(W h_(t-1) + U x_t + b), h_0 = 0.
    Renvoie la matrice des états, une ligne par date."""
    H, h = np.zeros((len(x), len(U))), np.zeros(len(U))
    b = np.zeros(len(U)) if b is None else b
    for t in range(len(x)):
        h = np.tanh(W @ h + U * x[t] + b)
        H[t] = h
    return H


def etats_lineaires(x, w, u=1.0):
    """Réseau récurrent linéaire scalaire : h_t = w h_(t-1) + u x_t, h_0 = 0."""
    h, p = np.zeros(len(x)), 0.0
    for t in range(len(x)):
        p = w * p + u * x[t]
        h[t] = p
    return h


def rnn_lineaire(y, w):
    """Pour un w donné : états, puis c et v par moindres carrés sur l'estimation.
    Renvoie (c, v, RMSE de validation, RMSE de test) ; la prévision de y_(t+1) est c + v h_t."""
    h = etats_lineaires(y, w)
    H, cible, t = h[:-1], y[1:], np.arange(2, 301)            # t : date de la cible
    c, v = mco(H[t <= 200], cible[t <= 200])
    e_val = (t > 200) & (t <= 250)
    return c, v, rmse(cible[e_val], c + v * H[e_val]), rmse(cible[t > 250], c + v * H[t > 250])


def partie1():
    y, s = lire(1), lire(2)
    montrer("écarts-types de y et du signal", [y.std(ddof=1), s.std(ddof=1)], 3)
    montrer("autocorrélation 1 de y et du signal", [autocorr(y), autocorr(s)], 3)
    val = []
    for p in range(1, 13):
        X, c, t = fenetres(y, p), y[p:], np.arange(p + 1, 301)
        b = mco(X[t <= 200], c[t <= 200])
        e = (t > 200) & (t <= 250)
        val.append(rmse(c[e], prevoir(b, X[e])))
        if p in (1, 11):
            montrer(f"AR({p}) : RMSE de validation, test", [val[-1], rmse(c[t > 250], prevoir(b, X[t > 250]))])
    print("p retenu par la validation :", int(np.argmin(val)) + 1)
    te = np.arange(250, 300)
    montrer("naïve, moyenne : RMSE de test", [rmse(y[te], y[te - 1]), rmse(y[te], y[:200].mean())])


def partie2():
    for w in (0.5, 0.9):
        montrer(f"état scalaire, w = {w}, entrées 1 0 0", etats(np.array([1.0, 0, 0]), np.array([[w]]), np.array([1.0]))[:, 0])
    W = np.array([[0.5, -0.3], [0.2, 0.4]])
    U = np.array([1.0, 0.5])
    H = etats(np.array([1.0, 0.0]), W, U)
    montrer("état de dimension 2, h_1", H[0])
    montrer("état de dimension 2, h_2", H[1])
    print("paramètres, H = 4, une série :", 4 * 4 + 4 * 1 + 4 + 4 + 1)


def partie3():
    y = lire(1)
    for w in (0.5, 0.6, 0.9):
        h = etats_lineaires(y, w)
        somme = np.sum(w ** np.arange(300) * y[::-1])        # somme des w^k y_(300-k)
        montrer(f"w = {w} : h_300 par la boucle, par la somme, demi-vie", [h[-1], somme, np.log(2) / np.log(1 / w)])


def partie4():
    y = lire(1)
    grille = np.round(np.arange(0, 0.951, 0.05), 2)
    res = np.array([rnn_lineaire(y, w) for w in grille])
    montrer("RMSE de validation, w = 0 à 0,45", res[:10, 2])
    montrer("RMSE de validation, w = 0,5 à 0,95", res[10:, 2])
    k = int(np.argmin(res[:, 2]))
    montrer("w retenu", grille[k], 2)
    montrer("c, v, RMSE de validation, de test", res[k])
    montrer("w = 0 (l'AR(1)) : c, v, RMSE de validation, de test", res[0])


def partie5():
    y = lire(1)
    alphas = np.round(np.arange(0.05, 1.001, 0.05), 2)
    val, test = [], []
    for a in alphas:
        prev = np.concatenate([[0.0], etats_lineaires(y, 1 - a, a)[:-1]])   # prévision de y_t : h_(t-1)
        val.append(rmse(y[200:250], prev[200:250]))
        test.append(rmse(y[250:], prev[250:]))
    k = int(np.argmin(val))
    montrer("lissage exponentiel : alpha retenu", alphas[k], 2)
    montrer("RMSE de validation, de test", [val[k], test[k]])
    montrer("alpha = 1 (la naïve) : RMSE de test", test[-1])


def partie6():
    y, s = lire(1), lire(2)
    phi, var_e, var_n, P = 0.9, 1.0, 2.25, 1.0
    for _ in range(2000):                                     # régime permanent du filtre de Kalman
        Pp = phi ** 2 * P + var_e
        K = Pp / (Pp + var_n)
        P = (1 - K) * Pp
    montrer("Kalman : P prédit, gain K, poids récurrent (1 - K) phi", [Pp, K, (1 - K) * phi])
    filtre = etats_lineaires(y, (1 - K) * phi, K)             # état filtré : RNN linéaire, u = K
    prev = np.concatenate([[0.0], phi * filtre[:-1]])         # prévision de y_t : phi * état de la veille
    montrer("Kalman : RMSE de validation, de test", [rmse(y[200:250], prev[200:250]), rmse(y[250:], prev[250:])])
    montrer("écart au signal (test) : état filtré, y", [rmse(s[250:], filtre[250:]), rmse(s[250:], y[250:])])
    g = ParkMiller(31)
    W = (g.uniformes(16) - 0.5).reshape(4, 4)
    U = g.uniformes(4) - 0.5
    H = etats(y, W, U)
    montrer("RNN tanh à 4 états, poids au hasard : h_1", H[0])
    montrer("RNN tanh à 4 états, poids au hasard : h_2", H[1])


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6]

if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, len(PARTIES) + 1)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
