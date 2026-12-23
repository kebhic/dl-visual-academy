"""Module 2, séance 2.5 — L'attention.
TP en Python : NumPy et PyTorch (calcul en double précision).

    python tp_m2s05.py        exécute les six parties
    python tp_m2s05.py 5      exécute seulement la partie 5

Données SIMULÉES : la série "saison12" (tendance + profil mensuel fixe + bruit), produite par le
programme lui-même (générateur de Park et Miller, graine 2501). Aucune valeur ne décrit une économie réelle.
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


def softmax_main(s):
    """Softmax écrit à la main ; on retire le maximum avant l'exponentielle (même résultat, sans débordement)."""
    e = np.exp(np.asarray(s, dtype=float) - np.max(s))
    return e / e.sum()


def serie_saison12(graine=2501, T=300):
    """Série SIMULÉE : 10 + 0,02 t + profil du mois + 0,6 x bruit N(0 ; 1)."""
    g = ParkMiller(graine)
    profil = g.normales(12)
    profil = 1.5 * (profil - profil.mean())       # profil mensuel fixe, de moyenne nulle
    bruit = g.normales(T)
    t = np.arange(1, T + 1)
    return 10 + 0.02 * t + profil[(t - 1) % 12] + 0.6 * bruit, profil


def retards(y, L=24):
    """Cibles y_t pour t = L+1, ..., T et matrice des retards x_(t,k) = y_(t-k), k = 1, ..., L."""
    idx = np.arange(L, len(y))
    return np.stack([y[idx - k] for k in range(1, L + 1)], axis=1), y[idx], idx + 1


def rmse(p, y):
    return float(np.sqrt(np.mean((p - y) ** 2)))


def nadaraya_watson(y, i, h, W=12):
    """Prévision de y_(i+1) (indice Python i) par attention sur le contenu : fenêtres de W mois centrées,
    poids softmax(-|q - k_j|^2 / (2 h^2)), valeurs = ce qui a suivi chaque fenêtre passée."""
    q = y[i - W:i]; mq = q.mean()
    js = np.arange(W, i)
    K = np.stack([y[j - W:j] - y[j - W:j].mean() for j in js])
    v = np.array([y[j] - y[j - W:j].mean() for j in js])
    a = softmax_main(-np.sum((K - (q - mq)) ** 2, axis=1) / (2 * h * h))
    return mq + a @ v, a, i - js


def partie1():
    s = np.array([2.0, 1.0, 0.0]); v = np.array([10.0, 20.0, 30.0])
    montrer("exp(2), exp(1), exp(0)", np.exp(s))
    a = softmax_main(s)
    montrer("poids alpha", a)
    montrer("alpha x valeurs", a * v)
    montrer("sortie = somme", a @ v)
    for k in (0.0, 3.0):
        montrer(f"scores x {f(k, 0)} : poids", softmax_main(k * s))
    montrer("scores 12, 11, 10 : poids", softmax_main(s + 10))
    montrer("bibliothèque : torch.softmax", torch.softmax(torch.tensor(s), dim=0).numpy())
    montrer("deux scores (2, 0) : softmax, sigma(2)", [softmax_main([2.0, 0.0])[0], 1 / (1 + np.exp(-2.0))])


def partie2():
    q = np.array([1.0, 0.0]); K = np.array([[2.0, 0.0], [1.0, 1.0], [0.0, -1.0]]); V = np.array([10.0, 20.0, 30.0])
    sc = K @ q
    montrer("scores q . k_j", sc)
    montrer("scores réduits q . k_j / racine(2)", sc / np.sqrt(2))
    a = softmax_main(sc / np.sqrt(2))
    montrer("poids réduits", a)
    montrer("sortie réduite", a @ V)
    o = torch.nn.functional.scaled_dot_product_attention(torch.tensor(q).reshape(1, 1, 2), torch.tensor(K).reshape(1, 3, 2),
                                                         torch.tensor(V).reshape(1, 3, 1))
    montrer("bibliothèque : scaled_dot_product_attention", o.item())


def partie3():
    s = np.array([2.0, 1.0, 0.0])
    a = softmax_main(s)
    J = np.diag(a) - np.outer(a, a)                  # d alpha_i / d s_j = alpha_i (1{i = j} - alpha_j)
    for i in range(3):
        montrer(f"jacobienne, ligne {i + 1}", J[i])
    montrer("sommes des colonnes", J.sum(axis=0))
    Ja = torch.autograd.functional.jacobian(lambda x: torch.softmax(x, dim=0), torch.tensor(s)).numpy()
    print("contrôle indépendant : écart maximal inférieur à 1e-8 :", "oui" if np.max(np.abs(J - Ja)) < 1e-8 else "non")


def partie4():
    y, profil = serie_saison12()
    montrer("profil mensuel", profil, 2)
    montrer("y_1 à y_6", y[:6])
    X, Y, t = retards(y)
    val, te = (t > 200) & (t <= 250), t > 250
    montrer("naïf y_(t-1) : RMSE validation, test", [rmse(X[val, 0], Y[val]), rmse(X[te, 0], Y[te])])
    montrer("naïf saisonnier y_(t-12) : RMSE validation, test", [rmse(X[val, 11], Y[val]), rmse(X[te, 11], Y[te])])


def partie5():
    y, _ = serie_saison12()
    X, Y, t = retards(y)
    est, val, te = t <= 200, (t > 200) & (t <= 250), t > 250
    X, Y = torch.tensor(X), torch.tensor(Y)
    s = torch.zeros(24, requires_grad=True)          # 24 scores, un par retard : poids égaux au départ
    c = torch.zeros((), requires_grad=True)
    opt = torch.optim.SGD([s, c], lr=0.2)
    for k in range(1, 1001):
        opt.zero_grad()
        prev = c + X @ torch.softmax(s, dim=0)
        perte = torch.mean((prev[est] - Y[est]) ** 2)
        perte.backward()
        opt.step()
        if k in (1, 100, 250, 500, 1000):
            with torch.no_grad():
                p = (c + X @ torch.softmax(s, dim=0)).numpy()
            montrer(f"pas {k} : RMSE estimation, validation, test", [rmse(p[m], Y.numpy()[m]) for m in (est, val, te)])
    a = torch.softmax(s, dim=0).detach().numpy()
    o = np.argsort(-a)[:4]
    print("retards les plus pondérés :", " ".join(str(k + 1) for k in o))
    montrer("leurs poids", a[o])
    montrer("constante c", c.item())


def partie6():
    y, _ = serie_saison12()
    t = np.arange(1, 301)
    meilleur = None
    for h in (0.5, 1.0, 1.5, 2.0, 3.0):
        p = np.array([nadaraya_watson(y, i, h)[0] for i in range(200, 300)])
        r = [rmse(p[t[200:] <= 250], y[200:250]), rmse(p[t[200:] > 250], y[250:])]
        montrer(f"h = {f(h, 1)} : RMSE validation, test", r)
        if meilleur is None or r[0] < meilleur[1]:
            meilleur = (h, r[0])
    h = meilleur[0]
    p, a, lags = nadaraya_watson(y, 299, h)
    o = np.argsort(-a)[:5]
    print(f"h retenu par la validation : {f(h, 1)}")
    print("dernière prévision, retards les plus pondérés :", " ".join(str(k) for k in lags[o]))
    montrer("leurs poids", a[o])
    montrer("part des poids sur les multiples de 12", a[lags % 12 == 0].sum())
    montrer("prévision de y_300, valeur simulée", [p, y[299]])


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6]

if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, len(PARTIES) + 1)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
