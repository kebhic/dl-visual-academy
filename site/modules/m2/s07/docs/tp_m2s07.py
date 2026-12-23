# Module 2, séance 2.7 — Évaluer une prévision.
# TP en Python : NumPy, SciPy (loi de Student) et PyTorch (le petit MLP, parties 5 et 6) ;
# sorties identiques au programme R (R de base).
#
#     python tp_m2s07.py        exécute les six parties (environ une minute)
#     python tp_m2s07.py 4      exécute seulement la partie 4
#
# Données SIMULÉES, produites par le programme lui-même (générateur de Park et Miller) :
# la série ar1 de la séance 2.1, et des séries linéaires ou à seuil. Aucune valeur ne décrit une économie réelle.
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


def ar1_seance21():
    """Série ar1 de la séance 2.1 : y_1 = e_1, y_t = 0,7 y_{t-1} + e_t, 300 valeurs, graine 2101."""
    e = ParkMiller(2101).normales(300); y = np.empty(300); p = 0.0
    for t in range(300):
        p = 0.7 * p + e[t]; y[t] = p
    return y


def simuler(genre, n, graine):
    """'lin' : y_t = 0,7 y_{t-1} + e_t ; 'seuil' : y_t = 0,8 y_{t-1} si y_{t-1} <= 0, -0,8 y_{t-1} sinon, + e_t.
    50 valeurs de chauffe jetées."""
    e = ParkMiller(graine).normales(n + 50); y = np.empty(n + 50); p = 0.0
    for t in range(n + 50):
        p = (0.7 * p if genre == "lin" else (0.8 * p if p <= 0 else -0.8 * p)) + e[t]
        y[t] = p
    return y[50:]


# Fenêtres de p valeurs passées (lignes) et valeur suivante.
def fenetres(v, p):
    return np.array([v[t - p:t] for t in range(p, len(v))]), v[p:]


# AR(p) par moindres carrés : (constante, coefficients).
def mco(X, Y):
    return np.linalg.lstsq(np.column_stack([np.ones(len(X)), X]), Y, rcond=None)[0]


rmse = lambda e: float(np.sqrt(np.mean(np.asarray(e) ** 2)))
mae = lambda e: float(np.mean(np.abs(e)))


# Petit MLP p -> 8 (tanh) -> 1 entraîné par Adam (PyTorch), données centrées-réduites par Y.
def mlp(X, Y, H=8, etapes=500, pas=0.01, graine=2701):
    mu, sd = Y.mean(), Y.std(); p = X.shape[1]
    Xs, Ys = torch.tensor((X - mu) / sd), torch.tensor((Y - mu) / sd)
    g = ParkMiller(graine)
    W1 = torch.tensor(((2 * g.uniformes(p * H) - 1) / math.sqrt(p)).reshape(p, H), requires_grad=True)
    b1 = torch.tensor((2 * g.uniformes(H) - 1) / math.sqrt(p), requires_grad=True)
    w2 = torch.tensor((2 * g.uniformes(H) - 1) / math.sqrt(H), requires_grad=True)
    b2 = torch.tensor((2 * g.uniformes(1) - 1) / math.sqrt(H), requires_grad=True)
    opt = torch.optim.Adam([W1, b1, w2, b2], lr=pas)
    for _ in range(etapes):
        opt.zero_grad()
        perte = torch.mean((torch.tanh(Xs @ W1 + b1) @ w2 + b2 - Ys) ** 2)
        perte.backward(); opt.step()
    W1, b1, w2, b2 = (q.detach() for q in (W1, b1, w2, b2))
    return lambda Z: (torch.tanh(torch.tensor((Z - mu) / sd) @ W1 + b1) @ w2 + b2).numpy() * sd + mu


# Origine mobile, horizon 1 : à l'origine o (y_1..y_o connus), on prévoit y_{o+1} ;
# réestimation tous les 'tous' origines sur toutes les données connues.
def glissante(y, n_test, p=2, tous=10):
    n = len(y); E = {"naif": [], "ar": [], "mlp": []}
    for j, o in enumerate(range(n - n_test, n)):
        if j % tous == 0:
            X, Y = fenetres(y[:o], p); b = mco(X, Y); fm = mlp(X, Y)
        z = y[o - p:o]
        E["naif"].append(y[o] - y[o - 1]); E["ar"].append(y[o] - (b[0] + z @ b[1:])); E["mlp"].append(y[o] - fm(z[None, :])[0])
    return {k: np.array(v) for k, v in E.items()}


# Test de Diebold et Mariano (1995), correction de Harvey, Leybourne et Newbold (1997).
def diebold_mariano(e1, e2, h=1):
    d = np.asarray(e1) ** 2 - np.asarray(e2) ** 2; n = len(d); db = d.mean()
    gam = np.array([np.sum((d[k:] - db) * (d[:n - k] - db)) / n for k in range(h)])
    V = gam[0] + 2 * gam[1:].sum()
    dm = db / math.sqrt(V / n); hln = dm * math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return {"d": d, "dbar": db, "gamma": gam, "V": V, "DM": dm, "HLN": hln, "p": 2 * stats.t.sf(abs(hln), n - 1)}


# AR(1) réestimé à chaque origine o = 200..300-h, prévision itérée h fois ; naïf ; moyenne du passé.
def erreurs_horizon(y, h):
    ea, en, em = [], [], []
    for o in range(200, 300 - h + 1):
        X, Y = fenetres(y[:o], 1); b = mco(X, Y); z = y[o - 1]
        for _ in range(h):
            z = b[0] + b[1] * z
        ea.append(y[o + h - 1] - z); en.append(y[o + h - 1] - y[o - 1]); em.append(y[o + h - 1] - y[:o].mean())
    return np.array(ea), np.array(en), np.array(em)


def partie1():
    y = ar1_seance21()[:8]
    montrer("valeurs y_1 à y_8", y)
    en, em = [], []
    for o in range(4, 8):
        naif, moy = y[o - 1], y[:o].mean()
        montrer(f"origine {o} : naïf, moyenne, valeur réalisée y_{o + 1}", [naif, moy, y[o]])
        en.append(y[o] - naif); em.append(y[o] - moy)
    montrer("erreurs du naïf", en); montrer("erreurs de la moyenne", em)
    montrer("RMSE naïf, moyenne", [rmse(en), rmse(em)]); montrer("MAE naïf, moyenne", [mae(en), mae(em)])
    q = np.mean(np.abs(np.diff(y[:4])))
    montrer("échelle q (naïf dans l'échantillon, dates 1 à 4)", q)
    montrer("MASE naïf, moyenne", [mae(en) / q, mae(em) / q])


def partie2():
    y = ar1_seance21()
    montrer("AR(1) à l'origine 200 : constante, coefficient", mco(*fenetres(y[:200], 1)))
    montrer("AR(1) à l'origine 299 : constante, coefficient", mco(*fenetres(y[:299], 1)))
    g0 = 1 / (1 - 0.49)
    for h in (1, 3, 12):
        ea, en, em = erreurs_horizon(y, h)
        montrer(f"h = {h} ({len(ea)} prévisions) : RMSE AR, naïf, moyenne", [rmse(ea), rmse(en), rmse(em)])
        montrer(f"h = {h} : valeurs théoriques AR, naïf, moyenne",
                [math.sqrt(sum(0.49 ** j for j in range(h))), math.sqrt(2 * g0 * (1 - 0.7 ** h)), math.sqrt(g0)])
        if h == 1:
            q = np.mean(np.abs(np.diff(y[:200])))
            montrer("h = 1 : échelle q (dates 1 à 200), MASE AR, MASE naïf", [q, mae(ea) / q, mae(en) / q])


def partie3():
    y = ar1_seance21(); g0 = 1 / (1 - 0.49)
    # modèle des "dates voisines" : moyenne des deux dates connues les plus proches dans le temps
    voisins = lambda t, connus: y[sorted(connus, key=lambda s: (abs(s - t), s))[:2]].mean()
    perm = np.argsort(ParkMiller(5).uniformes(300)); e = np.empty(300); deux = []
    for te in np.array_split(perm, 5):
        tr = np.setdiff1d(np.arange(300), te); st = set(tr)
        for t in te:
            e[t] = y[t] - voisins(t, tr)
            if 0 < t < 299: deux.append((t - 1 in st) and (t + 1 in st))
    eg = [y[t] - voisins(t, np.arange(t)) for t in range(200, 300)]
    montrer("dates voisines, validation aléatoire en 5 blocs : RMSE", rmse(e))
    montrer("dates voisines, validation glissante (201 à 300) : RMSE", rmse(eg))
    montrer("théorie : deux voisins de part et d'autre, deux voisins passés", [math.sqrt(g0 * (1.5 + 0.245 - 1.4)), math.sqrt(g0 * (1.5 - 0.35 - 0.49))])
    montrer("part des dates dont les deux voisins sont dans l'estimation", np.mean(deux))
    X, Y = fenetres(y, 1); perm = np.argsort(ParkMiller(5).uniformes(len(Y))); e = np.empty(len(Y))
    for te in np.array_split(perm, 5):
        tr = np.setdiff1d(np.arange(len(Y)), te); b = mco(X[tr], Y[tr]); e[te] = Y[te] - (b[0] + b[1] * X[te, 0])
    montrer("AR(1), validation aléatoire / glissante : RMSE", [rmse(e), rmse(erreurs_horizon(y, 1)[0])])


def partie4():
    y = ar1_seance21()
    ea, en, _ = erreurs_horizon(y, 1)
    R = diebold_mariano(ea[:6], en[:6])
    montrer("exemple, 6 origines : écarts d_t = e_AR^2 - e_naïf^2", R["d"])
    montrer("exemple : moyenne, variance, DM, DM corrigé, p", [R["dbar"], R["V"], R["DM"], R["HLN"], R["p"]])
    R = diebold_mariano(ea, en)
    montrer("AR contre naïf, h = 1 (100 erreurs) : DM corrigé, p", [R["HLN"], R["p"]])
    ea, en, _ = erreurs_horizon(y, 3)
    R = diebold_mariano(ea, en, 3)
    montrer("h = 3 : autocovariances d'ordre 0, 1, 2", R["gamma"])
    montrer("h = 3 : DM corrigé, p", [R["HLN"], R["p"]])
    R = diebold_mariano(ea, en, 1)
    montrer("h = 3 en oubliant les autocovariances : DM corrigé, p", [R["HLN"], R["p"]])


def partie5():
    y = simuler("seuil", 1000, 2701)
    print("série à seuil simulée, 1000 valeurs, graine 2701 ; 200 prévisions, réestimation tous les 10 origines")
    X, Y = fenetres(y[:800], 2)
    montrer("contrôle : MLP estimé sur 1 à 800, prévision de y_801", mlp(X, Y)(y[798:800][None, :]))
    E = glissante(y, 200)
    montrer("RMSE naïf, AR(2), MLP", [rmse(E["naif"]), rmse(E["ar"]), rmse(E["mlp"])])
    print("paramètres AR(2), MLP :", 3, 2 * 8 + 8 + 8 + 1)
    R = diebold_mariano(E["mlp"], E["ar"])
    montrer("MLP contre AR : DM corrigé, p", [R["HLN"], R["p"]])


def partie6():
    print("série linéaire simulée, 120 valeurs, 20 répétitions (graines 2701 à 2720), 40 prévisions chacune")
    L = []
    for r in range(1, 21):
        E = glissante(simuler("lin", 120, 2700 + r), 40); R = diebold_mariano(E["mlp"], E["ar"])
        L.append([rmse(E["naif"]), rmse(E["ar"]), rmse(E["mlp"]), R["HLN"], R["p"]])
    L = np.array(L)
    print("l'AR bat le MLP :", int(np.sum(L[:, 1] < L[:, 2])), "fois sur 20")
    montrer("RMSE médianes naïf, AR(2), MLP", np.median(L[:, :3], axis=0))
    print("DM à 5 % : AR meilleur", int(np.sum((L[:, 4] < 0.05) & (L[:, 3] > 0))), "fois ; MLP meilleur", int(np.sum((L[:, 4] < 0.05) & (L[:, 3] < 0))), "fois")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, len(PARTIES) + 1)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
