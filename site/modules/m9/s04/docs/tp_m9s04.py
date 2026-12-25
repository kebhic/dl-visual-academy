# ============================================================================================
#  Module 9, séance 9.4 — Du bruit aux données
#  La diffusion : ajouter du bruit pas à pas, apprendre à le retirer, puis créer des salariés qui n'existent pas
#  Partie 1 : nombres inventés ; 2 à 7 : données RÉELLES (enquête CPS 1988, États-Unis) et salariés FABRIQUÉS par le réseau
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m9s04.py        toutes les parties (une demi-minute) ;   python tp_m9s04.py 3    une seule partie
# ============================================================================================
import csv
import sys
import numpy as np


def f(v, k=2):
    v = 0.0 if abs(v) < 0.5 * 10.0**-k else v
    return f"{v:.{k}f}"


def ligne(v, k=2):
    return " ".join(f(a, k) for a in v)


# Générateur de Park et Miller, puis nombres « normaux » par Box et Muller (deux nombres par paire).
def uniformes(graine, n):
    x, u = graine, [0.0] * (n + 10)
    for i in range(n + 10):
        x = x * 16807 % 2147483647
        u[i] = x / 2147483647
    return np.array(u[10:])


def normales(u):
    r, a = np.sqrt(-2 * np.log(u[0::2])), 2 * np.pi * u[1::2]
    return np.column_stack([r * np.cos(a), r * np.sin(a)]).ravel()


# Les données : 28 155 hommes ; logarithme du salaire par semaine, années d'études, années d'expérience.
with open("cps1988.csv", encoding="utf-8") as h:
    TOUS = np.array([[np.log(float(l["wage"])), float(l["education"]), float(l["experience"])] for l in csv.DictReader(h)])
ORDRE = np.argsort(uniformes(940001, len(TOUS)))
APP, TEST = TOUS[ORDRE[:20000]], TOUS[ORDRE[20000:]]  # 20 000 pour apprendre, 8 155 mis de côté
MOY, ECT = APP.mean(0), np.sqrt(((APP - APP.mean(0))**2).mean(0))
Z = (APP - MOY) / ECT  # chaque variable réduite : moyenne 0, écart type 1


# Le bruit : b[k] est la part de bruit ajoutée au pas k ; reste[k] est la part du signal qui survit après k pas.
def calendrier(pas=50):
    b = np.linspace(0.001, 12.5 / pas, pas)
    return b, np.cumprod(1 - b)


# Le réseau : il reçoit une personne bruitée et le numéro du pas ; il devine le bruit. Deux couches de 48 neurones.
def entree(x, k, pas):
    u = (k + 1) / pas * np.ones(len(x))
    return np.column_stack([x, u, np.sin(np.pi * u), np.cos(np.pi * u), np.ones(len(x))])


def avant(e, W):
    h1 = np.column_stack([np.tanh(e @ W[0]), np.ones(len(e))])
    h2 = np.column_stack([np.tanh(h1 @ W[1]), np.ones(len(e))])
    return h1, h2, h2 @ W[2]


# Apprendre : tirer 256 personnes, un pas et un bruit pour chacune ; mélanger ; corriger les poids (Adam, pas décroissant).
def entrainer(graine, tours=4000, pas=50, H=48, lot=256):
    b, reste = calendrier(pas)
    w = normales(uniformes(graine, 7 * H + (H + 1) * H + H))
    W = [w[:7 * H].reshape(7, H) / np.sqrt(7), w[7 * H:7 * H + (H + 1) * H].reshape(H + 1, H) / np.sqrt(H + 1), np.zeros((H + 1, 3))]
    m, v = [0 * a for a in W], [0 * a for a in W]
    U = uniformes(graine + 500000, 5 * lot * tours).reshape(tours, 5 * lot)
    for i in range(tours):
        qui, k = np.floor(len(Z) * U[i, :lot]).astype(int), np.floor(pas * U[i, lot:2 * lot]).astype(int)
        bruit, r = normales(U[i, 2 * lot:]).reshape(lot, 3), reste[k][:, None]
        e = entree(np.sqrt(r) * Z[qui] + np.sqrt(1 - r) * bruit, k, pas)
        h1, h2, sortie = avant(e, W)
        d3 = 2 * (sortie - bruit) / (3 * lot)
        d2 = (d3 @ W[2][:H].T) * (1 - h2[:, :H]**2)
        d1 = (d2 @ W[1][:H].T) * (1 - h1[:, :H]**2)
        for j, g in enumerate((e.T @ d1, h1.T @ d2, h2.T @ d3)):
            m[j], v[j] = 0.9 * m[j] + 0.1 * g, 0.999 * v[j] + 0.001 * g * g
            W[j] = W[j] - 0.01 * (1 - i / tours) * (m[j] / (1 - 0.9**(i + 1))) / (np.sqrt(v[j] / (1 - 0.999**(i + 1))) + 1e-8)
    return W


# Créer : partir du bruit pur, et retirer un peu du bruit deviné, pas après pas ; « secousse » : le bruit remis à chaque pas (0 aucun, 1 petit, 2 grand).
def creer(devine, n, graine, pas=50, secousse=1):
    b, reste = calendrier(pas)
    B = normales(uniformes(graine, 3 * n * pas + 3 * n * pas % 2))[:3 * n * pas].reshape(pas, n, 3)
    x = B[pas - 1]
    for k in range(pas - 1, -1, -1):
        x = (x - b[k] / np.sqrt(1 - reste[k]) * devine(x, k)) / np.sqrt(1 - b[k])
        if k > 0:
            taille = (0, np.sqrt(b[k] * (1 - reste[k - 1]) / (1 - reste[k])), np.sqrt(b[k]))[secousse]
            x = x + taille * B[k - 1]
    return x


MEMOIRE = {}


# Un réseau entraîné, puis 8 156 salariés fabriqués (gardés en mémoire pour les parties suivantes).
def fabriquer(graine, tours=4000, pas=50, secousse=1):
    cle = (graine, tours, pas)
    if cle not in MEMOIRE:
        MEMOIRE[cle] = entrainer(graine, tours, pas)
    W = MEMOIRE[cle]
    return MOY + ECT * creer(lambda x, k: avant(entree(x, k, pas), W)[2], 8156, graine + 900000, pas, secousse)


# L'équation de Mincer : log du salaire = a + b études + c expérience + d expérience au carré (divisée par 100).
def mincer(D):
    X = np.column_stack([np.ones(len(D)), D[:, 1], D[:, 2], D[:, 2]**2 / 100])
    A = np.linalg.inv(X.T @ X)
    c = A @ (X.T @ D[:, 0])
    s2 = np.sum((D[:, 0] - X @ c)**2) / (len(D) - 4)
    return c[1:], np.sqrt(s2 * np.diag(A))[1:]


# La loi normale à trois variables : mêmes moyennes, mêmes écarts types, mêmes liens que les vrais salariés.
def loi_normale(n, graine):
    L = np.linalg.cholesky(Z.T @ Z / len(Z))
    return MOY + ECT * (normales(uniformes(graine, 3 * n)).reshape(n, 3) @ L.T)


GRAINES = (941003, 1377001, 2718281)


def partie1():
    r = 0.64
    x = np.sqrt(r) * 2 + np.sqrt(1 - r) * 0.5
    print(f"bruiter : 0.8 x 2 + 0.6 x 0.5 = {f(x)}")
    print(f"débruiter, bruit deviné 0.5 : {f((x - 0.6 * 0.5) / 0.8)} ; bruit deviné 0.2 : {f((x - 0.6 * 0.2) / 0.8, 3)}")
    print(f"un pas en arrière, avec b = 0.2 et un bruit deviné de 0.5 : {f((x - 0.2 / 0.6 * 0.5) / np.sqrt(0.8), 3)}")
    p = np.exp(-(0.5 - 0.8 * np.array([1, -1]))**2 / (2 * 0.36))
    print(f"deux personnes, 1 et -1 ; on voit 0.5 : poids {ligne(p, 3)} ; chances {ligne(p / p.sum(), 3)} ; original deviné {f((p[0] - p[1]) / p.sum(), 3)}")


# Que reste-t-il des données après k pas de bruit ?
def partie2():
    _, reste = calendrier()
    B = normales(uniformes(940217, 60000)).reshape(-1, 3)
    for k in (0, 5, 10, 20, 30, 50):
        r = 1.0 if k == 0 else reste[k - 1]
        c = np.corrcoef((np.sqrt(r) * Z + np.sqrt(1 - r) * B).T)
        print(f"après {k} pas : part du signal {f(100 * r, 1)} % ; lien salaire-études {f(c[0, 1])}, études-expérience {f(c[1, 2])}")


# Le débruiteur parfait, sans réseau : l'original deviné est la moyenne des vraies personnes, pondérée par leur ressemblance.
def partie3():
    Y = Z[:300]
    _, reste = calendrier()

    def parfait(x, k):
        d = ((x[:, None, :] - np.sqrt(reste[k]) * Y[None, :, :])**2).sum(2)
        p = np.exp(-(d - d.min(1, keepdims=True)) / (2 * (1 - reste[k])))
        return (x - np.sqrt(reste[k]) * (p @ Y) / p.sum(1, keepdims=True)) / np.sqrt(1 - reste[k])

    x = creer(parfait, 300, 940331)
    d = np.sqrt(((x[:, None, :] - Y[None, :, :])**2).sum(2))
    t = np.sqrt((((TEST[:300] - MOY) / ECT)[:, None, :] - Y[None, :, :])**2 @ np.ones(3))
    print(f"300 personnes apprises, 300 créées ; à moins de 0.05 d'une vraie personne : {f(100 * np.mean(d.min(1) < 0.05), 0)} % ; distance médiane {f(np.median(d.min(1)), 3)}")
    print(f"300 vraies personnes jamais vues : {f(100 * np.mean(t.min(1) < 0.05), 0)} % ; distance médiane {f(np.median(t.min(1)), 3)}")
    print(f"vraies personnes recopiées au moins une fois : {len(np.unique(d.argmin(1)))} sur 300")


# L'erreur du réseau sur le bruit, mesurée sur les 8 155 hommes jamais vus (1 = ne rien deviner).
def partie4():
    b, reste = calendrier()
    fabriquer(GRAINES[0])
    W = MEMOIRE[(GRAINES[0], 4000, 50)]
    X, B = (TEST - MOY) / ECT, normales(uniformes(940441, 3 * 8156)).reshape(-1, 3)[:8155]
    C = Z.T @ Z / len(Z)
    e, l = np.zeros(50), np.zeros(50)
    for k in range(50):
        r = reste[k]
        x = np.sqrt(r) * X + np.sqrt(1 - r) * B
        e[k] = np.mean((avant(entree(x, k, 50), W)[2] - B)**2)
        l[k] = np.mean((np.sqrt(1 - r) * x @ np.linalg.inv(r * C + (1 - r) * np.eye(3)) - B)**2)
    print(f"{sum(w.size for w in W)} poids, 4000 tours de 256 personnes")
    print(f"erreur moyenne : ne rien deviner {f(np.mean(B**2), 3)} ; meilleure règle droite {f(l.mean(), 3)} ; réseau {f(e.mean(), 3)}")
    for q in (1, 5, 10, 20, 50):
        print(f"pas {q} : règle droite {f(l[q - 1], 3)} ; réseau {f(e[q - 1], 3)}")


def decrire(nom, D):
    q = np.sort(D[:, 0])[[int(p * len(D)) for p in (0.1, 0.5, 0.9)]]
    c = np.corrcoef(D.T)
    e = np.floor(D[:, 1] + 0.5)
    print(f"{nom} : salaire {ligne(np.exp(q), 0)} ; 12 ans d'études {f(100 * np.mean(e == 12), 1)} %, 16 ans {f(100 * np.mean(e == 16), 1)} % ; expérience moyenne {f(D[:, 2].mean(), 1)}, sous -1 : {f(100 * np.mean(D[:, 2] < -1), 1)} % ; liens {ligne([c[0, 1], c[0, 2], c[1, 2]])}")


def partie5():
    print("salaire par semaine : un sur dix en dessous, médiane, un sur dix au-dessus ; liens salaire-études, salaire-expérience, études-expérience")
    decrire("vrais salariés, jamais vus", TEST)
    decrire("loi normale", loi_normale(8156, 940551))
    decrire("diffusion", fabriquer(GRAINES[0]))


def partie6():
    print("études, expérience, expérience au carré / 100 (erreurs types)")
    for nom, D in (("vrais salariés, jamais vus", TEST), ("loi normale", loi_normale(8156, 940551)), ("diffusion", fabriquer(GRAINES[0]))):
        c, s = mincer(D)
        print(f"{nom} : {ligne(c, 3)} ({ligne(s, 3)}) ; salaire le plus haut à {f(-50 * c[1] / c[2], 0) if c[2] < -0.01 else '—'} ans d'expérience")


# Trois entraînements : seul le hasard du départ et des tirages change.
def partie7():
    R = np.array([mincer(fabriquer(g))[0] for g in GRAINES])
    for i, c in enumerate(R):
        print(f"entraînement {i + 1} : {ligne(c, 3)}")
    print(f"moyenne : {ligne(R.mean(0), 3)} ; vrais salariés : {ligne(mincer(TEST)[0], 3)}")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
