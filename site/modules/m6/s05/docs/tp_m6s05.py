# ============================================================================================
#  Module 6, séance 6.5 — Accorder ou refuser un crédit
#  Prévoir une probabilité, la vérifier, choisir un seuil selon le coût des erreurs ; puis demander : est-ce équitable ?
#  Partie 1 : nombres inventés ; 2 à 5 : données RÉELLES (4 454 crédits, remboursés ou non) ; 6 : données RÉELLES (Boston, 1990) ; 7 : SIMULATION
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m6s05.py        toutes les parties (moins d'une minute) ;   python tp_m6s05.py 3    une seule partie
# ============================================================================================
import csv
import math
import sys
import numpy as np


def f(v, k=2):
    v = 0.0 if abs(v) < 0.5 * 10.0**-k else v
    return f"{v:.{k}f}"


# Générateur de Park et Miller : x <- 16807 x mod (2^31 - 1) ; dix valeurs jetées. Uniformes, puis normales (Box et Muller).
def uniformes(graine, n):
    x, u = graine, np.empty(n + 10)
    for i in range(n + 10):
        x = x * 16807 % 2147483647
        u[i] = x / 2147483647
    return u[10:]


def normales(graine, n):
    u = uniformes(graine, 2 * n).reshape(n, 2)
    return np.sqrt(-2 * np.log(u[:, 0])) * np.cos(2 * np.pi * u[:, 1])


# Les crédits. Une valeur absente devient la médiane ; pour le revenu, une colonne dit qu'il manquait. Avoirs et dettes : en logarithme.
def lire(nom):
    with open(nom, encoding="utf-8") as h:
        return list(csv.DictReader(h))


C = lire("credit.csv")
y = np.array([float(l["status"] == "bad") for l in C])


def nombre(k):
    v = np.array([float("nan" if l[k] == "NA" else l[k]) for l in C])
    s = np.sort(v[~np.isnan(v)])
    return np.where(np.isnan(v), s[(len(s) - 1) // 2], v)


def oui(k, v):
    return np.array([float(l[k] == v) for l in C])


X = np.column_stack([nombre("seniority"), nombre("time"), nombre("age"), nombre("expenses"), nombre("income"), oui("income", "NA"), np.log(1 + nombre("assets")), np.log(1 + nombre("debt")),
                     nombre("amount"), nombre("amount") / nombre("price"), oui("records", "yes"), oui("job", "fixed"), oui("job", "partime"), oui("home", "owner"), oui("marital", "married")])
HASARD = np.argsort(uniformes(6500, len(y)))
AJU, VAL, APP, TEST = HASARD[:2400], HASARD[2400:3200], HASARD[:3200], HASARD[3200:]


def expit(z):
    return 1 / (1 + np.exp(-z))


# Un arbre : à chaque niveau, chaque groupe cherche la question « variable <= seuil ? » qui réduit le plus la somme des carrés.
# X : entiers ; w : poids ; prof : profondeur ; feuille : effectif minimal.
def arbre(X, t, w, prof, feuille):
    bas = X.min(0)
    taille = X.max(0) - bas + 1
    variable, seuil, valeur = np.full(2**(prof + 1), -1), np.zeros(2**(prof + 1), int), np.zeros(2**(prof + 1))
    noeud, wt = np.ones(len(t), int), w * t
    for d in range(prof + 1):
        a = 2**d
        i = np.where(noeud >= a)[0]
        k = noeud[i] - a
        N, S = np.bincount(k, w[i], a), np.bincount(k, wt[i], a)
        valeur[a:2 * a] = np.where(N > 0, S / np.maximum(N, 1), 0)
        if d == prof:
            break
        meilleur, v, c = np.full(a, 1e-9), np.full(a, -1), np.zeros(a, int)
        for j in np.where(taille > 1)[0]:
            cle, b = k * taille[j] + X[i, j] - bas[j], (a, taille[j])
            nl = np.cumsum(np.bincount(cle, w[i], a * taille[j]).reshape(b), 1)[:, :-1]
            sl = np.cumsum(np.bincount(cle, wt[i], a * taille[j]).reshape(b), 1)[:, :-1]
            nr, sr = N[:, None] - nl, S[:, None] - sl
            gain = sl**2 / np.maximum(nl, 1) + sr**2 / np.maximum(nr, 1) - (S**2 / np.maximum(N, 1))[:, None]
            gain = np.where((nl >= feuille) & (nr >= feuille), gain, -1)
            e = gain.max(1)
            q = e > meilleur + 1e-9
            meilleur[q], v[q], c[q] = e[q], j, np.argmax(gain >= e[:, None] - 1e-9, 1)[q] + bas[j]
        variable[a:2 * a], seuil[a:2 * a] = v, c
        coupe = v[k] >= 0
        z = i[coupe]
        n = noeud[z]
        noeud[i[~coupe]], noeud[z] = 0, 2 * n + (X[z, variable[n]] > seuil[n])
    return variable, seuil, valeur, prof


def suivre(A, X):
    variable, seuil, valeur, prof = A
    n = np.ones(len(X), int)
    for _ in range(prof):
        z = np.where(variable[n] >= 0)[0]
        n[z] = 2 * n[z] + (X[z, variable[n[z]]] > seuil[n[z]])
    return valeur[n]


# Le logit, par la méthode de Newton. Il rend les probabilités pour P ; coef = True : les coefficients et leurs erreurs types.
def logit(X, y, P=None, coef=False):
    m, s = X.mean(0), X.std(0)
    Z, b = np.column_stack([np.ones(len(X)), (X - m) / s]), np.zeros(X.shape[1] + 1)
    for _ in range(25):
        p = expit(Z @ b)
        A = Z.T @ (Z * (p * (1 - p))[:, None])
        b = b + np.linalg.solve(A, Z.T @ (y - p))
    if coef:
        return b[1:] / s, np.sqrt(np.diag(np.linalg.inv(A)))[1:] / s
    return expit(np.column_stack([np.ones(len(P)), (P - m) / s]) @ b)


# Le boosting d'une probabilité : 100 arbres de profondeur 2. Chaque variable est d'abord coupée en 32 classes au plus.
# Les restes sont y - p ; les poids p (1 - p) donnent, dans chaque feuille, un pas de Newton.
def boosting(X, y, P, B=100, prof=2, pas=0.1, feuille=5):
    n, c = len(y), []
    for j in range(X.shape[1]):
        c.append(np.unique(np.sort(X[:, j])[n * np.arange(1, 32) // 32]))
    classes = lambda A: np.column_stack([np.searchsorted(c[j], A[:, j]) for j in range(A.shape[1])])
    X, P, b = classes(X), classes(P), math.log(y.mean() / (1 - y.mean()))
    F, G = np.full(n, b), np.full(len(P), b)
    for _ in range(B):
        p = expit(F)
        w = p * (1 - p)
        A = arbre(X, (y - p) / w, w, prof, feuille)
        F, G = F + pas * suivre(A, X), G + pas * suivre(A, P)
    return expit(G)


# Le réseau : quatre neurones tanh, une sortie logistique, pénalité, Adam ; moyenne de trois départs.
def reseau(X, y, P, h=4, lam=10, graine=6501, tours=300, pas=0.02):
    n, d = X.shape
    m, s, z = X.mean(0), X.std(0), 0.3 * normales(graine, (d + 1) * h)
    R = (X - m) / s
    p = {"W": z[:d * h].reshape(h, d).T, "a": np.zeros((1, h)), "v": z[d * h:, None], "b": np.zeros((1, 1))}
    u, r = ({w: np.zeros_like(p[w]) for w in p} for _ in range(2))
    for k in range(1, tours + 1):
        H = np.tanh(R @ p["W"] + p["a"])
        q = (expit(H @ p["v"] + p["b"]) - y[:, None]) / n
        g = (1 - H**2) * (q @ p["v"].T)
        G = {"W": R.T @ g, "a": g.sum(0, keepdims=True), "v": H.T @ q, "b": q.sum(0, keepdims=True)}
        for w in p:
            c = G[w] + lam / n * p[w]
            u[w], r[w] = 0.9 * u[w] + 0.1 * c, 0.999 * r[w] + 0.001 * c**2
            p[w] = p[w] - pas * (u[w] / (1 - 0.9**k)) / (np.sqrt(r[w] / (1 - 0.999**k)) + 1e-8)
    return expit((np.tanh((P - m) / s @ p["W"] + p["a"]) @ p["v"] + p["b"])[:, 0])


def modeles(i, j):
    return {"logit": logit(X[i], y[i], X[j]), "boosting": boosting(X[i], y[i], X[j]), "réseau": sum(reseau(X[i], y[i], X[j], graine=g) for g in (6501, 6502, 6503)) / 3}


# Trois mesures : la perte logarithmique, l'AUC (part des couples bien rangés) et le coût moyen (5 par mauvais payeur accepté, 1 par bon refusé).
def perte(y, p):
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def auc(y, p):
    b, m = np.sort(p[y == 0]), p[y == 1]
    return np.mean(np.searchsorted(b, m) + np.searchsorted(b, m, side="right")) / 2 / len(b)


def cout(y, p, seuil, c=5):
    return np.mean(c * ((p <= seuil) & (y == 1)) + ((p > seuil) & (y == 0)))


# Boston : demandes de prêt immobilier. d = 1 : la banque a REFUSÉ. Mensualité / revenu : borné à 1.
M = lire("boston.csv")
b_ = lambda k: np.array([float(l[k] == "yes") for l in M])
v_ = lambda k: np.array([float(l[k]) for l in M])
refus, noir, part = b_("deny"), b_("afam"), v_("lvrat")
DOSSIER = np.column_stack([np.minimum(v_("pirat"), 1), np.minimum(v_("hirat"), 1), (part >= 0.8) & (part <= 0.95), part > 0.95, v_("chist"), v_("mhist"), b_("phist"), b_("insurance"),
                           b_("selfemp"), b_("single"), b_("hschool"), v_("unemp"), b_("condomin")]).astype(float)


def les_plus_risques(p, k):
    return p >= np.sort(p)[-k]


def partie1():
    p, t = np.array([0.05, 0.1, 0.2, 0.4, 0.6, 0.8]), np.array([0, 0, 0, 1, 0, 1.0])
    print(f"seuil 5 contre 1 : 1 / (1 + 5) = {f(1 / 6, 3)}")
    print(f"six clients : coût total au seuil 0.5 : {f(6 * cout(t, p, 0.5), 0)} ; au seuil 1/6 : {f(6 * cout(t, p, 1 / 6), 0)} ; AUC {f(auc(t, p), 3)}")
    for g, n in (("A", (80, 20)), ("B", (40, 60))):
        d = 0.2 * n[0], 0.6 * n[1]
        print(f"groupe {g} : {f(sum(d), 0)} défauts sur 100 ; bons payeurs refusés : {f(n[1] - d[1], 0)} sur {f(100 - sum(d), 0)}, soit {f(100 * (n[1] - d[1]) / (100 - sum(d)), 1)} %")


def partie2():
    print(f"{len(y)} crédits, {f(100 * y.mean(), 1)} % non remboursés ; ajustement {len(AJU)}, validation {len(VAL)}, test {len(TEST)}")
    for nom, a, b in (("dossier d'impayé connu", X[:, 10] == 1, X[:, 10] == 0), ("emploi fixe", X[:, 11] == 1, X[:, 11] == 0), ("moins de 2 ans dans l'emploi", X[:, 0] < 2, X[:, 0] >= 2)):
        print(f"{nom} : {f(100 * y[a].mean(), 1)} % de défauts, contre {f(100 * y[b].mean(), 1)} %")
    for n, p in modeles(AJU, VAL).items():
        print(f"validation, {n} : perte {f(perte(y[VAL], p), 4)} ; AUC {f(auc(y[VAL], p), 3)}")
    print(f"validation, même probabilité pour tous : perte {f(perte(y[VAL], np.full(len(VAL), y[AJU].mean())), 4)} ; AUC 0.500")


def partie3():
    p, t = modeles(AJU, VAL)["logit"], y[VAL]
    print("validation, logit, coût moyen par client selon le seuil : " + " ; ".join(f"{f(s)} {f(cout(t, p, s), 3)}" for s in (0.05, 0.1, 1 / 6, 0.25, 0.35, 0.5, 0.7)))
    s = np.arange(1, 100) / 100
    c = [cout(t, p, a) for a in s]
    print(f"meilleur seuil observé : {f(s[np.argmin(c)])}, coût {f(min(c), 3)}")


def partie4():
    P, t = modeles(APP, TEST), y[TEST]
    print(f"test : tout accepter {f(5 * t.mean(), 3)} ; tout refuser {f(1 - t.mean(), 3)}")
    for n, p in P.items():
        r = p > 1 / 6
        print(f"{n} : perte {f(perte(t, p), 4)} ; AUC {f(auc(t, p), 3)} ; coût au seuil 0.5 {f(cout(t, p, 0.5), 3)} ; au seuil 1/6 {f(cout(t, p, 1 / 6), 3)} ; refusés {f(100 * r.mean(), 1)} % ; mauvais payeurs arrêtés {f(100 * r[t == 1].mean(), 1)} % ; bons payeurs refusés {f(100 * r[t == 0].mean(), 1)} %")
    p = P["logit"]
    c = np.minimum((5 * p).astype(int), 4)
    print("calibration du logit (annoncé -> observé, %) : " + " ; ".join(f"{f(100 * p[c == k].mean(), 1)} -> {f(100 * t[c == k].mean(), 1)} ({np.sum(c == k)})" for k in range(5)))


def partie5():
    P, t, a = modeles(APP, TEST), y[TEST], X[TEST, 2]
    for n in ("logit", "boosting"):
        for nom, c in (("moins de 30 ans", a < 30), ("30 ans et plus", a >= 30)):
            p, u = P[n][c], t[c]
            r = p > 1 / 6
            print(f"{n}, {nom} ({len(u)}) : défauts {f(100 * u.mean(), 1)} %, annoncés {f(100 * p.mean(), 1)} % ; bons payeurs refusés {f(100 * r[u == 0].mean(), 1)} % ; mauvais payeurs arrêtés {f(100 * r[u == 1].mean(), 1)} %")


def partie6():
    print(f"Boston : {len(refus)} demandes, {f(refus.sum(), 0)} refus ; noirs {f(100 * refus[noir == 1].mean(), 1)} %, blancs {f(100 * refus[noir == 0].mean(), 1)} %")
    A = np.column_stack([DOSSIER, noir])
    for nom, Z in (("noir seul", noir[:, None]), ("noir et dossier", A)):
        b, s = logit(Z, refus, coef=True)
        U, V = Z.copy(), Z.copy()
        U[:, -1], V[:, -1] = 1, 0
        u, v = logit(Z, refus, U).mean(), logit(Z, refus, V).mean()
        print(f"{nom} : coefficient {f(b[-1])} (z = {f(b[-1] / s[-1])}), cote multipliée par {f(math.exp(b[-1]))} ; à dossier égal {f(100 * u, 1)} % contre {f(100 * v, 1)} %")
    for nom, Z in (("avec la variable", A), ("sans la variable", DOSSIER)):
        r = les_plus_risques(logit(Z, refus, Z), 285)
        print(f"285 refus décidés par le modèle, {nom} : noirs {f(100 * r[noir == 1].mean(), 1)} %, blancs {f(100 * r[noir == 0].mean(), 1)} % ; accord avec la banque {f(100 * np.mean(r == refus), 1)} %")


# Un monde simulé : le risque est le même dans les deux groupes, mais la banque a refusé plus souvent le groupe B. Le quartier annonce le groupe à 85 %.
def partie7():
    n = 20000
    u, r = uniformes(6570, 4 * n).reshape(4, n), normales(6571, n)  # un seul long tirage, coupé en quatre
    B = (u[0] < 0.3) * 1.0
    quartier = np.where(u[1] < 0.85, B, 1 - B)
    defaut, banque = (u[2] < expit(r - 2)) * 1.0, (u[3] < expit(2 * r - 2 + 1.5 * B)) * 1.0
    print(f"défauts : B {f(100 * defaut[B == 1].mean(), 1)} %, A {f(100 * defaut[B == 0].mean(), 1)} % ; refus de la banque : B {f(100 * banque[B == 1].mean(), 1)} %, A {f(100 * banque[B == 0].mean(), 1)} %")
    a, t = slice(0, n // 2), slice(n // 2, n)
    for nom, Z, but in (("décisions passées, avec le groupe", [r, quartier, B], banque), ("décisions passées, sans le groupe", [r, quartier], banque), ("décisions passées, ni groupe ni quartier", [r], banque), ("remboursements, sans le groupe", [r, quartier], defaut)):
        Z = np.column_stack(Z)
        x = les_plus_risques(logit(Z[a], but[a], Z[t]), 2000)
        print(f"appris sur : {nom} : refus B {f(100 * x[B[t] == 1].mean(), 1)} %, A {f(100 * x[B[t] == 0].mean(), 1)} %")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
