# ============================================================================================
#  Module 10, séance 10.1 — Trop beau pour être vrai
#  Une information de l'examen, ou du futur, s'est glissée dans l'apprentissage : la provoquer, la mesurer, la trouver
#  Partie 1 : nombres inventés ; 2 et 7 : tirages au HASARD ; 3 et 6 : crédits RÉELS ; 4 et 5 : prix RÉELS d'Alger, 2002-2026
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m10s01.py        toutes les parties (quelques secondes) ;   python tp_m10s01.py 3    une seule partie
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


# Les crédits de la séance 6.5 : 3 200 dossiers pour apprendre, 1 254 pour l'examen ; quinze variables.
def credits():
    with open("credit.csv", encoding="utf-8") as h:
        C = list(csv.DictReader(h))

    def nombre(k):
        v = np.array([float("nan" if l[k] == "NA" else l[k]) for l in C])
        s = np.sort(v[~np.isnan(v)])
        return np.where(np.isnan(v), s[(len(s) - 1) // 2], v)

    def oui(k, w):
        return np.array([float(l[k] == w) for l in C])

    X = np.column_stack([nombre("seniority"), nombre("time"), nombre("age"), nombre("expenses"), nombre("income"), oui("income", "NA"), np.log(1 + nombre("assets")), np.log(1 + nombre("debt")),
                         nombre("amount"), nombre("amount") / nombre("price"), oui("records", "yes"), oui("job", "fixed"), oui("job", "partime"), oui("home", "owner"), oui("marital", "married")])
    o = np.argsort(uniformes(6500, len(C)))
    A, B, y = X[o[:3200]], X[o[3200:]], oui("status", "bad")[o] > 0
    return A, B, y[:3200], y[3200:]


# Réduire : moyenne 0 et écart type 1, mesurés sur A.
def reduire(A, B):
    m, s = A.mean(0), np.sqrt(((A - A.mean(0))**2).mean(0))
    return (B - m) / s


# Le logit ; « prudence » : une pénalité qui empêche les coefficients de grandir (séance 2.4). Presque nulle par défaut.
def logit(X, y, prudence=0.01):
    G, w = np.column_stack([np.ones(len(X)), X]), np.zeros(X.shape[1] + 1)
    K = np.diag(np.r_[1e-6, np.full(X.shape[1], prudence)])
    for _ in range(40):
        p = 1 / (1 + np.exp(-G @ w))
        w = w + np.linalg.solve((G * (p * (1 - p))[:, None]).T @ G + K, G.T @ (y - p) - K @ w)
    return w


def chance(w, X):
    return 1 / (1 + np.exp(-(w[0] + X @ w[1:])))


# L'aire (séance 9.2) : un mauvais payeur a-t-il un score plus haut qu'un bon ?
def aire(s, y):
    a, b = s[y], np.sort(s[~y])
    return np.mean(np.searchsorted(b, a, side="left") + np.searchsorted(b, a, side="right")) / (2 * len(b))


# Les voisins : la réponse moyenne des k cas appris les plus proches.
def distances(A, B):
    return np.sqrt(np.maximum(np.sum(A**2, 1)[:, None] + np.sum(B**2, 1)[None] - 2 * A @ B.T, 0))


def voisins(A, a, B, k):
    return a[np.argsort(np.round(distances(B, A), 9), axis=1, kind="stable")[:, :k]].mean(1)


def droite(A, a, B):
    X = np.column_stack([np.ones(len(A)), A])
    return np.column_stack([np.ones(len(B)), B]) @ np.linalg.solve(X.T @ X, X.T @ a)


# Un partage au sort : la place de chaque cas dans une file tirée au hasard.
def file(graine, n):
    return np.argsort(uniformes(graine, n), kind="stable")


# Choisir les k variables qui séparent le mieux les deux groupes (statistique t).
def choisir(X, y, k=10):
    a, b = X[y], X[~y]
    t = np.abs(a.mean(0) - b.mean(0)) / np.sqrt(((a - a.mean(0))**2).mean(0) / len(a) + ((b - b.mean(0))**2).mean(0) / len(b))
    return np.argsort(-t, kind="stable")[:k]


# Validation croisée en cinq paquets : on choisit les variables, puis on classe par le centre le plus proche.
# avant = True : les variables sont choisies UNE FOIS, avec tous les cas, donc avec ceux de l'examen.
def validation(X, y, graine, avant):
    n, juste, tous = len(y), 0, choisir(X, y)
    paquet = np.zeros(n, int)
    paquet[file(graine, n)] = np.arange(n) % 5
    for q in range(5):
        l, e = paquet != q, paquet == q
        j = tous if avant else choisir(X[l], y[l])
        A, a, B = X[l][:, j], y[l], X[e][:, j]
        d1, d0 = ((B - A[a].mean(0))**2).sum(1), ((B - A[~a].mean(0))**2).sum(1)
        juste += np.sum((d1 < d0) == y[e])
    return 100 * juste / n


# Équilibrer en recopiant des mauvais payeurs tirés au sort, jusqu'à la moitié du fichier.
def equilibrer(X, y, graine):
    i, m = np.flatnonzero(y), len(y) - 2 * np.sum(y)
    j = i[np.floor(len(i) * uniformes(graine, m)).astype(int)]
    return np.vstack([X, X[j]]), np.r_[y, y[j]]


# Les prix d'Alger : indice mensuel, janvier 2002 à octobre 2026.
def prix():
    with open("ipc_alger_2002_2026.csv", encoding="utf-8") as h:
        return np.array([float(l["indice"]) for l in csv.DictReader(h)])


# Prévoir l'inflation annuelle d'Alger douze mois plus tard. Variables : l'inflation annuelle maintenant, il y a 3, 6 et 12 mois, et la date.
def alger():
    I = prix()
    g = np.r_[np.full(12, np.nan), 100 * (I[12:] / I[:-12] - 1)]
    t = np.arange(24, len(I) - 12)
    return np.column_stack([g[t], g[t - 3], g[t - 6], g[t - 12], t / 12]), g[t + 12]


METHODES = (("1 voisin", lambda A, a, B: voisins(reduire(A, A), a, reduire(A, B), 1)), ("3 voisins", lambda A, a, B: voisins(reduire(A, A), a, reduire(A, B), 3)), ("régression", droite))
DEBUT = 108


# recul = 12 : on n'apprend que des années dont la fin est déjà connue ; recul = 1 : on triche un peu.
def passe(m, X, y, recul):
    return np.array([m(X[:i - recul + 1], y[:i - recul + 1], X[i:i + 1])[0] for i in range(DEBUT, len(y))])


# Lisser une série avec une moyenne mobile, puis la prévoir un mois à l'avance : la part expliquée, sur la seconde moitié.
def expliquer(d, w):
    s = np.convolve(d, np.ones(w) / w, "valid")
    M, y = np.column_stack([s[2:-1], s[1:-2], s[:-3]]), s[3:]
    a = len(y) // 2
    p = np.array([droite(M[:i], y[:i], M[i:i + 1])[0] for i in range(a, len(y))])
    c = np.array([y[:i].mean() for i in range(a, len(y))])
    return 100 * (1 - np.sum((p - y[a:])**2) / np.sum((c - y[a:])**2))


def partie1():
    print(f"examen de 10 cas, dont 4 déjà vus ; 4 bonnes réponses sur 4, puis 3 sur 6 : annoncé {f(70, 0)} %, vrai {f(100 * (0.7 - 0.4) / 0.6, 0)} %")
    e = np.array([0.0, 0, 6, 0, 0])
    s = [e[i:i + 3].mean() for i in range(3)]
    print(f"cinq mois 0 0 6 0 0 ; moyennes de trois : {ligne(s, 0)}")


# Des variables tirées au sort, et des réponses sans aucun lien avec elles. Le vrai score est de 50 %.
def partie2():
    y = np.arange(50) < 25
    for p in (10, 100, 1000):
        v = np.zeros((40, 2))
        for i in range(40):
            X = normales(uniformes(970000 + 1013 * i + p, 50 * p)).reshape(50, p)
            v[i] = [validation(X, y, 971000 + 31 * i, a) for a in (True, False)]
        print(f"50 personnes, {p} variables au hasard : choisies avant le partage {f(v[:, 0].mean(), 0)} % ; choisies après {f(v[:, 1].mean(), 0)} %")


# Recopier les mauvais payeurs AVANT de partager : des jumeaux se retrouvent des deux côtés.
def partie3():
    A, B, ya, yb = credits()
    X, y = equilibrer(A, ya, 972001)
    o = file(972101, len(y))
    e, l = o[:len(o) // 4], o[len(o) // 4:]
    d = np.round(distances(reduire(X[l], X[e]), reduire(X[l], X[l])), 9).min(1)
    print(f"{len(y) - len(ya)} copies ; examen de {len(e)} dossiers, dont {f(100 * np.mean(d < 1e-6), 0)} % ont un jumeau dans l'apprentissage")
    Y, z = equilibrer(A, ya, 972001)
    for nom, m in (("1 voisin", lambda U, u, W: voisins(U, u, W, 1)), ("5 voisins", lambda U, u, W: voisins(U, u, W, 5)), ("logit", lambda U, u, W: chance(logit(U, u), W))):
        a = aire(m(reduire(X[l], X[l]), y[l] * 1.0, reduire(X[l], X[e])), y[e])
        b = aire(m(reduire(A, Y), z * 1.0, reduire(A, B)), yb)
        print(f"{nom} : copier puis partager {f(a, 3)} ; partager puis copier {f(b, 3)}")


def partie4():
    X, y = alger()
    n, v = len(y), y[DEBUT:]
    print(f"{n} dates ; examen sur les {n - DEBUT} dernières ; erreur moyenne, en points")
    for nom, m in METHODES:
        r = []
        for i in range(20):
            o = file(973000 + 31 * i, n)
            e, l = o[:n // 4], o[n // 4:]
            e = e[e >= DEBUT]
            r.append(np.mean(np.abs(m(X[l], y[l], X[e]) - y[e])))
        print(f"{nom} : dates mélangées {f(np.mean(r))} ; passé, mais années pas finies {f(np.mean(np.abs(passe(m, X, y, 1) - v)))} ; passé connu {f(np.mean(np.abs(passe(m, X, y, 12) - v)))}")
    c = [y[:i - 11].mean() for i in range(DEBUT, n)]
    print(f"sans modèle : l'inflation d'aujourd'hui {f(np.mean(np.abs(X[DEBUT:, 0] - v)))} ; la moyenne du passé {f(np.mean(np.abs(c - v)))}")


def partie5():
    d = 100 * np.diff(np.log(prix()))
    B = [normales(uniformes(974000 + 1013 * i, 298))[:len(d)] for i in range(20)]
    for w in (1, 3, 5, 13):
        print(f"moyenne mobile de {w} mois : inflation mensuelle d'Alger {f(expliquer(d, w), 0)} % ; tirages au hasard {f(np.mean([expliquer(b, w) for b in B]), 0)} %")


# Une fuite sans gravité ? Réduire les variables avec les moyennes de tous les dossiers, examen compris.
def partie6():
    A, B, ya, yb = credits()
    for n in (60, 3200):
        r = np.zeros((40 if n == 60 else 1, 2))
        for i in range(len(r)):
            k = file(975000 + 31 * i, 3200)[:n]
            T = np.vstack([A[k], B])
            r[i] = [aire(chance(logit(reduire(S, A[k]), ya[k], 1), reduire(S, B)), yb) for S in (T, A[k])]
        print(f"{n} dossiers : réduits avec l'examen {f(r[:, 0].mean(), 3)} ; sans lui {f(r[:, 1].mean(), 3)}")


# Le détecteur : mélanger les réponses, puis refaire TOUTE la chaîne. Un score élevé dénonce une fuite.
def partie7():
    y = np.arange(50) < 25
    X = normales(uniformes(976001, 50000)).reshape(50, 1000)
    s = [[validation(X, y[file(976100 + 31 * i, 50)], 976900 + 31 * i, a) for i in range(40)] for a in (True, False)]
    print(f"variables choisies avant le partage, réponses mélangées : {f(np.mean(s[0]), 0)} % en moyenne ; choisies après : {f(np.mean(s[1]), 0)} %")
    A, _, ya, _ = credits()
    v = np.zeros((5, 2))
    for i in range(5):
        z = ya[file(977000 + 31 * i, 3200)]
        o = file(977500 + 31 * i, 3200)
        U, u = equilibrer(A, z, 978000 + 31 * i)
        q = file(978500 + 31 * i, len(u))
        e, l = q[:len(q) // 4], q[len(q) // 4:]
        v[i, 0] = aire(voisins(reduire(U[l], U[l]), u[l] * 1.0, reduire(U[l], U[e]), 1), u[e])
        e, l = o[:800], o[800:]
        U, u = equilibrer(A[l], z[l], 979000 + 31 * i)
        v[i, 1] = aire(voisins(reduire(A[l], U), u * 1.0, reduire(A[l], A[e]), 1), z[e])
    print(f"crédits, 1 voisin, réponses mélangées : copier puis partager {f(v[:, 0].mean(), 2)} ; partager puis copier {f(v[:, 1].mean(), 2)}")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
