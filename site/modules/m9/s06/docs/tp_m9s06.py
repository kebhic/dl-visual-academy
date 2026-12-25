# ============================================================================================
#  Module 9, séance 9.6 — Les données inventées aident-elles ?
#  Quand les vraies données manquent, peut-on en fabriquer pour mieux apprendre ? Salaires, crédits, images ; puis des modèles nourris de leurs inventions
#  Partie 1 : nombres inventés ; 2, 3 et 7 : salariés RÉELS (CPS 1988) ; 4 et 5 : crédits RÉELS ; 6 : images RÉELLES ; toutes les lignes ajoutées sont FABRIQUÉES
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m9s06.py        toutes les parties (une demi-minute) ;   python tp_m9s06.py 3    une seule partie
# ============================================================================================
import csv
import gzip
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
APP, TEST = TOUS[ORDRE[:20000]], TOUS[ORDRE[20000:]]  # deux groupes tirés au sort : 20 000 et 8 155
MOY, ECT = APP.mean(0), np.sqrt(((APP - APP.mean(0))**2).mean(0))
Z, ZT = (APP - MOY) / ECT, (TEST - MOY) / ECT  # chaque variable réduite : moyenne 0, écart type 1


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
def entrainer(Z, graine, tours=4000, pas=50, H=48, lot=256):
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


# Les distances entre deux groupes ; l'énergie de la séance 9.3 (0 : mêmes lois).
def distances(A, B):
    return np.sqrt(np.maximum(np.sum(A**2, 1)[:, None] + np.sum(B**2, 1)[None] - 2 * A @ B.T, 0))


def energie(F, V):
    def dedans(A):
        D = distances(A, A)
        return (D.sum() - np.trace(D)) / (len(A) * (len(A) - 1))
    return 2 * distances(F, V).mean() - dedans(F) - dedans(V)


# Ajouter un bruit normal, de taille h ; créer avec la diffusion de la séance 9.4.
def bouger(A, h, graine):
    return A + h * normales(uniformes(graine, 3 * len(A) + len(A) % 2))[:3 * len(A)].reshape(-1, 3)


def diffusion(A, graine, n=None):
    W = entrainer(A, graine)
    return creer(lambda x, k: avant(entree(x, k, 50), W)[2], n or len(A), graine + 900000)


# Le bruit de Laplace, de taille t : petit le plus souvent, parfois grand.
def laplace(t, graine, n):
    u = uniformes(graine, n) - 0.5
    return -t * np.sign(u) * np.log(1 - 2 * np.abs(u))


# Un fichier entier avec promesse : compter les personnes par case, bruiter chaque compte, tirer des salariés dans les cases.
BORNES = (np.log([100, 200, 300, 400, 550, 700, 900, 1200]), np.array([8, 11, 12, 13, 16, 17]), np.array([3, 7, 12, 18, 25, 35]))
CENTRES = (np.log([70, 150, 250, 350, 475, 625, 800, 1050, 1500]), np.array([5, 9.5, 11, 12, 14, 16, 18]), np.array([1, 5, 9.5, 15, 21.5, 30, 43]))


def promettre(D, epsilon, graine):
    i, j, k = (np.searchsorted(b, D[:, v], side="right") for v, b in enumerate(BORNES))
    compte = np.bincount(49 * i + 7 * j + k, minlength=441).astype(float)
    if epsilon is not None:
        compte = np.maximum(compte + laplace(2 / epsilon, graine, 441), 0)
    q = np.searchsorted(np.cumsum(compte) / compte.sum(), uniformes(graine + 1009, 8155))
    return np.column_stack([CENTRES[0][q // 49], CENTRES[1][q // 7 % 7], CENTRES[2][q % 7]])


# L'équation de Mincer : le rendement des études, et l'erreur type annoncée.
def rendement(D):
    X = np.column_stack([np.ones(len(D)), D[:, 1], D[:, 2], D[:, 2]**2 / 100])
    A = np.linalg.inv(X.T @ X)
    c = A @ (X.T @ D[:, 0])
    s = np.sqrt(np.sum((D[:, 0] - X @ c)**2) / (len(D) - 4))
    return c[1], s * np.sqrt(A[1, 1]), X, c, s


# Inventer m salariés à partir du petit fichier D : profils tirés dans D, salaires donnés par l'équation estimée, plus un bruit.
def inventer(D, m, graine):
    _, _, X, c, s = rendement(D)
    i = np.floor(len(D) * uniformes(graine, m)).astype(int)
    return np.column_stack([X[i] @ c + s * normales(uniformes(graine + 400000, m)), D[i, 1:]])


def petit(graine, n, N):
    return np.argsort(uniformes(graine, N), kind="stable")[:n]


# Les crédits de la séance 6.5 : 3 200 dossiers où puiser, 1 254 pour l'examen ; quinze variables réduites.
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
    m, s = A.mean(0), np.sqrt(((A - A.mean(0))**2).mean(0))
    return (A - m) / s, (B - m) / s, y[:3200], y[3200:]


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


# Trois façons d'inventer des dossiers : bouger les vrais ; une loi normale par groupe ; SMOTE, des mauvais payeurs entre deux vrais.
def dossiers_bouges(X, y, m, h, graine):
    i = np.floor(len(X) * uniformes(graine, m)).astype(int)
    return np.vstack([X, bouger_tout(X[i], h, graine + 400000)]), np.r_[y, y[i]]


def bouger_tout(X, h, graine):
    k = X.size
    return X + h * normales(uniformes(graine, k + k % 2))[:k].reshape(X.shape)


def dossiers_normaux(X, y, m, graine):
    F, Y = [X], [y]
    for g in (0, 1):
        Q = X[y == g]
        k, C = int(np.floor(m * len(Q) / len(X) + 0.5)), (Q - Q.mean(0)).T @ (Q - Q.mean(0)) / len(Q)
        F.append(Q.mean(0) + bouger_tout(np.zeros((k, X.shape[1])), 1, graine + 400000 * g) @ np.linalg.cholesky(C + 0.01 * np.eye(X.shape[1])).T)
        Y.append(np.full(k, g == 1))
    return np.vstack(F), np.concatenate(Y)


def smote(X, y, graine, voisins=5):
    Q = X[y]
    m = len(X) - 2 * len(Q)
    V = np.argsort(np.round(distances(Q, Q) + np.diag(np.full(len(Q), 1e9)), 9), axis=1, kind="stable")[:, :voisins]
    u = uniformes(graine, 3 * m).reshape(m, 3)
    i = np.floor(len(Q) * u[:, 0]).astype(int)
    j = V[i, np.floor(voisins * u[:, 1]).astype(int)]
    return np.vstack([X, Q[i] + u[:, 2:] * (Q[j] - Q[i])]), np.r_[y, np.full(m, True)]


# Les images de la séance 9.1 (14 x 14 points) ; les déplacer d'un point, ou les retourner dans un miroir.
def images():
    o = np.frombuffer(gzip.open("articles.gz").read(), np.uint8).reshape(12000, 785)
    return (o[:, 1:] / 255).reshape(12000, 14, 2, 14, 2).mean((2, 4)).reshape(12000, 196), o[:, 0].astype(int)


CASES = np.arange(196).reshape(14, 14)
PLACES = [np.roll(CASES, (a, b), (0, 1)).ravel() for a in (-1, 0, 1) for b in (-1, 0, 1)]  # la cinquième ne bouge rien
MIROIR = CASES[:, ::-1].ravel()


# Un réseau à une couche de 64 neurones, qui reconnaît dix articles (module 1).
def classer(A, c, B, graine, H=64, tours=2000, lot=64, pas=0.005):
    m, w = A.mean(0), normales(uniformes(graine, 206 * H))
    W = [w[:196 * H].reshape(196, H) / 14, np.zeros(H), w[196 * H:].reshape(H, 10) / np.sqrt(H), np.zeros(10)]
    M, V = [0 * a for a in W], [0 * a for a in W]
    U = np.floor(len(A) * uniformes(graine + 500000, lot * tours)).astype(int).reshape(tours, lot)
    for i in range(tours):
        x = A[U[i]] - m
        h = np.tanh(x @ W[0] + W[1])
        s = h @ W[2] + W[3]
        p = np.exp(s - s.max(1, keepdims=True))
        e = (p / p.sum(1, keepdims=True) - np.eye(10)[c[U[i]]]) / lot
        d = (e @ W[2].T) * (1 - h**2)
        for j, g in enumerate((x.T @ d, d.sum(0), h.T @ e, e.sum(0))):
            M[j], V[j] = 0.9 * M[j] + 0.1 * g, 0.999 * V[j] + 0.001 * g * g
            W[j] = W[j] - pas * (1 - i / tours) * (M[j] / (1 - 0.9**(i + 1))) / (np.sqrt(V[j] / (1 - 0.999**(i + 1))) + 1e-8)
    return [np.argmax(np.tanh((b - m) @ W[0] + W[1]) @ W[2] + W[3], 1) for b in B]


def partie1():
    x = np.array([1.0, 3, 5, 7])
    for nom, v in (("quatre vrais nombres", x), ("chacun recopié cent fois", np.repeat(x, 100))):
        print(f"{nom} : moyenne {f(v.mean(), 1)}, erreur type annoncée {f(v.std(ddof=1) / np.sqrt(len(v)), 3)}")
    print(f"variance après 1, 8 et 20 générations de 10 personnes : {f(0.9)}, {f(0.9**8)}, {f(0.9**20)}")


# De petits fichiers, complétés par des salariés inventés à partir d'eux-mêmes. L'erreur baisse-t-elle ? Et l'erreur annoncée ?
def partie2():
    vrai = rendement(TEST)[0]
    print(f"vrai rendement des études : {f(vrai, 3)}")
    for n in (100, 500):
        for m in (0, 1, 10, 100) if n == 100 else (0, 1, 10):
            q = []
            for i in range(200):
                D = TEST[petit(960000 + 31 * i, n, len(TEST))]
                q.append(rendement(np.vstack([D, inventer(D, m * n, 961000 + 1013 * i)]) if m else D)[:2])
            e, t = np.abs(np.array(q)[:, 0] - vrai), np.array(q)[:, 1]
            print(f"{n} vrais, {m * n} inventés : erreur moyenne {f(e.mean(), 3)} ; erreur type annoncée {f(t.mean(), 3)} ; le vrai est dans l'intervalle {f(100 * np.mean(e < 1.96 * t), 0)} fois sur 100")


# D'où viennent les inventions ? Du petit fichier lui-même, ou d'un grand fichier que l'on ne pouvait pas nous montrer (séance 9.5).
def partie3():
    vrai = rendement(TEST)[0]
    a, b, c = [], [], []
    for i in range(20):
        D = TEST[petit(960000 + 31 * i, 100, len(TEST))]
        a.append(abs(rendement(D)[0] - vrai))
        b.append(abs(rendement(inventer(D, 8000, 961000 + 1013 * i))[0] - vrai))
        c.append(abs(rendement(promettre(APP, 1, 962000 + 2027 * i))[0] - vrai))
    print(f"erreur moyenne, 20 essais : 100 vrais salariés {f(np.mean(a), 3)}")
    print(f"8000 inventés à partir de ces 100 : {f(np.mean(b), 3)}")
    print(f"8155 inventés à partir de 20000 autres, avec promesse : {f(np.mean(c), 3)}")


# De petits fichiers de crédits. Chaque méthode est comparée au logit appris sur les seuls vrais dossiers ; entre parenthèses, l'erreur type de l'écart.
def partie4():
    A, B, ya, yb = credits()
    for n in (60, 200, 1000):
        r = np.zeros((40, 4))
        for i in range(40):
            k = petit(963000 + 31 * i, n, 3200)
            X, y = A[k], ya[k]
            r[i] = [aire(chance(w, B), yb) for w in (logit(X, y), logit(*dossiers_bouges(X, y, 2000, 1, 964000 + 1013 * i)), logit(*dossiers_normaux(X, y, 2000, 965000 + 1013 * i)), logit(X, y, 10))]
        d = r[:, 1:] - r[:, :1]
        e = d.std(0, ddof=1) / np.sqrt(40)
        print(f"{n} dossiers : seuls {f(r[:, 0].mean(), 3)} ; + 2000 bougés {f(r[:, 1].mean(), 3)} ({f(e[0], 3)}) ; + 2000 normaux {f(r[:, 2].mean(), 3)} ({f(e[1], 3)}) ; sans rien inventer, avec prudence {f(r[:, 3].mean(), 3)} ({f(e[2], 3)})")


# Les mauvais payeurs sont rares : faut-il en inventer pour équilibrer ?
def partie5():
    A, B, ya, yb = credits()
    print(f"{f(100 * ya.mean(), 1)} % de mauvais payeurs pour apprendre ; {f(100 * yb.mean(), 1)} % à l'examen")
    X, y = smote(A, ya, 966001)
    for nom, w in (("vrais dossiers", logit(A, ya)), (f"SMOTE, {len(X) - len(A)} inventés", logit(X, y))):
        p = chance(w, B)
        print(f"{nom} : aire {f(aire(p, yb), 3)} ; chance moyenne annoncée {f(100 * p.mean(), 1)} % ; erreur des chances {f(np.mean((p - yb)**2), 3)} ; repérés au seuil de 50 % : {f(100 * np.mean(p[yb] > 0.5), 0)} %, bons payeurs refusés {f(100 * np.mean(p[~yb] > 0.5), 0)} %")
    p, q = chance(logit(A, ya), B), chance(logit(X, y), B)
    s = np.sort(p)[len(p) - np.sum(q > 0.5) - 1]
    print(f"vrais dossiers, seuil abaissé à {f(100 * s, 0)} % : repérés {f(100 * np.mean(p[yb] > s), 0)} %, bons payeurs refusés {f(100 * np.mean(p[~yb] > s), 0)} %")


# Mille photos ; on ajoute leurs copies déplacées d'un point, ou leur image dans un miroir. L'examen : photos bien centrées, puis photos déplacées.
def partie6():
    I, c = images()
    A, y, B, z = I[:1000], c[:1000], I[8000:], c[8000:]
    k = np.floor(8 * uniformes(967001, 4000)).astype(int)
    k = k + (k >= 4)
    BD = B[np.arange(4000)[:, None], np.array(PLACES)[k]]
    for nom, X, t in (("1000 vraies photos", A, y), ("+ 8000 copies déplacées", np.vstack([A[:, p] for p in PLACES]), np.tile(y, 9)), ("+ 1000 copies en miroir", np.vstack([A, A[:, MIROIR]]), np.tile(y, 2))):
        v = np.array([[np.mean(r == z) for r in classer(X, t, (B, BD), 968000 + 7919 * i)] for i in range(3)])
        print(f"{nom} : photos centrées {f(100 * v[:, 0].mean(), 1)} % ; photos déplacées {f(100 * v[:, 1].mean(), 1)} %")


# Un modèle apprend sur 1 000 vrais salariés, en invente 1 000 ; le suivant apprend sur ces inventions ; et ainsi de suite.
def partie7():
    def dire_generation(nom, F):
        print(f"{nom} : écart type du salaire {f(F[:, 0].std())}, des études {f(F[:, 1].std())}, de l'expérience {f(F[:, 2].std())} ; énergie {f(energie(F, ZT[:2000]), 3)}")
    dire_generation("1000 vrais salariés", Z[:1000])
    for nom, garder in (("inventions seules", False), ("inventions et vrais", True)):
        E = Z[:1000]
        for t in range(1, 7):
            if t == 1 and garder:
                F = premier
            else:
                F = diffusion(E, 960001 + 7919 * t, 1000)
            if t == 1:
                premier = F
            if t in (1, 3, 6):
                dire_generation(f"{nom}, génération {t}", F)
            E = np.vstack([Z[:1000], F]) if garder else F


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
