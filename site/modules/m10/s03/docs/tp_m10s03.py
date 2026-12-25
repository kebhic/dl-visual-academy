# ============================================================================================
#  Module 10, séance 10.3 — Pour qui se trompe-t-il ?
#  Un score de crédit bon en moyenne : ses erreurs selon la situation familiale et l'âge, trois idées de l'équité, et leur contradiction
#  Partie 1 : nombres inventés ; 2 à 5 et 7 : crédits RÉELS (pays et date non documentés) ; 6 : crédits réels, réponses en partie FAUSSÉES par nous
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m10s03.py        toutes les parties (quelques secondes) ;   python tp_m10s03.py 3    une seule partie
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


# Les crédits de la séance 6.5, dans un ordre tiré au sort : quinze variables, le défaut de paiement, la situation familiale.
def credits(graine=6500):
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
    o = np.argsort(uniformes(graine, len(C)))
    famille = np.array([{"single": "célibataire", "married": "marié"}.get(l["marital"], "autre") for l in C])
    return X[o], oui("status", "bad")[o] > 0, famille[o]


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


X, MAUVAIS, FAMILLE = credits()
APP, EXA = slice(0, 3200), slice(3200, None)  # 3 200 dossiers pour apprendre, 1 254 pour l'examen
SEUIL = 0.3  # on refuse au-dessus : un bon client perdu coûte 3, un crédit impayé coûte 7 ; 3 / (3 + 7) = 0.3


# Apprendre un score avec certaines variables, puis donner la chance de défaut de chaque dossier.
def score(X, y, colonnes=range(15), appris=APP):
    Z = X[:, list(colonnes)]
    Z = reduire(Z[appris], Z)
    return chance(logit(Z[appris], y[appris] * 1.0), Z)


# Le bilan d'un groupe : p, chances annoncées ; y, vrais mauvais payeurs ; r, dossiers refusés. Tout est en %.
def bilan(p, y, r):
    return {"mauvais": 100 * y.mean(), "annonce": 100 * p.mean(), "refus": 100 * r.mean(), "bons": 100 * r[~y].mean(), "reperes": 100 * r[y].mean(), "sens": 100 * y[r].mean()}


def montrer(nom, p, y, r):
    b = bilan(p, y, r)
    print(f"{nom} : {len(y)} dossiers, {f(b['mauvais'], 1)} % de mauvais payeurs ; refusés {f(b['refus'], 1)} % ; bons payeurs refusés {f(b['bons'], 1)} % ; mauvais repérés {f(b['reperes'], 1)} %")


# L'écart entre deux groupes, pour les bons payeurs refusés, et son erreur type.
def ecart(r, y, g, h):
    a, b = r[g & ~y], r[h & ~y]
    return 100 * (a.mean() - b.mean()), 100 * np.sqrt(a.mean() * (1 - a.mean()) / len(a) + b.mean() * (1 - b.mean()) / len(b))


def cout(r, y):
    return 100 * (3 * np.sum(r & ~y) + 7 * np.sum(~r & y)) / len(y)


# Le plus petit seuil qui refuse au plus la part voulue (en %) des scores p.
def seuil_pour(p, part):
    s = np.sort(p)[::-1]
    return s[int(np.floor(len(p) * part / 100))]


def partie1():
    for nom, m in (("groupe A, 20 mauvais payeurs sur 100", 20), ("groupe B, 40 mauvais payeurs sur 100", 40)):
        reperes = 0.75 * m
        refuses = reperes / 0.6
        print(f"{nom} : repérés {f(reperes, 0)}, refusés {f(refuses, 0)}, bons payeurs refusés {f(refuses - reperes, 0)} sur {100 - m} = {f(100 * (refuses - reperes) / (100 - m), 1)} %")


# Le même score, le même seuil : qui est refusé ?
def partie2():
    p = score(X, MAUVAIS)[EXA]
    y, g, r = MAUVAIS[EXA], FAMILLE[EXA], p > SEUIL
    print(f"aire {f(aire(p, y), 3)} ; {f(100 * r.mean(), 1)} % de refus")
    for n in ("célibataire", "marié", "autre"):
        montrer(n, p[g == n], y[g == n], r[g == n])
    for n in ("célibataire", "autre"):
        e, s = ecart(r, y, g == n, g == "marié")
        print(f"bons payeurs refusés, écart {n} - marié : {f(e, 1)} points, erreur type {f(s, 1)}")


def partie3():
    p = score(X, MAUVAIS)[EXA]
    y, a, r = MAUVAIS[EXA], X[EXA][:, 2], p > SEUIL
    for nom, g in (("30 ans ou moins", a <= 30), ("31 à 45 ans", (a > 30) & (a <= 45)), ("plus de 45 ans", a > 45)):
        montrer(nom, p[g], y[g], r[g])
    e, s = ecart(r, y, a <= 30, a > 45)
    print(f"bons payeurs refusés, écart entre les plus jeunes et les plus âgés : {f(e, 1)} points, erreur type {f(s, 1)}")


# Le score veut-il dire la même chose dans les deux groupes ? Et si l'on cache l'âge et la situation familiale ?
def partie4():
    y, g = MAUVAIS[EXA], FAMILLE[EXA]
    sans = [c for c in range(15) if c not in (2, 14)]
    p, q = score(X, MAUVAIS)[EXA], score(X, MAUVAIS, sans)[EXA]
    for a, b in ((0, 0.15), (0.15, 0.3), (0.3, 0.5), (0.5, 1)):
        t = [y[(g == n) & (p > a) & (p <= b)] for n in ("célibataire", "marié")]
        print(f"chance annoncée de {f(100 * a, 0)} à {f(100 * b, 0)} % ; vrais mauvais payeurs : célibataires {f(100 * t[0].mean(), 0)} % ({len(t[0])}), mariés {f(100 * t[1].mean(), 0)} % ({len(t[1])})")
    print(f"sans l'âge ni la situation familiale : aire {f(aire(q, y), 3)} au lieu de {f(aire(p, y), 3)}")
    for n in ("célibataire", "marié"):
        montrer("   " + n, q[g == n], y[g == n], q[g == n] > SEUIL)
    print(f"deviner qui est célibataire avec les autres variables : aire {f(aire(score(X, FAMILLE == 'célibataire', sans)[EXA], g == 'célibataire'))}")


# Changer le seuil des célibataires, choisi sur les dossiers appris, pour obtenir deux sortes d'égalité.
def partie5():
    P = score(X, MAUVAIS)
    pa, ya, ga, p, y, g = P[APP], MAUVAIS[APP], FAMILLE[APP], P[EXA], MAUVAIS[EXA], FAMILLE[EXA]
    c, m = ga == "célibataire", ga == "marié"
    s1 = seuil_pour(pa[c], 100 * np.mean(pa[m] > SEUIL))
    s2 = seuil_pour(pa[c & ~ya], 100 * np.mean(pa[m & ~ya] > SEUIL))
    for nom, s in (("même seuil", SEUIL), ("autant de refus", s1), ("autant de bons payeurs refusés", s2)):
        r = p > np.where(g == "célibataire", s, SEUIL)
        b, d = [bilan(p[g == n], y[g == n], r[g == n]) for n in ("célibataire", "marié")]
        print(f"{nom} (seuil {f(s)}) : refus {f(b['refus'], 0)} et {f(d['refus'], 0)} % ; bons refusés {f(b['bons'], 0)} et {f(d['bons'], 0)} % ; mauvais parmi les refusés {f(b['sens'], 0)} et {f(d['sens'], 0)} % ; coût {f(cout(r, y), 1)}")


# Un passé injuste : nous notons « mauvais » 20 % des bons payeurs célibataires, puis nous laissons le modèle apprendre et s'examiner.
def partie6():
    c = FAMILLE == "célibataire"
    faux = c & ~MAUVAIS & (uniformes(985001, len(X)) < 0.2)
    note = MAUVAIS | faux
    p, q = score(X, MAUVAIS)[EXA], score(X, note)[EXA]
    y, z, c = MAUVAIS[EXA], note[EXA], c[EXA]
    print(f"célibataires : {f(100 * y[c].mean(), 1)} % de vrais mauvais payeurs, {f(100 * z[c].mean(), 1)} % notés mauvais ; chance moyenne annoncée {f(100 * q[c].mean(), 1)} %")
    print(f"examen avec les notes faussées : aire {f(aire(q, z), 3)} ; bons payeurs « notés » refusés {f(100 * np.mean(q[c & ~z] > SEUIL), 0)} %")
    print(f"vrais bons payeurs célibataires refusés : {f(100 * np.mean(p[c & ~y] > SEUIL), 0)} % avec un passé juste, {f(100 * np.mean(q[c & ~y] > SEUIL), 0)} % avec un passé injuste")


# Vingt partages différents : l'écart est-il une chance ?
def partie7():
    e, a = [], []
    for i in range(20):
        U, y, g = credits(986000 + 31 * i)
        p = score(U, y)[EXA]
        r = p > SEUIL
        e.append(ecart(r, y[EXA], g[EXA] == "célibataire", g[EXA] == "marié")[0])
        a.append([aire(p[g[EXA] == n], y[EXA][g[EXA] == n]) for n in ("célibataire", "marié")])
    print(f"écart célibataire - marié, bons payeurs refusés : moyenne {f(np.mean(e), 1)} points ; de {f(min(e), 1)} à {f(max(e), 1)}")
    print(f"aire moyenne : célibataires {f(np.mean(a, 0)[0], 3)}, mariés {f(np.mean(a, 0)[1], 3)} ; mieux classés chez les mariés {sum(v[1] > v[0] for v in a)} fois sur 20")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
