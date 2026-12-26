# ============================================================================================
#  Module 10, séance 10.6 — Un mémoire que l'on peut refaire
#  Une moyenne qui oublie des lignes, l'empreinte d'un fichier, vingt graines, la fiche d'un modèle, un texte contrôlé, la prévision gelée de 2027
#  Partie 1 : nombres inventés ; 2 à 6 : prix d'Alger et crédits RÉELS (crédits : pays et date non documentés) ; 7 : prévision figée le 23 décembre 2026
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m10s06.py        toutes les parties (quelques secondes) ;   python tp_m10s06.py 5    une seule partie
# ============================================================================================
import csv
import hashlib
import math
import re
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
SEUIL = 0.3  # on refuse au-dessus (séance 10.3)


# L'empreinte d'un fichier : tous ses octets, lus dans l'ordre, réduits à un seul nombre. Et l'empreinte MD5, que tous les ordinateurs savent calculer.
def empreinte(octets):
    h = 0
    for b in octets:
        h = (h * 256 + b) % 2147483647
    return h


def lire(fichier):
    return open(fichier, "rb").read()


# Un petit réseau : 15 variables, 4 neurones, une chance de défaut. La graine choisit les poids de départ, et rien d'autre.
def reseau(A, y, B, graine, tours=300, pas=0.5):
    n, d = A.shape
    W = 0.5 * normales(uniformes(graine, 4 * d + 4 + 4)).reshape(-1)
    U, v = W[:4 * d].reshape(d, 4), W[4 * d:4 * d + 4]
    b, c = np.zeros(4), 0.0
    for _ in range(tours):
        Z = np.tanh(A @ U + b)
        r = (1 / (1 + np.exp(-(Z @ v + c))) - y) / n
        G = np.outer(r, v) * (1 - Z ** 2)
        U, b, v, c = U - pas * (A.T @ G), b - pas * G.sum(0), v - pas * (Z.T @ r), c - pas * r.sum()
    return 1 / (1 + np.exp(-(np.tanh(B @ U + b) @ v + c)))


# Tous les résultats du petit mémoire, calculés une seule fois, dans un seul endroit.
def resultats():
    y, g = MAUVAIS[EXA], FAMILLE[EXA]
    p = chance(logit(reduire(X[APP], X[APP]), MAUVAIS[APP] * 1.0), reduire(X[APP], X[EXA]))
    r = p > SEUIL
    bon = [100 * np.mean(r[(g == n) & ~y]) for n in ("célibataire", "marié")]
    return {"dossiers": (len(X), 0), "examen": (len(y), 0), "aire": (aire(p, y), 3), "refus": (100 * r.mean(), 1), "bons_celib": (bon[0], 1), "bons_maries": (bon[1], 1)}


def ecrit(t):
    return f(t[0], t[1])


# À la main : une moyenne qui oublie trois lignes, puis une petite empreinte.
def partie1():
    c = np.array([-2, 1, -3, 2, 0, 5, 4, 3])
    print(f"croissance de 8 pays : {ligne(c, 0)} ; moyenne des 5 premières lignes {f(c[:5].mean())} ; moyenne des 8 lignes {f(c.mean())}")
    for v in ([12, 7, 30, 5], [7, 12, 30, 5], [12, 7, 80, 5]):
        print(f"fichier {ligne(v, 0)} : empreinte {sum((i + 1) * x for i, x in enumerate(v)) % 97}")


# Deux vrais fichiers, puis une faute de frappe : 310.60 devient 301.60.
def partie2():
    for n in ("ipc_alger_2002_2026.csv", "credit.csv"):
        o = lire(n)
        print(f"{n} : {len(o)} octets, empreinte {empreinte(o)}, MD5 {hashlib.md5(o).hexdigest()}")
    o = lire("ipc_alger_2002_2026.csv")
    faux = o.replace(b"310.60", b"301.60")
    for nom, x in (("vrai fichier", o), ("avec la faute", faux)):
        v = [float(l.split(",")[1]) for l in x.decode().split()[1:]]
        print(f"{nom} : empreinte {empreinte(x)} ; hausse des prix sur douze mois, octobre 2026 : {f(100 * (v[-1] / v[-13] - 1))} %")


# Le même programme, les mêmes données, vingt graines.
def partie3():
    A, B, y = reduire(X[APP], X[APP]), reduire(X[APP], X[EXA]), MAUVAIS[EXA]
    a = np.array([aire(reseau(A, MAUVAIS[APP] * 1.0, B, 1060 + 97 * i), y) for i in range(20)])
    print(f"aire de vingt réseaux : moyenne {f(a.mean(), 3)}, écart type {f(a.std(), 3)}, de {f(a.min(), 3)} à {f(a.max(), 3)}")
    print(f"la même graine, deux fois : {f(aire(reseau(A, MAUVAIS[APP] * 1.0, B, 1060), y), 6)} et {f(aire(reseau(A, MAUVAIS[APP] * 1.0, B, 1060), y), 6)}")
    print(f"le logit, qui n'a pas de graine : {ecrit(resultats()['aire'])} ; réseaux au-dessus : {np.sum(a > resultats()['aire'][0])} sur 20")


# Pour un ordinateur, l'ordre des additions compte un peu.
def partie4():
    a, b = (0.1 + 0.2) + 0.3, 0.1 + (0.2 + 0.3)
    print(f"(0.1 + 0.2) + 0.3 = {f(a, 17)}")
    print(f"0.1 + (0.2 + 0.3) = {f(b, 17)}")
    print(f"égaux exactement : {'oui' if a == b else 'non'} ; égaux à un milliardième près : {'oui' if abs(a - b) < 1e-9 else 'non'}")


# La fiche d'identité du modèle, écrite par le programme : aucun nombre n'est recopié.
def partie5():
    r = {k: ecrit(t) for k, t in resultats().items()}
    print("NOM            score de crédit, logit à 15 variables, séance 6.5")
    print("USAGE          exercice de cours ; aider une personne à lire un dossier")
    print("INTERDIT       décider seul ; servir en Algérie ; servir pour un autre type de crédit")
    print(f"DONNÉES        credit.csv, {r['dossiers']} dossiers accordés ; pays, date et banque inconnus ; empreinte {empreinte(lire('credit.csv'))}")
    print(f"EXAMEN         {r['examen']} dossiers jamais appris, mais déjà regardés dans d'autres séances ; aire {r['aire']}")
    print(f"DÉCISION       refus au-dessus de {f(100 * SEUIL, 0)} % ; {r['refus']} % de refus ; coûts supposés 3 et 7")
    print(f"PAR GROUPE     bons payeurs refusés : célibataires {r['bons_celib']} %, mariés {r['bons_maries']} %")
    print("SURVEILLANCE   alarme de Page sur les défauts constatés, marge 0.5, seuil 4")
    print("LIMITES        dossiers refusés absents ; coûts inventés ; aucune garantie après la date des données")


# Un texte à trous, rempli par le programme ; puis un texte recopié à la main, contrôlé par le programme.
MODELE = "Nous étudions {dossiers} crédits. Sur {examen} dossiers jamais appris, l'aire est de {aire}. La banque refuserait {refus} % des dossiers, dont {bons_celib} % des bons payeurs célibataires et {bons_maries} % des bons payeurs mariés."
RECOPIE = "Nous étudions 4454 crédits. Sur 1254 dossiers jamais appris, l'aire est de 0.854. La banque refuserait 36.7 % des dossiers, dont 35.8 % des bons payeurs célibataires et 19.8 % des bons payeurs mariés."


def partie6():
    r = resultats()
    t = MODELE
    for k in r:
        t = t.replace("{" + k + "}", ecrit(r[k]))
    print(t)
    lus = re.findall(r"[0-9]+(?:\.[0-9]+)?", RECOPIE)
    for k, l in zip(r, lus):
        print(f"{k} : écrit {l}, calculé {ecrit(r[k])} : {'juste' if l == ecrit(r[k]) else 'FAUX'}")


# La prévision de 2027, figée : le sceau, puis la règle pour la juger.
def partie7():
    o = lire("previsions_figees_2027.csv")
    print(f"empreinte MD5 du fichier figé : {hashlib.md5(o).hexdigest()} ; empreinte {empreinte(o)}")
    L = [l for l in csv.DictReader(open("previsions_figees_2027.csv", encoding="utf-8")) if l["modele"] == "mélange"]
    for l in L[:4]:
        print(f"{l['mesure']} : {l['q500']} %, de {l['q100']} à {l['q900']} avec 80 chances sur 100")
    n = len(L) - 2
    B = lambda k, p: sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))
    print(f"{n} mois à juger ; on attend {f(0.8 * n, 1)} mois dans l'intervalle")
    for k in (7, 8, 9):
        print(f"{k} mois ou moins : {f(100 * B(k, 0.8), 1)} % de chances si la promesse est vraie ; {f(100 * B(k, 0.5), 1)} % si l'intervalle ne couvre que la moitié des mois")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
