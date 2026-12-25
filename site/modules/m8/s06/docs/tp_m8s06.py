# ============================================================================================
#  Module 8, séance 8.6 — Prévoir l'Algérie (bilan du module)
#  Les autres pays aident-ils vraiment à prévoir l'inflation algérienne ? Huit méthodes, vingt années, et l'année 2026
#  Partie 1 : nombres inventés ; 2 à 6 : données RÉELLES (Banque mondiale ; EIA ; ONS et Banque d'Algérie) ; 7 : tirages à pile ou face
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m8s06.py        toutes les parties (quelques secondes) ;   python tp_m8s06.py 3    une seule partie
# ============================================================================================
import csv
import sys
import numpy as np


def f(v, k=2):
    v = 0.0 if abs(v) < 0.5 * 10.0**-k else v
    return f"{v:.{k}f}"


def ligne(v, k=2):
    return " ".join(f(a, k) for a in v)


# Les données : inflation annuelle (89 pays, 1990 à 2025), prix moyen du Brent (1989 à 2025), indice des prix d'Alger (mensuel).
with open("inflation_pays.csv", encoding="utf-8") as h:
    LU = [l for l in list(csv.reader(h))[1:] if max(float(v) for v in l[2:]) < 40]
CODE, M = [l[0] for l in LU], np.array([[float(v) for v in l[2:]] for l in LU])
with open("brent.csv", encoding="utf-8") as h:
    BRENT = np.array([float(l[1]) for l in list(csv.reader(h))[1:]])
with open("ipc_alger_2002_2026.csv", encoding="utf-8") as h:
    IPC = {l[0]: float(l[1]) for l in list(csv.reader(h))[1:]}
ALG, N, A = CODE.index("DZA"), len(M), range(16, 36)  # années prévues : 2006 à 2025 (colonnes 16 à 35)
# Le monde : l'inflation médiane des 89 pays. Le pétrole : la variation du Brent, en logarithme (1990 à 2025).
MONDE, PETROLE = np.median(M, 0), np.log(BRENT[1:]) - np.log(BRENT[:-1])


# Les moindres carrés : résoudre X'X b = X'y.
def regle(X, y):
    return np.linalg.solve(X.T @ X, X.T @ y)


# Prévoir l'année t avec les seules années d'avant. « plus » : une information ajoutée, une valeur par année (décalage 1 : on triche, on lit l'année t).
def prevoir(t, tous, plus=None, decalage=0):
    x, y = M[:, :t - 1], M[:, 1:t]
    z = np.zeros(len(MONDE)) if plus is None else plus
    e, k = z[decalage:t - 1 + decalage], 2 if plus is None else 3
    nouveau = np.column_stack([np.ones(N), M[:, t - 1], np.full(N, z[t - 1 + decalage] if t - 1 + decalage < 36 else 0)])[:, :k]
    if tous:
        b = regle(np.column_stack([np.ones(x.size), x.ravel(), np.tile(e, N)])[:, :k], y.ravel())
        return nouveau @ b
    return np.array([nouveau[i] @ regle(np.column_stack([np.ones(t - 1), x[i], e])[:, :k], y[i]) for i in range(N)])


# Les huit méthodes.
def methodes(t):
    P = {"répéter l'an dernier": M[:, t - 1], "un modèle par pays": prevoir(t, False), "un modèle pour tous": prevoir(t, True)}
    P["moyenne des trois"] = (P["répéter l'an dernier"] + P["un modèle par pays"] + P["un modèle pour tous"]) / 3
    P["par pays, avec le monde"] = prevoir(t, False, MONDE)
    P["par pays, avec le Brent"] = prevoir(t, False, PETROLE)
    P["pour tous, avec le monde"] = prevoir(t, True, MONDE)
    P["pour tous, avec le Brent"] = prevoir(t, True, PETROLE)
    return P


# Les erreurs absolues : une ligne par année prévue, une colonne par pays.
PREVU = [methodes(t) for t in A]
E = {q: np.array([np.abs(P[q] - M[:, t]) for P, t in zip(PREVU, A)]) for q in PREVU[0]}
REF = "un modèle par pays"


# Comparer deux erreurs, année par année : gain moyen, erreur type, nombre d'années gagnées.
def comparer(a, b):
    d = a - b
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d)), int(np.sum(d > 0))


# Générateur de Park et Miller : x <- 16807 x mod (2^31 - 1) ; dix valeurs jetées.
def uniformes(graine, n):
    x, u = graine, np.empty(n + 10)
    for i in range(n + 10):
        x = x * 16807 % 2147483647
        u[i] = x / 2147483647
    return u[10:]


def partie1():
    a, b = np.array([2.0, 1, 3, 2, 2]), np.array([1.0, 2, 2, 1, 2])
    g, s, n = comparer(a, b)
    print(f"erreurs moyennes : {f(a.mean(), 1)} et {f(b.mean(), 1)} ; écarts : {ligne(a - b, 0)}")
    print(f"gain {f(g, 1)} ; erreur type {f(s, 1)} ; gain / erreur type {f(g / s, 1)} ; {n} années sur 5")
    print(f"années nécessaires pour arriver à 2 : {f(5 * (2 * s / g)**2, 0)}")


def partie2():
    print("erreur moyenne, 2006 à 2025 : 89 pays, Algérie")
    for q, e in E.items():
        print(f"{q} : {f(e.mean())}, {f(e[:, ALG].mean())}")


def partie3():
    print(f"Algérie : gain sur « {REF} »")
    for q in E:
        if q != REF:
            g, s, n = comparer(E[REF][:, ALG], E[q][:, ALG])
            print(f"{q} : {f(g)} (erreur type {f(s)}), {n} années sur 20" + (f" ; il faudrait {f(20 * (2 * s / g)**2, 0)} années" if g > 0.05 else ""))


# Et si l'on connaissait déjà le monde de l'année à prévoir ? C'est impossible en vrai : c'est une borne, pour savoir ce qu'il y aurait à gagner.
def partie4():
    S = np.array([np.abs(prevoir(t, True, MONDE, 1) - M[:, t]) for t in A])
    g, s, n = comparer(E["un modèle pour tous"].mean(1), S.mean(1))
    d = E["un modèle pour tous"].mean(0) - S.mean(0)
    print(f"89 pays : {f(E['un modèle pour tous'].mean())} sans le monde, {f(S.mean())} avec le monde connu d'avance ; gain {f(g)} (erreur type {f(s)}), {np.sum(d > 0)} pays sur {N}")
    for nom, c in (("Italie", "ITA"), ("France", "FRA"), ("Maroc", "MAR"), ("Tunisie", "TUN"), ("Algérie", "DZA")):
        i = CODE.index(c)
        print(f"{nom} : {f(E['un modèle pour tous'][:, i].mean())} sans, {f(S[:, i].mean())} avec")


# Pourquoi « par pays, avec le monde » échoue-t-il en Algérie ? On regarde les coefficients appris, année après année.
def partie5():
    for a in (2006, 2009, 2015, 2025):
        t = a - 1990
        b = regle(np.column_stack([np.ones(t - 1), M[ALG, :t - 1], MONDE[:t - 1]]), M[ALG, 1:t])
        c = regle(np.column_stack([np.ones((t - 1) * N), M[:, :t - 1].ravel(), np.tile(MONDE[:t - 1], N)]), M[:, 1:t].ravel())
        print(f"{a} : Algérie seule, monde {f(b[2])}, prévu {f(b @ [1, M[ALG, t - 1], MONDE[t - 1]])} ; pour tous, monde {f(c[2])}, prévu {f(c @ [1, M[ALG, t - 1], MONDE[t - 1]])} ; vrai {f(M[ALG, t])}")
    e = E["par pays, avec le monde"][:, ALG]
    print("plus grandes erreurs : " + ", ".join(f"{2006 + k} {f(e[k], 1)}" for k in np.argsort(-e)[:4]))


# L'année 2026 : les prévisions faites avec les données de 1990 à 2025, puis dix mois d'indice.
def partie6():
    moy = {a: np.mean([IPC[f"{a}-{m:02d}"] for m in range(1, 13)]) for a in (2023, 2024, 2025)}
    print(f"indice d'Alger, moyenne annuelle : 2024 {f(100 * (moy[2024] / moy[2023] - 1))}, 2025 {f(100 * (moy[2025] / moy[2024] - 1))} ; Banque mondiale : {ligne(M[ALG, 34:])}")
    P = methodes(36)
    for q, p in P.items():
        print(f"2026, {q} : {f(p[ALG])}")
    vu = 100 * (np.mean([IPC[f"2026-{m:02d}"] for m in range(1, 11)]) / np.mean([IPC[f"2025-{m:02d}"] for m in range(1, 11)]) - 1)
    e = np.sort(E["un modèle pour tous"][:, ALG])
    print(f"dix premiers mois de 2026, sur les mêmes mois de 2025 : {f(vu)} ; erreur du modèle pour tous : {f(vu - P['un modèle pour tous'][ALG])}")
    print(f"erreurs passées du modèle pour tous, Algérie : médiane {f(np.median(e))}, les quatre plus grandes {ligne(e[-4:])}")


# Et si les deux méthodes se valaient ? Le signe de chaque écart serait tiré à pile ou face. On garde, à chaque tirage, la meilleure des sept.
def partie7():
    U = np.where(uniformes(860731, 20 * 5000).reshape(5000, 20) < 0.5, -1, 1)
    for nom, c in (("Algérie", lambda e: e[:, ALG]), ("89 pays", lambda e: e.mean(1))):
        D = np.array([c(E[REF]) - c(E[q]) for q in E if q != REF])
        g, h = D.mean(1), U @ D.T / 20
        noms = [q for q in E if q != REF]
        k = int(np.argmax(g))
        print(f"{nom}, meilleure méthode : {noms[k]}, gain {f(g[k], 3)} ; le hasard fait aussi bien, pour elle seule {f(100 * np.mean(h[:, k] >= g[k]), 0)} % des tirages, pour la meilleure des sept {f(100 * np.mean(h.max(1) >= g[k]), 0)} %")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
