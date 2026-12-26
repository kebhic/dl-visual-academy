# ============================================================================================
#  Module 6, séance 6.1 — Qui a un compte en banque ?
#  Une réponse par oui ou non : la cote, le logit, un neurone ; puis les vrais taux de l'Algérie et de 136 pays
#  Parties 1, 3 : nombres inventés ; 2, 4, 5, 6 : taux RÉELS (Banque mondiale, Global Findex) ; 7 : personnes FABRIQUÉES
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m6s01.py        toutes les parties (quelques secondes) ;   python tp_m6s01.py 4    une seule partie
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


# De la part à la cote, de la cote au logit, et retour.
def cote(p):
    return p / (1 - p)


def logit(p):
    return np.log(p / (1 - p))


def s(z):
    return 1 / (1 + np.exp(-z))


# Un neurone (le logit), estimé par la méthode de Newton. y vaut 0 ou 1, ou bien une part entre 0 et 1.
def neurone(X, y, pas=25, dire_pas=False):
    b = np.zeros(X.shape[1])
    for i in range(pas):
        p = s(X @ b)
        H = X.T @ (X * (p * (1 - p))[:, None])
        if dire_pas and i < 6:
            print(f"pas {i} : coefficients {ligne(b, 4)} ; perte {f(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)), 4)}")
        b = b + np.linalg.solve(H, X.T @ (y - p))
    return b, np.sqrt(np.diag(np.linalg.inv(H)))


# Les vrais taux : l'Algérie par groupe et par année ; les pays en 2024, avec le PIB par habitant.
TAUX = {l[0]: np.array(l[1:], float) / 100 for l in list(csv.reader(open("comptes_algerie.csv", encoding="utf-8")))[1:]}
P = list(csv.DictReader(open("comptes_pays.csv", encoding="utf-8")))
CODE = [l["code"] for l in P]
PIB, COMPTE, FEMMES, HOMMES = (np.array([float(l[k]) for l in P]) for k in ("pib", "compte", "femmes", "hommes"))
LX, Y, ALG = np.log(PIB), COMPTE / 100, CODE.index("DZA")


# Un petit réseau : une entrée, trois neurones tanh, une sortie en logit ; descente de gradient sur la même perte que le neurone.
def reseau(x, y, graine, pas=4000, taux=0.5):
    m, e = np.mean(x), np.std(x)
    z, w, n = (x - m) / e, 0.5 * normales(uniformes(graine, 10)), len(y)
    a, b, v, d = w[0:3], w[3:6], w[6:9], w[9]
    for _ in range(pas):
        H = np.tanh(np.outer(z, a) + b)
        g = (s(H @ v + d) - y) / n
        D = (1 - H**2) * np.outer(g, v)
        a, b, v, d = a - taux * (z @ D), b - taux * D.sum(0), v - taux * (g @ H), d - taux * g.sum()
    return lambda x: s(np.tanh(np.outer((x - m) / e, a) + b) @ v + d)


# À la main : dix hommes, cinq comptes ; dix femmes, deux comptes. Puis les vrais taux de l'Algérie en 2024.
def partie1():
    for nom, h, w in (("exemple", 0.5, 0.2), ("Algérie 2024", TAUX["hommes"][4], TAUX["femmes"][4])):
        print(f"{nom} : part {f(h, 4)} et {f(w, 4)} ; cote {f(cote(h), 3)} et {f(cote(w), 3)} ; logit {f(logit(h), 3)} et {f(logit(w), 3)} ; rapport des cotes {f(cote(h) / cote(w))} ; écart des logits {f(logit(h) - logit(w), 3)}")


# L'Algérie depuis 2011 : deux façons de mesurer l'écart ; et la baisse de 2024 dépasse-t-elle le hasard de l'enquête ?
def partie2():
    for g in TAUX:
        print(f"{g} : {ligne(100 * TAUX[g], 1)}")
    h, w = TAUX["hommes"], TAUX["femmes"]
    print("écart en points :", ligne(100 * (h - w), 1))
    print("rapport des cotes :", ligne(cote(h) / cote(w)))
    p = TAUX["ensemble"][3:]
    e = np.sqrt(p * (1 - p) / 1000)
    d = p[0] - p[1]
    z = d / np.sqrt(np.sum(e**2))
    print(f"2021 puis 2024 : {ligne(100 * p, 1)} ; erreurs types {ligne(100 * e)} (1 000 personnes) ; baisse {f(100 * d, 1)} points, soit {f(z, 1)} erreurs types")
    print("la baisse resterait établie tant que le sondage ne multiplie pas la variance par plus de", f((z / 1.96)**2, 1))


# Le neurone apprend l'exemple de la partie 1 : vingt personnes, une seule entrée (1 : homme).
def partie3():
    X = np.column_stack([np.ones(20), np.repeat([1, 0], 10)])
    y = np.array([1] * 5 + [0] * 5 + [1] * 2 + [0] * 8)
    b, e = neurone(X, y, 25, True)
    print(f"à la fin : {ligne(b, 4)} ; erreurs types {ligne(e, 3)} ; à la main {ligne([logit(0.2), logit(0.5) - logit(0.2)], 4)}")


# Les pays : un neurone et une droite, avec le PIB par habitant pour seule entrée.
def partie4():
    X = np.column_stack([np.ones(len(P)), LX])
    b, d = neurone(X, Y)[0], np.linalg.lstsq(X, Y, rcond=None)[0]
    p, q = s(X @ b), X @ d
    r = Y - p
    print(f"{len(P)} pays ; neurone : {ligne(b, 3)} ; droite : {ligne(d, 3)}")
    print(f"prévisions de la droite au-dessus de 100 % : {np.sum(q > 1)} ; du neurone : {np.sum(p > 1)}")
    print("un PIB deux fois plus grand multiplie la cote par", f(2**b[1]))
    print(f"erreur moyenne, en points : neurone {f(100 * np.mean(abs(r)), 1)} ; droite {f(100 * np.mean(abs(Y - q)), 1)} ; sans PIB {f(100 * np.mean(abs(Y - np.mean(Y))), 1)}")
    o = np.argsort(r)
    print(f"Algérie : attendu {f(100 * p[ALG], 1)} %, observé {f(100 * Y[ALG], 1)} % ; écart {f(100 * r[ALG], 1)} points, rang {list(o).index(ALG) + 1} sur {len(P)}")
    print("les plus en dessous :", ", ".join(f"{CODE[i]} {f(100 * r[i], 0)}" for i in o[:8]))
    print("les plus au-dessus :", ", ".join(f"{CODE[i]} {f(100 * r[i], 0)}" for i in o[::-1][:8]))


# Une couche cachée aide-t-elle ? Dix groupes de pays ; chaque groupe est prévu par un modèle qui ne l'a jamais vu.
def partie5():
    n = len(P)
    g = np.empty(n, int)
    g[np.argsort(uniformes(615, n))] = np.arange(n) % 10
    R = np.zeros((n, 4))
    for k in range(10):
        a, t = g != k, g == k
        x = LX - np.mean(LX[a])
        un = np.ones(n)
        X1, X2 = np.column_stack([un, x]), np.column_stack([un, x, x**2])
        R[t, 0] = np.mean(Y[a])
        R[t, 1] = s(X1[t] @ neurone(X1[a], Y[a])[0])
        R[t, 2] = s(X2[t] @ neurone(X2[a], Y[a])[0])
        R[t, 3] = np.mean([reseau(LX[a], Y[a], h)(LX[t]) for h in (61, 62, 63)], axis=0)
    E = 100 * abs(Y[:, None] - R)
    for j, nom in enumerate(("sans PIB", "neurone", "neurone et carré", "réseau (3 départs)")):
        d = E[:, j] - E[:, 1]
        print(f"{nom} : erreur moyenne {f(np.mean(E[:, j]))} points" + ("" if j == 1 else f" ; écart au neurone {f(np.mean(d))}, erreur type {f(np.std(d, ddof=1) / np.sqrt(n))}"))
    print("Algérie, prévue sans l'avoir vue :", ligne(100 * R[ALG], 1))


# L'écart entre les hommes et les femmes, dans chaque pays.
def partie6():
    d = HOMMES - FEMMES
    print("écart en points, les dix plus grands :", ", ".join(f"{CODE[i]} {f(d[i], 1)}" for i in np.argsort(-d, kind="stable")[:10]))
    print(f"écart médian : {f(np.median(d), 1)} points ; pays où les femmes sont devant : {np.sum(d < 0)} sur {len(P)}")
    print("lien entre l'écart et le log du PIB :", f(np.corrcoef(d, LX)[0, 1]))
    print("nos voisins :", ", ".join(f"{c} {f(d[CODE.index(c)], 1)}" for c in ("DZA", "TUN", "MAR", "EGY", "LBY", "MRT", "FRA")))
    k = (HOMMES < 100) & (FEMMES < 100)
    q = np.zeros(len(P))
    q[k] = cote(HOMMES[k] / 100) / cote(FEMMES[k] / 100)
    print("rapport des cotes, les six plus grands :", ", ".join(f"{CODE[i]} {f(q[i], 1)}" for i in np.argsort(-q, kind="stable")[:6]), "; médian", f(np.median(q[k])))


# Deux mondes fabriqués donnent les vrais taux de 2024. Monde A : seul le sexe compte. Monde B : seul le travail compte.
def partie7():
    h, w = TAUX["hommes"][4], TAUX["femmes"][4]
    e = (h - w) / (0.65 - 0.15)
    nt = w - 0.15 * e
    print(f"monde A : homme {f(h, 3)}, femme {f(w, 3)}, avec ou sans travail")
    print(f"monde B : avec un travail {f(nt + e, 3)}, sans travail {f(nt, 3)}, homme ou femme ; 65 % des hommes et 15 % des femmes travaillent (inventé)")
    print(f"si 40 % des femmes travaillaient : monde A {f(100 * w, 1)} % de femmes avec un compte ; monde B {f(100 * (nt + 0.40 * e), 1)} %")
    n = 1007
    for m, graine in (("A", 617), ("B", 618)):
        u = uniformes(graine, 3 * n).reshape(n, 3)
        H = u[:, 0] < 0.5
        W = u[:, 1] < np.where(H, 0.65, 0.15)
        y = (u[:, 2] < (np.where(H, h, w) if m == "A" else nt + e * W)).astype(float)
        a, ea = neurone(np.column_stack([np.ones(n), H]), y)
        b, eb = neurone(np.column_stack([np.ones(n), H, W]), y)
        print(f"monde {m}, 1 007 personnes : hommes {f(100 * np.mean(y[H]), 1)} %, femmes {f(100 * np.mean(y[~H]), 1)} % ; sexe seul {f(a[1])} ({f(ea[1])}) ; avec le travail : sexe {f(b[1])} ({f(eb[1])}), travail {f(b[2])} ({f(eb[2])})")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    for k in [int(a) for a in sys.argv[1:]] or range(1, 8):
        print(f"--- partie {k}")
        PARTIES[k - 1]()
