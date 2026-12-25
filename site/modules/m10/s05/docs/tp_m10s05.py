# ============================================================================================
#  Module 10, séance 10.5 — Le modèle vieillit
#  Une alarme qui additionne les surprises (Page, 1954) : son délai, ses fausses alertes, puis les prix d'Alger de 2011 à 2026
#  Partie 1 : nombres inventés ; 2 : tirages au hasard ; 3, 4, 6, 7 : prix d'Alger RÉELS ; 5 : surprises réelles, tirées au sort
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m10s05.py        toutes les parties (quelques secondes) ;   python tp_m10s05.py 4    une seule partie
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


# L'alarme : on additionne les surprises z, moins une marge ; jamais sous zéro ; elle sonne au-dessus du seuil, puis repart de zéro.
def alarme(z, seuil=4.0, marge=0.5):
    S, debut, somme, sonne = 0.0, 0, [], []
    for t, x in enumerate(z):
        S = max(0.0, S + x - marge)
        somme.append(S)
        if S == 0:
            debut = t + 1
        if S > seuil:
            sonne.append((debut, t))
            S, debut = 0.0, t + 1
    return np.array(somme), sonne


# Les hausses des prix d'un mois à l'autre, en %, à Alger.
L = list(csv.DictReader(open("ipc_alger_2002_2026.csv", encoding="utf-8")))
PRIX = np.array([float(l["indice"]) for l in L])
DATES = [l["date"] for l in L][1:]
H = 100 * (PRIX[1:] / PRIX[:-1] - 1)


# Le modèle gelé : la hausse moyenne de chaque mois de l'année, apprise jusqu'à « fin » ; puis les surprises de tous les mois.
def geler(fin="2010-12"):
    n = DATES.index(fin) + 1
    m = np.array([np.mean(H[:n][np.arange(n) % 12 == k]) for k in range(12)])
    e = H - m[np.arange(len(H)) % 12]
    return n, e, np.sqrt(np.sum(e[:n] ** 2) / (n - 12))


# Une moyenne et son erreur type, quand les périodes se chevauchent (Newey et West, m retards ; séance 10.4).
def erreur_type(d, m):
    n, x = len(d), d - d.mean()
    v = np.sum(x * x) + 2 * sum((1 - k / (m + 1)) * np.sum(x[k:] * x[:-k]) for k in range(1, m + 1))
    return np.sqrt(v) / n


# Le niveau à ajouter au modèle gelé, au mois t, selon la façon de réapprendre.
def niveau(facon, e, sonne, t):
    if facon == "gelé":
        return 0.0
    if facon == "tout le passé":
        return e[:t + 1].mean()
    if facon == "depuis l'alarme":
        a = [d for d, b in sonne if b <= t]
        return e[a[-1]:t + 1].mean() if a else 0.0
    return e[t + 1 - int(facon.split()[0]):t + 1].mean()


# À la main : sept surprises, en écarts types. Marge 0.5, seuil 4.
def partie1():
    z = np.array([0.2, 1.1, -0.4, 1.5, 1.9, 0.8, 2.2])
    somme, sonne = alarme(z)
    print(f"surprises : {ligne(z, 1)}")
    print(f"sommes    : {ligne(somme, 1)}")
    print(f"l'alarme sonne au mois {sonne[0][1] + 1} ; le changement aurait commencé au mois {sonne[0][0] + 1}")


# 200 000 mois tirés au hasard : combien de temps entre deux fausses alertes ? Et quel délai quand tout monte d'un écart type ?
def partie2():
    z = normales(uniformes(1050, 200000))
    for s in (2, 3, 4, 5, 6):
        a, b = alarme(z, s)[1], alarme(z + 1, s)[1]
        c = np.mean([len(alarme(z[190 * i:190 * i + 190], s)[1]) > 0 for i in range(1000)])
        print(f"seuil {s} : une fausse alerte tous les {f(200000 / len(a), 0)} mois ; délai {f(200000 / len(b), 1)} mois ; au moins une fausse alerte en 190 mois : {f(100 * c, 0)} %")
    for s in (2, 2.75):
        print(f"un seul mois au-dessus de {f(s)} : une fausse alerte tous les {f(1 / np.mean(z > s), 0)} mois ; délai {f(1 / np.mean(z + 1 > s), 1)} mois")


def partie3():
    n, e, s = geler()
    r = e[:n]
    print(f"appris : {DATES[0]} à {DATES[n - 1]}, {n} mois ; surveillé : {DATES[n]} à {DATES[-1]}, {len(H) - n} mois")
    print(f"surprises apprises : écart type {f(s)} ; lien d'un mois à l'autre {f(np.corrcoef(r[1:], r[:-1])[0, 1])} ; la plus forte {f(r.max() / s, 1)} écarts types")
    print("surprise moyenne par année : " + ", ".join(f"{a} {f(np.mean([x for x, d in zip(e, DATES) if d[:4] == str(a)]))}" for a in range(2011, 2027)))


# L'alarme sur les vrais prix ; à côté, la hausse des prix sur douze mois, le jour où elle sonne.
def partie4():
    n, e, s = geler()
    z = e[n:] / s
    for a, b in alarme(z)[1]:
        t = n + b
        print(f"alarme en {DATES[t]} ; début estimé {DATES[n + a]} ({b - a + 1} mois) ; surprise moyenne {f(e[n + a:t + 1].mean())} point par mois ; hausse des prix sur douze mois {f(100 * (PRIX[t + 1] / PRIX[t - 11] - 1), 1)} %")
    print("mois au-dessus de 2 écarts types : " + ", ".join(DATES[n + i] for i in range(len(z)) if z[i] > 2))


# Un monde où rien ne change : 1 000 histoires de 190 mois, faites de surprises apprises, tirées au sort avec remise.
def partie5():
    n, e, s = geler()
    u = uniformes(1055, 190000)
    z = e[:n][np.floor(u * n).astype(int)] / s
    k = np.array([len(alarme(z[190 * i:190 * i + 190])[1]) for i in range(1000)])
    print("nombre d'alarmes en 190 mois sans changement : " + " ; ".join(f"{j} : {f(100 * np.mean(k == j), 1)} %" for j in range(4)) + f" ; 4 ou plus : {f(100 * np.mean(k >= 4), 1)} %")


# Que faire après l'alarme ? Prévoir la somme des h hausses qui viennent, avec cinq façons de réapprendre le niveau.
def partie6():
    n, e, s = geler()
    sonne = [(n + a, n + b) for a, b in alarme(e[n:] / s)[1]]
    for h in (3, 12):
        T = range(n - 1, len(H) - h)
        vrai = np.array([e[t + 1:t + 1 + h].sum() for t in T])
        for facon in ("gelé", "tout le passé", "60 derniers mois", "12 derniers mois", "depuis l'alarme"):
            x = vrai - np.array([h * niveau(facon, e, sonne, t) for t in T])
            if facon == "gelé":
                g = x
            d = x ** 2 - g ** 2
            suite = "" if facon == "gelé" else f" ; écart au gelé / erreur type {f(d.mean() / erreur_type(d, 2 * h), 1)}"
            print(f"{h} mois, {facon} : {len(x)} essais ; erreur moyenne {f(x.mean())} ; racine de l'erreur carrée {f(np.sqrt(np.mean(x ** 2)))}{suite}")


# Nos deux choix, la date du gel et le seuil : changent-ils les alarmes ?
def partie7():
    for fin, seuil in (("2010-12", 3), ("2010-12", 5), ("2010-12", 6), ("2006-12", 4), ("2008-12", 4), ("2011-12", 4)):
        n, e, s = geler(fin)
        print(f"gelé en {fin}, seuil {seuil} : " + ", ".join(DATES[n + b] for a, b in alarme(e[n:] / s, seuil)[1]))


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
