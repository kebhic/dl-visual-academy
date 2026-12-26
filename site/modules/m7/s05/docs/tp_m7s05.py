# ============================================================================================
#  Module 7, séance 7.5 — L'Algérie la nuit
#  Une belle image n'est pas une mesure ; puis la lumière de 69 wilayas, chaque année de 2012 à 2025, vue par un satellite
#  Partie 1 : nombres inventés ; 2 : image RÉELLE de la NASA ; 3 à 7 : mesures RÉELLES (NASA Black Marble, calcul par wilaya de data-dz)
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m7s05.py        toutes les parties (quelques secondes) ;   python tp_m7s05.py 4    une seule partie
# ============================================================================================
import csv
import sys
import numpy as np


def f(v, k=2):
    v = 0.0 if abs(v) < 0.5 * 10.0**-k else v
    return f"{v:.{k}f}"


def ligne(v, k=2):
    return " ".join(f(a, k) for a in v)


# Le contraste d'un point : sa valeur, moins la moyenne de ses voisins (à r points au plus). Au bord, on répète la dernière ligne.
def contraste(X, r=2):
    n, p = X.shape
    B, k = np.pad(X, r, mode="edge"), 2 * r + 1
    S = sum(B[a:a + n, b:b + p] for a in range(k) for b in range(k))
    return X - (S - X) / (k**2 - 1)


# L'image de la NASA, en trois couleurs : un point tous les 10 km environ. « algerie » vaut 1 à l'intérieur du pays.
def lire_image():
    L = np.loadtxt("nuit_algerie.csv", delimiter=",", skiprows=1)
    la, _, R, G, B, dz = (L[:, j].reshape(len(np.unique(L[:, 0])), -1) for j in range(6))
    return R, 0.299 * R + 0.587 * G + 0.114 * B, dz == 1, la > 34


# Les mesures : une ligne par wilaya, une colonne par année. HAB : zones habitées ; VIDE : zones sans habitants (torchères, sites isolés).
D = list(csv.DictReader(open("lumieres_wilayas.csv", encoding="utf-8")))
AN, NOM = np.arange(2012, 2026), [l["wilaya"] for l in D if l["annee"] == "2012"]
HAB, VIDE = (np.array([float(l[k]) for l in D]).reshape(14, 69).T for k in ("habitee", "vide"))


# Une droite et l'erreur type de sa pente (robuste : chaque wilaya a sa propre variance).
def pente(x, y):
    d, n = x - np.mean(x), len(x)
    b = np.sum(d * y) / np.sum(d**2)
    a = np.mean(y) - b * np.mean(x)
    return a, b, np.sqrt(np.sum(d**2 * (y - a - b * x)**2) * n / (n - 2)) / np.sum(d**2)


def liste(o, v, k=1):
    return ", ".join(f"{NOM[i]} {f(v[i], k)}" for i in o)


# À la main : une ville sur du sable sombre, puis du sable clair ; et la lumière totale de trois cellules.
def partie1():
    V, S = np.full((3, 3), 40), np.full((3, 3), 90)
    V[1, 1] = 90
    print(f"ville : point {V[1, 1]}, voisins {V[0, 0]}, contraste {f(contraste(V, 1)[1, 1], 0)} ; sable clair : point {S[1, 1]}, voisins {S[0, 0]}, contraste {f(contraste(S, 1)[1, 1], 0)}")
    r = np.array([25, 4, 0.5])
    print(f"lumière de trois cellules de 0.2 km2 : {ligne(r * 0.2, 1)} ; total {f(np.sum(r * 0.2), 1)} ; surface éclairée {f(0.2 * np.sum(r >= 1), 1)} km2")


# L'image : où est la clarté ? Et où sont les lumières, si l'on cherche des points plus rouges que leurs voisins ?
def partie2():
    R, C, dz, haut = lire_image()
    N, S = dz & haut, dz & ~haut
    print(f"{R.shape[0]} x {R.shape[1]} points, dont {dz.sum()} en Algérie ; nord (au-dessus de 34 degrés) : {f(100 * N.sum() / dz.sum(), 1)} % de la surface")
    print(f"clarté moyenne : nord {f(C[N].mean(), 1)}, sud {f(C[S].mean(), 1)} ; part de la clarté totale au sud : {f(100 * C[S].sum() / C[dz].sum(), 1)} %")
    K = contraste(R)
    for t in (10, 20, 30):
        print(f"contraste du rouge au-dessus de {t} : {np.sum(dz & (K > t))} points, dont {f(100 * np.sum(N & (K > t)) / np.sum(dz & (K > t)), 0)} % au nord")


# Le pays entier, année par année.
def partie3():
    h, v = HAB.sum(0), VIDE.sum(0)
    print("zones habitées, en milliers :", ligne(h / 1000, 1))
    print("zones sans habitants, en milliers :", ligne(v / 1000, 1))
    print("croissance annuelle des zones habitées, en % :", ligne(100 * (h[1:] / h[:-1] - 1), 1))
    print(f"2012 à 2025 : zones habitées {f(100 * (h[13] / h[0] - 1), 1)} %, soit {f(100 * ((h[13] / h[0])**(1 / 13) - 1), 1)} % par an ; zones sans habitants {f(100 * (v[13] / v[0] - 1), 1)} %")


# Les wilayas en 2025 : le classement, la concentration, et Béjaïa.
def partie4():
    x, x0 = HAB[:, 13], HAB[:, 0]
    o = np.argsort(-x)
    print("zones habitées, les dix premières :", liste(o[:10], 100 * x / x.sum()))
    print(f"part des dix premières : {f(100 * x[o[:10]].sum() / x.sum(), 1)} %, contre {f(100 * np.sort(x0)[-10:].sum() / x0.sum(), 1)} % en 2012")
    b = NOM.index("Béjaïa")
    print(f"Béjaïa : rang {np.sum(x > x[b]) + 1} en 2025, {np.sum(x0 > x0[b]) + 1} en 2012 ; croissance {f(100 * (x[b] / x0[b] - 1), 0)} %")
    y = x + VIDE[:, 13]
    print("avec les zones sans habitants, les cinq premières :", liste(np.argsort(-y)[:5], 100 * y / y.sum()))


# La lumière sans habitants : où est-elle ?
def partie5():
    v, v0 = VIDE[:, 13], VIDE[:, 0]
    print(f"part dans la lumière du pays : {f(100 * v0.sum() / (HAB[:, 0] + v0).sum(), 1)} % en 2012, {f(100 * v.sum() / (HAB[:, 13] + v).sum(), 1)} % en 2025")
    print("les cinq premières wilayas :", liste(np.argsort(-v)[:5], 100 * v / v.sum()))
    w = [NOM.index("Ouargla"), NOM.index("Illizi")]
    print(f"Ouargla et Illizi : {f(100 * v[w].sum() / v.sum(), 1)} % en 2025, {f(100 * v0[w].sum() / v0.sum(), 1)} % en 2012")
    for i in w:
        print(f"{NOM[i]}, zones sans habitants, en milliers :", ligne(VIDE[i] / 1000, 1))


# Les wilayas sombres rattrapent-elles les autres ? Croissance annuelle moyenne contre lumière de départ, en logarithmes.
def partie6():
    L = np.log(HAB)
    x, y, q = L[:, 0], 100 * (L[:, 13] - L[:, 0]) / 13, HAB[:, 13] / HAB[:, 0]
    o = np.argsort(-q)
    print("lumière multipliée par :", liste(o[:4], q), "...", liste(o[65:], q))
    a, b, e = pente(x, y)
    print(f"croissance selon le log de la lumière de 2012 : constante {f(a)}, pente {f(b)} ; erreur type {f(e)} ; R2 {f(np.corrcoef(x, y)[0, 1]**2)}")
    print(f"deux fois plus de lumière au départ : {f(b * np.log(2))} point de croissance par an")
    _, b, e = pente(x, 100 * (L[:, 13] - L[:, 1]) / 12)
    print(f"départ 2012, croissance mesurée de 2013 à 2025 : pente {f(b)}, erreur type {f(e)}")
    k = np.array([n not in ("Ouargla", "Illizi") for n in NOM])
    _, b, e = pente(x[k], y[k])
    print(f"sans Ouargla ni Illizi : pente {f(b)}, erreur type {f(e)}")
    print(f"écart type du log de la lumière : {f(np.std(x, ddof=1))} en 2012, {f(np.std(L[:, 13], ddof=1))} en 2025")


# Prévoir la lumière d'une wilaya un an à l'avance, de 2018 à 2025. Erreur en % (écart des logarithmes).
def partie7():
    L = np.log(HAB)
    A = []
    for t in range(6, 14):
        g = np.diff(L[:, :t], axis=1)
        s, m = g.mean(1), g.mean()
        A.append([np.mean(100 * abs(L[:, t] - L[:, t - 1] - c)) for c in (0, s, m, (s + m) / 2)])
    A = np.array(A)
    for j, nom in enumerate(("comme l'an dernier", "sa propre croissance passée", "la croissance passée de toutes", "moyenne des deux")):
        d = A[:, j] - A[:, 0]
        print(f"{nom} : erreur moyenne {f(A[:, j].mean())} %" + (f" ; écart {f(d.mean())}, erreur type par année {f(d.std(ddof=1) / np.sqrt(8))}" if j else ""))
    print("erreur par année, comme l'an dernier :", ligne(A[:, 0], 1))


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    for k in [int(a) for a in sys.argv[1:]] or range(1, 8):
        print(f"--- partie {k}")
        PARTIES[k - 1]()
