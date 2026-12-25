# ============================================================================================
#  Module 9, séance 9.3 — Un espace où l'on peut tirer au sort
#  Tirer un code au hasard et le décoder : l'autoencodeur simple, puis l'autoencodeur variationnel ; deux juges pour noter les images inventées
#  Partie 1 : nombres inventés ; 2 à 6 : images RÉELLES (Fashion-MNIST) et images FABRIQUÉES ; 7 : salaires RÉELS (CPS 1988) et FABRIQUÉS
#  Hicham Kebieche — Université de Béjaïa          Python : NumPy
#  python tp_m9s03.py        toutes les parties (une demi-minute) ;   python tp_m9s03.py 3    une seule partie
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


# Les images de la séance 7.1 : 12 000 articles de mode. On réduit 28 x 28 points à 14 x 14, en faisant la moyenne de quatre points voisins.
octets = np.frombuffer(gzip.open("articles.gz").read(), np.uint8).reshape(12000, 785)
ARTICLE, GRAND = octets[:, 0].astype(int), octets[:, 1:] / 255
IMAGES = GRAND.reshape(12000, 14, 2, 14, 2).mean((2, 4)).reshape(12000, 196)
APP, TEST = IMAGES[:6000], IMAGES[8000:]  # 6 000 images pour apprendre, 4 000 jamais vues


# La part gardée : 1 moins l'erreur de reconstruction, divisée par la dispersion autour de l'image moyenne.
def part(X, R, m):
    return 1 - np.sum((X - R)**2) / np.sum((X - m)**2)


# Les composantes principales : les d directions qui gardent le plus. Résumer : projeter ; reconstruire : revenir.
def composantes(A, d):
    m = A.mean(0)
    C = (A - m).T @ (A - m)
    return m, np.linalg.eigh(C)[1][:, ::-1][:, :d]


def projeter(X, m, V):
    return m + (X - m) @ V @ V.T


# Le réseau : x -> H neurones -> un centre u et une largeur l (logarithme de la variance) -> un tirage z -> H neurones -> la copie.
def centre_largeur(X, m, W):
    s = np.tanh((X - m) @ W[0] + W[1]) @ W[2] + W[3]
    return s[:, :s.shape[1] // 2], s[:, s.shape[1] // 2:]


def decoder(z, m, W):
    return m + np.tanh(z @ W[4] + W[5]) @ W[6] + W[7]


# Apprendre : erreur de la copie + beta x prix du code. Avec beta = 0, aucun tirage : c'est l'autoencodeur simple de la séance 9.1.
def apprendre(A, d, graine, beta, H=64, tours=3000, lot=64, pas=0.005):
    m, (n, p) = A.mean(0), A.shape
    g, W = normales(uniformes(graine, 2 * H * (p + 2 * d) + H * d)), []
    for a, b in ((p, H), (H, 2 * d), (d, H), (H, p)):
        W += [g[:a * b].reshape(a, b) / np.sqrt(a), np.zeros(b)]
        g = g[a * b:]
    U = np.floor(n * uniformes(graine + 500000, lot * tours)).astype(int).reshape(tours, lot)
    E = normales(uniformes(graine + 900000, lot * tours * d)).reshape(tours, lot, d) if beta > 0 else np.zeros((tours, lot, d))
    M, V = [0 * w for w in W], [0 * w for w in W]
    for i in range(tours):
        x = A[U[i]] - m
        h = np.tanh(x @ W[0] + W[1])
        s = h @ W[2] + W[3]
        u, l = s[:, :d], s[:, d:]
        z = u + np.exp(l / 2) * E[i]
        k = np.tanh(z @ W[4] + W[5])
        e = 2 * (k @ W[6] + W[7] - x) / lot  # la rétropropagation, de la sortie vers l'entrée
        f3 = (e @ W[6].T) * (1 - k**2)
        dz = f3 @ W[4].T
        ds = np.column_stack([dz + beta * u / lot, dz * np.exp(l / 2) * E[i] / 2 + beta * (np.exp(l) - 1) / (2 * lot)])
        f1 = (ds @ W[2].T) * (1 - h**2)
        for j, G in enumerate((x.T @ f1, f1.sum(0), h.T @ ds, ds.sum(0), z.T @ f3, f3.sum(0), k.T @ e, e.sum(0))):
            M[j], V[j] = 0.9 * M[j] + 0.1 * G, 0.999 * V[j] + 0.001 * G**2
            W[j] = W[j] - pas * (1 - i / tours) * (M[j] / (1 - 0.9**(i + 1))) / (np.sqrt(V[j] / (1 - 0.999**(i + 1))) + 1e-8)
    return m, W


# Le prix d'un code : nul si le centre vaut 0 et la largeur 1 ; il monte quand le code s'éloigne, ou devient trop précis.
def prix(u, l):
    return np.sum(u**2 + np.exp(l) - 1 - l, 1) / 2


# Tirer n codes : dans la loi normale simple, ou dans une loi normale qui a la forme du nuage des codes Z.
def tirer(n, d, graine, Z=None):
    e = normales(uniformes(graine, n * d)).reshape(n, d)
    if Z is None:
        return e
    return Z.mean(0) + e @ np.linalg.cholesky((Z - Z.mean(0)).T @ (Z - Z.mean(0)) / len(Z)).T


# Deux juges. L'énergie : 2 x distance moyenne vrai-faux, moins les distances moyennes vrai-vrai et faux-faux (0 : mêmes lois).
def distances(A, B):
    return np.sqrt(np.maximum(np.sum(A**2, 1)[:, None] + np.sum(B**2, 1)[None] - 2 * A @ B.T, 0))


def energie(F, R):
    def dedans(A):
        D = distances(A, A)
        return (D.sum() - np.trace(D)) / (len(A) * (len(A) - 1))
    return 2 * distances(F, R).mean() - dedans(F) - dedans(R)


# Le voisin : on mélange vrais et faux ; le plus proche voisin est-il du même camp ? (50 % : impossible à distinguer ; 100 % : toujours).
def voisin(F, R, n=700):
    X, y = np.vstack([F[:n], R[:n]]), np.repeat([0, 1], n)
    D = distances(X, X) + np.diag(np.full(2 * n, 1e9))
    return 100 * np.mean(y[np.argmin(D, 1)] == y)


VRAIES = TEST[:1500]  # les vraies images auxquelles on compare
MEMOIRE = {}


def reseau(d, beta, depart=0):
    if (d, beta, depart) not in MEMOIRE:
        MEMOIRE[(d, beta, depart)] = apprendre(APP, d, 930000 + 1009 * d + round(1000 * beta) + 77003 * depart, beta)
    return MEMOIRE[(d, beta, depart)]


def noter(nom, F):
    print(f"{nom} : énergie {f(energie(F, VRAIES), 3)}, voisin {f(voisin(F, VRAIES), 0)} %")


def partie1():
    print(f"tirer un code : centre 1, largeur 0.5, hasard -0.4 : {f(1 - 0.5 * 0.4, 1)}")
    for u, s in ((0, 1), (1, 1), (0, 0.5), (1, 0.5)):
        print(f"prix du code, centre {u}, largeur {f(s, 1)} : {f(prix(np.array([[u]]), np.array([[2 * np.log(s)]]))[0], 3)}")
    v, w = np.array([[0.0], [2]]), np.array([[4.0], [6]])
    print(f"énergie, vrais 0 et 2, faux 4 et 6 : 2 x {f(distances(w, v).mean(), 0)} - 2 - 2 = {f(energie(w, v), 0)}")


# L'autoencodeur simple : ses codes ne suivent pas la loi normale simple. Que devient un code tiré au hasard ?
def partie2():
    print("deux lots de vraies images :")
    noter("vraies", TEST[1500:3000])
    for d in (2, 8):
        m, W = reseau(d, 0)
        Z = centre_largeur(APP, m, W)[0]
        R = decoder(centre_largeur(TEST, m, W)[0], m, W)
        print(f"code de {d} nombres : part gardée {f(100 * part(TEST, R, m), 1)} % ; moyennes de {f(Z.mean(0).min(), 1)} à {f(Z.mean(0).max(), 1)}, écarts types de {f(Z.std(0).min(), 1)} à {f(Z.std(0).max(), 1)}")
        noter("   tirage simple", decoder(tirer(1500, d, 931000 + d), m, W))
        noter("   tirage à la forme du nuage", decoder(tirer(1500, d, 931000 + d, Z), m, W))


# L'autoencodeur variationnel : le prix range les codes autour de zéro ; on tire dans la loi normale simple.
def partie3():
    for d in (2, 8):
        m, W = reseau(d, 0.1)
        Z = centre_largeur(APP, m, W)[0]
        R = decoder(centre_largeur(TEST, m, W)[0], m, W)
        print(f"code de {d} nombres : part gardée {f(100 * part(TEST, R, m), 1)} % ; moyennes de {f(Z.mean(0).min(), 1)} à {f(Z.mean(0).max(), 1)}, écarts types de {f(Z.std(0).min(), 1)} à {f(Z.std(0).max(), 1)}")
        noter("   tirage simple", decoder(tirer(1500, d, 931000 + d), m, W))
    print("tirage simple, trois départs : énergie")
    for d in (2, 8):
        for nom, beta in (("autoencodeur simple", 0), ("variationnel", 0.1)):
            print(f"   {d} nombres, {nom} : {ligne([energie(decoder(tirer(1500, d, 931000 + d), *reseau(d, beta, k)), VRAIES) for k in range(3)], 3)}")


# Une méthode sans réseau : composantes principales, et tirage à la forme du nuage.
def partie4():
    for d in (2, 8, 32):
        m, V = composantes(APP, d)
        V = V * np.sign((V**3).sum(0))  # le signe d'une composante est arbitraire : on le fixe
        noter(f"{d} composantes, forme du nuage", m + tirer(1500, d, 931000 + d, (APP - m) @ V) @ V.T)


# Le bouton beta : copier fidèlement, ou bien ranger les codes ?
def partie5():
    for beta in (0.01, 0.1, 0.5, 2):
        m, W = reseau(8, beta)
        u, l = centre_largeur(TEST, m, W)
        F = decoder(tirer(1500, 8, 931008), m, W)
        print(f"beta {beta} : part gardée {f(100 * part(TEST, decoder(u, m, W), m), 1)} %, prix {f(prix(u, l).mean(), 1)}, nombres utiles {np.sum(u.std(0) > 0.1)} sur 8 ; énergie {f(energie(F, VRAIES), 3)}, voisin {f(voisin(F, VRAIES), 0)} %")


# Marcher entre deux photos : le milieu de deux codes donne-t-il une image qui ressemble à une vraie ?
def partie6():
    A, B = TEST[:500], TEST[500:1000]
    print(f"milieu des images, point par point : distance à la plus proche vraie photo {f(distances((A + B) / 2, APP).min(1).mean())}")
    for nom, beta in (("autoencodeur simple", 0), ("variationnel", 0.1)):
        m, W = reseau(8, beta)
        a, b = centre_largeur(A, m, W)[0], centre_largeur(B, m, W)[0]
        print(f"{nom} : milieu des codes {f(distances(decoder((a + b) / 2, m, W), APP).min(1).mean())} ; copies des deux photos {f(distances(decoder(a, m, W), APP).min(1).mean())}")


# Les salaires de la séance 9.4 : log du salaire, études, expérience. Le décodeur donne une moyenne ; il faut lui rajouter un bruit.
def partie7():
    with open("cps1988.csv", encoding="utf-8") as h:
        D = np.array([[np.log(float(l["wage"])), float(l["education"]), float(l["experience"])] for l in csv.DictReader(h)])
    D = D[np.argsort(uniformes(940001, len(D)))]
    A, B = D[:20000], D[20000:]
    m, s = A.mean(0), np.sqrt(((A - A.mean(0))**2).mean(0))
    Z = (A - m) / s

    def mincer(F):
        X = np.column_stack([np.ones(len(F)), F[:, 1], F[:, 2], F[:, 2]**2 / 100])
        return ligne(np.linalg.solve(X.T @ X, X.T @ F[:, 0])[1:], 3)

    c, W = apprendre(Z, 2, 937001, 0.1, H=48, tours=4000, lot=256, pas=0.01)
    u, l = centre_largeur(Z, c, W)
    r = np.sqrt(((Z - decoder(u + np.exp(l / 2) * tirer(20000, 2, 937101), c, W))**2).mean(0))
    F = decoder(tirer(8156, 2, 937201), c, W)
    N = r * normales(uniformes(937301, 3 * 8156)).reshape(-1, 3)
    print(f"vrais salariés, jamais vus : {mincer(B)}")
    print(f"variationnel, sans bruit : {mincer(m + s * F)} ; écart type du salaire {f((s * F)[:, 0].std())} contre {f(B[:, 0].std())}")
    print(f"variationnel, avec bruit : {mincer(m + s * (F + N))} ; écart type du salaire {f((s * (F + N))[:, 0].std())} ; bruit {ligne(r)}")


PARTIES = [partie1, partie2, partie3, partie4, partie5, partie6, partie7]
if __name__ == "__main__":
    choix = [int(a) for a in sys.argv[1:]] or range(1, 8)
    for k in choix:
        print(f"--- partie {k}")
        PARTIES[k - 1]()
