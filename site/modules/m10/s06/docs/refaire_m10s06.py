# Séance 10.6 — Refaire le mémoire : calculer tous les nombres, remplir les trous de modele_memoire.txt, écrire memoire.md
#  python refaire_m10s06.py        (dans le dossier de tp_m10s06.py, credit.csv et modele_memoire.txt ; quelques secondes)
import hashlib
import numpy as np
from tp_m10s06 import APP, EXA, FAMILLE, MAUVAIS, SEUIL, X, aire, chance, f, lire, logit, reduire, reseau, resultats


def fr(v, k=0):
    return "$" + f(v, k).replace(".", "{,}") + "$"


y, g, z = MAUVAIS[EXA], FAMILLE[EXA], MAUVAIS[APP] * 1.0
A, B = reduire(X[APP], X[APP]), reduire(X[APP], X[EXA])
r = chance(logit(A, z), B) > SEUIL
a, b = r[(g == "célibataire") & ~y], r[(g == "marié") & ~y]
n = np.array([aire(reseau(A, z, B, 1060 + 97 * i), y) for i in range(20)])
N = {k: fr(*t) for k, t in resultats().items()}
N.update(md5=hashlib.md5(lire("credit.csv")).hexdigest(), mauvais=fr(100 * MAUVAIS.mean(), 1), appris=fr(len(z)), seuil=fr(100 * SEUIL), reperes=fr(100 * r[y].mean(), 1),
         ecart=fr(100 * (a.mean() - b.mean()), 1), se=fr(100 * np.sqrt(a.var() / len(a) + b.var() / len(b)), 1), reseau_min=fr(n.min(), 3), reseau_max=fr(n.max(), 3), reseau_moy=fr(n.mean(), 3))
t = open("modele_memoire.txt", encoding="utf-8").read()
for k in N:
    t = t.replace("{{" + k + "}}", N[k])
assert "{{" not in t  # un trou oublié arrête le programme
open("memoire.md", "w", encoding="utf-8").write(t)
print(f"memoire.md : {len(N)} nombres écrits, aucun trou oublié")
