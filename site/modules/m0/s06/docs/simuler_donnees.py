"""Crée menages_fictifs.csv : 600 ménages FICTIFS (données simulées, aucune valeur réelle).
C = 5 + 9 racine(R) + 2,5 T - 0,008 (A - 50)^2 + bruit N(0 ; 4^2).
Les lignes sont rangées dans l'ordre : 360 entraînement, 120 validation, 120 test."""
import numpy as np

rng = np.random.default_rng(7); N = 600
R = np.clip(np.exp(rng.normal(np.log(70), 0.55, N)), 20, 200)
T = rng.integers(1, 7, N).astype(float); A = rng.uniform(25, 75, N)
C = 5 + 9 * np.sqrt(R) + 2.5 * T - 0.008 * (A - 50) ** 2 + rng.normal(0, 4, N)
ordre = rng.permutation(N)
with open("menages_fictifs.csv", "w", encoding="utf8") as f:
    f.write("R,T,A,C,jeu\n")
    for k, i in enumerate(ordre):
        jeu = "entrainement" if k < 360 else ("validation" if k < 480 else "test")
        f.write(f"{R[i]:.17g},{T[i]:.0f},{A[i]:.17g},{C[i]:.17g},{jeu}\n")
