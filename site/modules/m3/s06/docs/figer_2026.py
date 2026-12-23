# Module 3, séance 3.6 — Figer les prévisions de 2026, avant de regarder 2026 (Python : NumPy, SciPy, PyTorch).
#
#     python figer_2026.py      écrit previsions_figees_2026.csv et erreurs_test_pistes.csv (environ une minute)
#
# Quatre modèles, estimés sur 2002-2025 avec les fonctions des séances 3.4 et 3.5 (tp_m3s04.py et tp_m3s05.py, à placer
# dans le même dossier). Les recettes sont celles de ces séances ; rien n'est réglé ici.
#   reference  AR saisonnier + Ramadan, deux retards, tous les mois connus
#   cases      MLP à 12 cases : estimation jusqu'en 2022, validation 2023-2025, meilleure graine de 3301 à 3305 (séance 3.4)
#   niveau     référence + la moitié de l'erreur moyenne à un mois de 2025 (séance 3.4)
#   hybride    référence + correction du petit réseau : même validation, meilleure graine de 3501 à 3505 (séance 3.5)
import numpy as np
import tp_m3s04 as S4
import tp_m3s05 as S5

pi, r, N = S4.pi, S4.r, S4.N
b = S4.mco(pi, r, True, N); FE = N - 36


def reference(hist):
    return S4.prevoir_ar(b, r, True, hist, 1)


g4 = S4.choisie("cases", FE); m4 = S4.entrainer("cases", g4, FE)
g5 = S5.retenue("A", N); m5 = S5.entrainer("A", g5, N)
niveau = 0.5 * np.mean([pi[t] - S4.prevoir_ar(b, r, True, pi[:t], 1) for t in range(N - 12, N)])


# Prévision itérée de l'hybride : chaque prévision corrigée sert de retard à la suivante.
def hybride():
    y = list(pi)
    for t in range(N, N + 12):
        X = np.array([[(y[t - 1] - S5.moments(pi)[0]) / S5.moments(pi)[1], (y[t - 2] - S5.moments(pi)[0]) / S5.moments(pi)[1], r[t + 1], r[t]]])
        y.append(reference(np.array(y)) + float(S5.correction("A", m5, X)[0]))
    return y[N:]


P = np.column_stack([[S4.prevoir_ar(b, r, True, pi, h) for h in range(1, 13)], [S4.prevoir("cases", m4[0], N, h) for h in range(1, 13)],
                     [S4.prevoir_ar(b, r, True, pi, h) + niveau for h in range(1, 13)], hybride()])
E0 = S4.erreurs("croissante"); X = S5.entrees(pi, S5.TEST)
T = np.column_stack([E0, S4.erreurs("cases_c"), S4.erreurs_corrigees(0.5, 1), E0 - S5.corrections("A", X)])
if __name__ == "__main__":
    print(f"graines : cases {g4} (pas {m4[1]}), hybride {g5} (pas {m5['pas']}) ; correction de niveau {niveau:.4f}")
    for nom, A, dates in (("previsions_figees_2026.csv", P, [f"2026-{h:02d}" for h in range(1, 13)]),
                          ("erreurs_test_pistes.csv", T, [f"{2021 + j // 12}-{j % 12 + 1:02d}" for j in range(60)])):
        with open(nom, "w", encoding="utf-8", newline="\n") as s:
            s.write("date,reference,cases,niveau,hybride\n" + "".join(d + "," + ",".join(f"{v:.4f}" for v in l) + "\n" for d, l in zip(dates, A)))
        print(nom, ": écrit")
