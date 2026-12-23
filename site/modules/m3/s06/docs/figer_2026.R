# Module 3, séance 3.6 — Figer les prévisions de 2026, avant de regarder 2026 (R de base).
#
#     Rscript figer_2026.R      écrit previsions_figees_2026.csv et erreurs_test_pistes.csv (environ deux minutes)
#
# Quatre modèles, estimés sur 2002-2025 avec les fonctions des séances 3.4 et 3.5 (tp_m3s04.R et tp_m3s05.R, à placer
# dans le même dossier). Les recettes sont celles de ces séances ; rien n'est réglé ici.
#   reference  AR saisonnier + Ramadan, deux retards, tous les mois connus
#   cases      MLP à 12 cases : estimation jusqu'en 2022, validation 2023-2025, meilleure graine de 3301 à 3305 (séance 3.4)
#   niveau     référence + la moitié de l'erreur moyenne à un mois de 2025 (séance 3.4)
#   hybride    référence + correction du petit réseau : même validation, meilleure graine de 3501 à 3505 (séance 3.5)
S4 <- new.env(); sys.source("tp_m3s04.R", S4); S5 <- new.env(); sys.source("tp_m3s05.R", S5)
x <- S4$pi; r <- S4$r; N <- S4$N; b <- S4$mco(x, r, TRUE, N); FE <- N - 36
g4 <- S4$choisie("cases", FE); m4 <- S4$entrainer("cases", g4, FE)
g5 <- S5$retenue("A", N); m5 <- S5$entrainer("A", g5, N)
niveau <- 0.5 * mean(sapply((N - 11):N, function(t) x[t] - S4$prevoir_ar(b, r, TRUE, x[1:(t - 1)], 1)))

# Prévision itérée de l'hybride : chaque prévision corrigée sert de retard à la suivante.
hybride <- function() {
  y <- x; m <- S5$mu0(x); s <- S5$sd0(x)
  for (t in N + 1:12) {
    X <- matrix(c((y[t - 1] - m) / s, (y[t - 2] - m) / s, r[t + 1], r[t]), 1)
    y <- c(y, S4$prevoir_ar(b, r, TRUE, y, 1) + S5$correction("A", m5, X))
  }
  y[N + 1:12]
}

ref <- sapply(1:12, function(h) S4$prevoir_ar(b, r, TRUE, x, h))
P <- cbind(ref, sapply(1:12, function(h) S4$prevoir(m4, N, h)), ref + niveau, hybride())
E0 <- S4$erreurs("croissante")
E <- cbind(E0, S4$erreurs("cases_c"), S4$erreurs_corrigees(0.5, 1), E0 - S5$corrections("A", S5$entrees(x, S5$TEST)))
cat(sprintf("graines : cases %d (pas %d), hybride %d (pas %d) ; correction de niveau %.4f\n", g4, m4$pas, g5, m5$pas, niveau))
ecrire <- function(nom, A, dates) {
  cat("date,reference,cases,niveau,hybride\n", paste0(dates, ",", apply(A, 1, function(l) paste(sprintf("%.4f", l), collapse = ",")), "\n"), file = nom, sep = "")
  cat(nom, ": écrit\n")
}
ecrire("previsions_figees_2026.csv", P, sprintf("2026-%02d", 1:12))
ecrire("erreurs_test_pistes.csv", E, sprintf("%d-%02d", rep(2021:2025, each = 12), rep(1:12, 5)))
