# Module 2, séance 2.1 : crée serie_ar1_simulee.csv — une série SIMULÉE (aucune valeur réelle).
#   y_t = 0,7 y_(t-1) + e_t,  t = 1, ..., 300,  y_0 = 0,
#   e_t = (somme de 12 uniformes) - 6.
# Générateur de Park et Miller (graine 2101, dix valeurs jetées), comme simuler_series.py.
# Les entiers restent exacts : 16807 * s < 2^53.

M <- 2147483647
etat <- new.env()
graine <- function(s) { etat$s <- s; for (i in 1:10) uniforme() }
uniforme <- function() { etat$s <- (16807 * etat$s) %% M; etat$s / M }
normale <- function() { u <- 0; for (i in 1:12) u <- u + uniforme(); u - 6 }

simuler_ar1 <- function(phi = 0.7, n = 300, s = 2101) {
  graine(s); y <- numeric(n); prec <- 0
  for (t in 1:n) { prec <- phi * prec + normale(); y[t] <- prec }
  y
}

y <- simuler_ar1()
write.csv(data.frame(t = 1:300, y = sprintf("%.10f", y)), "serie_ar1_simulee.csv", row.names = FALSE, quote = FALSE)
cat("serie_ar1_simulee.csv : 300 valeurs simulées\n")
