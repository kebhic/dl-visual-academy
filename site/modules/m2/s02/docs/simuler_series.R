# Module 2, séances 2.1 et 2.2 : crée les séries SIMULÉES du module (aucune valeur réelle).
#   serie_ar1_simulee.csv (2.1) : y_t = 0,7 y_(t-1) + e_t, y_0 = 0 ; graine 2101.
#   serie_ar1_bruitee_simulee.csv (2.2) : s_t = 0,9 s_(t-1) + e_t, s_0 = 0 ; y_t = s_t + 1,5 n_t ;
#   graine 2102 : les 300 premières normales donnent e_t, les 300 suivantes n_t.
# Normales : (somme de 12 uniformes) - 6 ; uniformes de Park et Miller (dix valeurs jetées),
# comme simuler_series.py. Les entiers restent exacts : 16807 * s < 2^53.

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

simuler_ar1_bruitee <- function(phi = 0.9, bruit = 1.5, n = 300, s = 2102) {
  graine(s)
  e <- numeric(n); for (t in 1:n) e[t] <- normale()
  nb <- numeric(n); for (t in 1:n) nb[t] <- normale()
  sig <- numeric(n); prec <- 0
  for (t in 1:n) { prec <- phi * prec + e[t]; sig[t] <- prec }
  list(y = sig + bruit * nb, signal = sig)
}

y <- simuler_ar1()
write.csv(data.frame(t = 1:300, y = sprintf("%.10f", y)), "serie_ar1_simulee.csv", row.names = FALSE, quote = FALSE)
b <- simuler_ar1_bruitee()
write.csv(data.frame(t = 1:300, y = sprintf("%.10f", b$y), signal = sprintf("%.10f", b$signal)),
          "serie_ar1_bruitee_simulee.csv", row.names = FALSE, quote = FALSE)
cat("serie_ar1_simulee.csv et serie_ar1_bruitee_simulee.csv : 300 valeurs simulées chacune\n")
