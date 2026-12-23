# Module 0, séance 0.4 — Espérance, variance, covariance.
# TP en R (R de base).
#
#   Rscript tp_m0s04.R        exécute les six parties
#   Rscript tp_m0s04.R 4      exécute seulement la partie 4
#
# Les tirages viennent du générateur de Park et Miller, le même qu'en Python et qu'au module 1 :
# les deux programmes produisent exactement les mêmes nombres.
# Données de la partie 6 : menages_fictifs.csv, 600 ménages FICTIFS (simulés par
# simuler_donnees.py). Aucune valeur ne décrit une économie réelle.

ETAT <- 1

f <- function(v, k = 4) sprintf(paste0("%.", k, "f"), v)

# Affiche "nom : v1 v2 ..." avec k décimales.
montrer <- function(nom, v, k = 4) {
  v <- as.vector(v)
  v[abs(v) < 0.5 * 10^-k] <- 0  # évite l affichage -0.0000
  cat(nom, ":", paste(f(v, k), collapse = " "), "\n")
}

# Fixe l'état du générateur ; les dix premières valeurs sont jetées.
graine <- function(s) {
  ETAT <<- s
  invisible(alea(10))
}

# k nombres uniformes sur ]0 ; 1[ : s <- 16807 s modulo (2^31 - 1).
alea <- function(k) {
  out <- numeric(k)
  s <- ETAT
  for (i in seq_len(k)) {
    s <- (16807 * s) %% 2147483647
    out[i] <- s / 2147483647
  }
  ETAT <<- s
  out
}

# Variance avec division par n (var() de R divise par n - 1).
variance <- function(v) mean((v - mean(v))^2)

# Covariance avec division par n.
covariance <- function(a, b) mean((a - mean(a)) * (b - mean(b)))

# Corrélation : covariance divisée par les deux écarts-types.
correlation <- function(a, b) covariance(a, b) / sqrt(variance(a) * variance(b))

# Lit les ménages : R, T, A, C et le jeu de chaque ménage.
lire <- function(fichier = "menages_fictifs.csv") read.csv(fichier)

partie1 <- function() {
  x <- c(-10, 5, 15)
  p <- c(0.2, 0.5, 0.3)
  e <- sum(p * x)
  montrer("espérance du rendement", e, 2)
  montrer("Var : E[(X - mu)^2], puis E[X^2] - mu^2", c(sum(p * (x - e)^2), sum(p * x^2) - e^2), 2)
  montrer("écart-type", sqrt(sum(p * (x - e)^2)), 2)
  montrer("2X - 3 : espérance, variance, écart-type", c(2 * e - 3, 4 * 75, 2 * sqrt(75)), 2)
}

partie2 <- function() {
  graine(1)
  u <- alea(10000)
  montrer("trois premiers tirages (graine 1)", u[1:3])
  montrer("moyenne de n tirages, n = 10 100 1000 10000", sapply(c(10, 100, 1000, 10000), function(n) mean(u[1:n])))
  montrer("variance de u (théorie 1/12 = 0,0833)", variance(u))
}

partie3 <- function() {
  graine(2)
  un <- 2 * alea(10000) - 1
  graine(2)
  s4 <- rowSums(matrix(2 * alea(40000) - 1, 10000, 4, byrow = TRUE))
  graine(2)
  s50 <- rowSums(matrix(2 * alea(500000) - 1, 10000, 50, byrow = TRUE))
  montrer("variances simulées : 1, 4 et 50 termes", c(variance(un), variance(s4), variance(s50)))
  montrer("variances théoriques : 1/3, 4/3, 50/3", c(1 / 3, 4 / 3, 50 / 3))
  montrer("écart-type de la somme de 50 (théorie 4,0825)", sqrt(variance(s50)))
  montrer("variance de la moyenne de 50 (théorie 1/150)", variance(s50 / 50), 5)
}

partie4 <- function() {
  graine(3)
  z <- rowSums(matrix(alea(120000), 10000, 12, byrow = TRUE)) - 6
  montrer("12 uniformes - 6 : moyenne, variance", c(mean(z), variance(z)))
  montrer("part de |z| < 1 et de |z| < 2", c(mean(abs(z) < 1), mean(abs(z) < 2)))
}

partie5 <- function() {
  x <- c(1, 2, 3, 4)
  y <- c(2, 4, 5, 7)
  montrer("Cov(x, y), Var(x), Var(y)", c(covariance(x, y), variance(x), variance(y)))
  montrer("corrélation, puis son carré", c(correlation(x, y), correlation(x, y)^2))
  montrer("pente Cov/Var(x)", covariance(x, y) / variance(x))
  v <- c(2, 4, 6, 8)
  montrer("valeurs réduites (division par n)", (v - mean(v)) / sqrt(variance(v)))
  montrer("écart-type : division par n, puis par n - 1", c(sqrt(variance(v)), sd(v)))
}

partie6 <- function() {
  d <- lire()
  m <- d[d$jeu == "entrainement", ]
  montrer("moyennes de R et C", c(mean(m$R), mean(m$C)), 2)
  montrer("écarts-types de R et C", c(sqrt(variance(m$R)), sqrt(variance(m$C))), 2)
  montrer("corrélations de C avec R, T, A", c(correlation(m$R, m$C), correlation(m$T, m$C), correlation(m$A, m$C)), 3)
  montrer("corrélation de C avec (A - 50)^2", correlation((m$A - 50)^2, m$C), 3)
  X <- cbind(1, m$R, m$T)
  r <- as.vector(m$C - X %*% solve(t(X) %*% X, t(X) %*% m$C))  # résidu de C après R et T
  montrer("résidu après R et T : corrélation avec A, puis (A - 50)^2", c(correlation(m$A, r), correlation((m$A - 50)^2, r)), 3)
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6)
args <- commandArgs(trailingOnly = TRUE)
choix <- if (length(args)) as.integer(args) else seq_along(PARTIES)
for (k in choix) {
  cat("--- partie", k, "\n")
  PARTIES[[k]]()
}
