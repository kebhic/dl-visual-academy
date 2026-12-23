# Module 0, séance 0.2 — Exponentielle, logarithme, logistique, suites géométriques.
# TP en R (R de base).
#
#   Rscript tp_m0s02.R        exécute les six parties
#   Rscript tp_m0s02.R 6      exécute seulement la partie 6
#
# Données de la partie 6 : menages_fictifs.csv, 600 ménages FICTIFS (simulés par
# simuler_donnees.py). Aucune valeur ne décrit une économie réelle.

f <- function(v, k = 4) sprintf(paste0("%.", k, "f"), v)

# Affiche "nom : v1 v2 ..." avec k décimales.
montrer <- function(nom, v, k = 4) {
  v <- as.vector(v)
  v[abs(v) < 1e-12] <- 0
  cat(nom, ":", paste(f(v, k), collapse = " "), "\n")
}

# Fonction logistique (sigmoïde).
sigma <- function(z) {
  1 / (1 + exp(-z))
}

# Réciproque de la sigmoïde : ln(p / (1 - p)), pour 0 < p < 1.
logit <- function(p) {
  log(p / (1 - p))
}

# Lit les ménages : R, T, A, C et le jeu de chaque ménage.
lire <- function(fichier = "menages_fictifs.csv") {
  read.csv(fichier)
}

partie1 <- function() {
  k <- c(0, 1, 2, 3, 10)
  montrer("capital 100 x 1,05^k, k = 0 1 2 3 10", 100 * 1.05^k, 2)
  n <- c(1, 2, 12, 365)
  montrer("(1 + 1/n)^n, n = 1 2 12 365", (1 + 1 / n)^n)
  montrer("e", exp(1), 5)
  montrer("croissance continue 100 e^0,5", 100 * exp(0.5), 2)
}

partie2 <- function() {
  montrer("e^-1, e^0, e^1, e^2", exp(c(-1, 0, 1, 2)))
  a <- 1; b <- 1
  montrer("e^(a+b), e^a e^b, e^a + e^b", c(exp(a + b), exp(a) * exp(b), exp(a) + exp(b)))
  montrer("ln 0,5 ; ln 1 ; ln 2 ; ln 10", log(c(0.5, 1, 2, 10)))
  montrer("ln(6) et ln 2 + ln 3", c(log(6), log(2) + log(3)))
  montrer("temps de doublement à 5 %", log(2) / log(1.05), 2)
  montrer("ln 105 - ln 100", log(105) - log(100))
}

partie3 <- function() {
  z <- c(-4, -2, 0, 2, 4)
  montrer("sigma(z), z = -4 -2 0 2 4", sigma(z))
  ecart <- max(abs(sigma(-z) - (1 - sigma(z))))
  montrer("plus grand écart entre sigma(-z) et 1 - sigma(z)", ecart, 12)
  montrer("logit(0,8), puis sigma(logit(0,8))", c(logit(0.8), sigma(logit(0.8))))
}

partie4 <- function() {
  p <- c(0.99, 0.8, 0.2, 0.01)
  montrer("-ln p, p = 0,99 0,8 0,2 0,01", -log(p))
  y <- c(1, 1, 0)
  q <- c(0.8, 0.6, 0.3)
  cout <- -(y * log(q) + (1 - y) * log(1 - q))
  montrer("coûts des trois prévisions", cout)
  montrer("entropie croisée moyenne", mean(cout))
}

partie5 <- function() {
  montrer("0,8^k, k = 0 à 10", 0.8^(0:10))
  montrer("1,2^10", 1.2^10)
  montrer("(-0,8)^k, k = 0 à 4", (-0.8)^(0:4))
  vagues <- 100 * 0.8^(0:9)
  montrer("multiplicateur : 10 tours, puis la limite", c(sum(vagues), 100 / (1 - 0.8)), 2)
  k <- floor(log(0.01 / 3) / log(0.8)) + 1
  montrer("pas pour que 3 x 0,8^k < 0,01", k, 0)
}

partie6 <- function() {
  d <- lire()
  e <- d$jeu == "entrainement"
  X <- cbind(1, log(d$R[e]), d$T[e], d$A[e])
  b <- solve(t(X) %*% X, t(X) %*% log(d$C[e]))
  montrer("ln C = b0 + b1 ln R + b2 T + b3 A", b)
  montrer("une personne de plus : variation de C en %", 100 * (exp(b[3]) - 1), 2)
  montrer("élasticité vraie au point moyen", 4.5 * sqrt(mean(d$R[e])) / mean(d$C[e]))
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6)
args <- commandArgs(trailingOnly = TRUE)
choix <- if (length(args)) as.integer(args) else seq_along(PARTIES)
for (k in choix) {
  cat("--- partie", k, "\n")
  PARTIES[[k]]()
}
