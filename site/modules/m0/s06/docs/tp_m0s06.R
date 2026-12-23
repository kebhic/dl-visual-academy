# Module 0, séance 0.6 — Le logit : probabilité, vraisemblance, prévision.
# TP en R (R de base).
#
#   Rscript tp_m0s06.R        exécute les six parties
#   Rscript tp_m0s06.R 3      exécute seulement la partie 3
#
# Données : menages_fictifs.csv, 600 ménages FICTIFS (simulés par simuler_donnees.py).
# Aucune valeur ne décrit une économie réelle. La variable à expliquer vaut 1 si la consommation
# dépasse 84,10, la médiane des 360 ménages d'estimation.

MEDIANE <- 84.09509

f <- function(v, k = 4) sprintf(paste0("%.", k, "f"), v)

# Affiche "nom : v1 v2 ..." avec k décimales.
montrer <- function(nom, v, k = 4) {
  v <- as.vector(v)
  v[abs(v) < 0.5 * 10^-k] <- 0  # évite l affichage -0.0000
  cat(nom, ":", paste(f(v, k), collapse = " "), "\n")
}

# Fonction logistique (sigmoïde).
sigma <- function(z) 1 / (1 + exp(-z))

# Entropie croisée moyenne : -(1/n) ln L.
entropie <- function(b, X, y) {
  p <- as.vector(sigma(X %*% b))
  -mean(y * log(p) + (1 - y) * log(1 - p))
}

# Algorithme de Newton : b <- b + (X'WX)^(-1) X'(y - p), W = p(1 - p).
newton <- function(X, y, etapes = 8) {
  b <- numeric(ncol(X))
  for (k in seq_len(etapes)) {
    p <- as.vector(sigma(X %*% b))
    W <- p * (1 - p)
    b <- b + as.vector(solve(t(X) %*% (W * X), t(X) %*% (y - p)))
  }
  b
}

# Matrice X = (1 ; R/10) et variable y d'un jeu de ménages.
lire <- function(jeu, fichier = "menages_fictifs.csv") {
  d <- read.csv(fichier)
  d <- d[d$jeu == jeu, ]
  list(X = cbind(1, d$R / 10), y = as.numeric(d$C > MEDIANE), T = d$T)
}

partie1 <- function() {
  e <- lire("entrainement"); s <- lire("test")
  montrer("nombre de 1 : estimation, test", c(sum(e$y), sum(s$y)), 0)
  b <- as.vector(solve(t(e$X) %*% e$X, t(e$X) %*% e$y))
  q <- as.vector(e$X %*% b)
  montrer("probabilité linéaire : b0, b1", b)
  montrer("prévision pour R = 200", sum(c(1, 20) * b), 3)
  montrer("part des prévisions hors de [0 ; 1] (%)", 100 * mean(q < 0 | q > 1), 1)
}

partie2 <- function() {
  y <- c(0, 1, 0, 1)
  p <- c(0.2, 0.4, 0.6, 0.8)
  proba <- ifelse(y == 1, p, 1 - p)
  montrer("probabilité de ce qui est arrivé", proba, 1)
  montrer("logarithmes", log(proba))
  montrer("L, ln L, entropie croisée", c(prod(proba), sum(log(proba)), -mean(log(proba))))
}

partie3 <- function() {
  e <- lire("entrainement"); X <- e$X; y <- e$y
  b <- c(0, 0)
  montrer("étape 0 : b0, b1, entropie", c(b, entropie(b, X, y)))
  for (k in 1:7) {
    p <- as.vector(sigma(X %*% b))
    W <- p * (1 - p)
    b <- b + as.vector(solve(t(X) %*% (W * X), t(X) %*% (y - p)))
    montrer(paste0("étape ", k, " : b0, b1, entropie"), c(b, entropie(b, X, y)))
  }
  montrer("gradient final X'(y - p)", t(X) %*% (y - sigma(X %*% b)), 8)
}

partie4 <- function() {
  e <- lire("entrainement"); X <- e$X; y <- e$y
  b <- c(0, 0)
  for (k in 1:100000) {
    p <- as.vector(sigma(X %*% b))
    b <- b - 0.05 * as.vector(t(X) %*% (p - y)) / length(y)
    if (k %in% c(10, 100, 1000, 10000, 100000))
      montrer(paste0("descente, ", k, " pas : b0, b1, entropie"), c(b, entropie(b, X, y)))
  }
}

partie5 <- function() {
  e <- lire("entrainement"); X <- e$X; y <- e$y
  b <- newton(X, y)
  p <- as.vector(sigma(X %*% b))
  V <- solve(t(X) %*% ((p * (1 - p)) * X))
  se <- sqrt(diag(V))
  montrer("coefficients", b)
  montrer("erreurs types", se)
  montrer("rapports z", b / se, 2)
  montrer("rapport de cotes pour +10 de revenu", exp(b[2]), 3)
  montrer("revenu où p = 0,5", -b[1] / b[2] * 10, 2)
  for (R in c(40, 65.6, 80, 100)) {
    q <- sigma(b[1] + b[2] * R / 10)
    montrer(paste0("R = ", R, " : p, effet marginal"), c(q, b[2] * q * (1 - q)), 4)
  }
}

partie6 <- function() {
  e <- lire("entrainement"); s <- lire("test")
  b <- newton(e$X, e$y)
  pt <- as.vector(sigma(s$X %*% b))
  prev <- as.numeric(pt > 0.5)
  conf <- c(sum(prev == 0 & s$y == 0), sum(prev == 0 & s$y == 1), sum(prev == 1 & s$y == 0), sum(prev == 1 & s$y == 1))
  montrer("confusion : (0,0) (0,1) (1,0) (1,1)", conf, 0)
  montrer("bonnes prévisions sur le test (%)", 100 * mean(prev == s$y), 1)
  montrer("entropie : estimation, test", c(entropie(b, e$X, e$y), entropie(b, s$X, s$y)))
  montrer("pseudo-R2 de McFadden", 1 - entropie(b, e$X, e$y) / log(2), 3)
  X2 <- cbind(e$X, e$T); Xt2 <- cbind(s$X, s$T)
  b2 <- newton(X2, e$y, 10)
  montrer("avec la taille T : coefficients", b2, 3)
  montrer("avec T : bonnes prévisions sur le test (%)", 100 * mean((sigma(Xt2 %*% b2) > 0.5) == s$y), 1)
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6)
args <- commandArgs(trailingOnly = TRUE)
choix <- if (length(args)) as.integer(args) else seq_along(PARTIES)
for (k in choix) {
  cat("--- partie", k, "\n")
  PARTIES[[k]]()
}
