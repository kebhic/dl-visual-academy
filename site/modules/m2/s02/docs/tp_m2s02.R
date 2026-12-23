# Module 2, séance 2.2 — Le réseau récurrent.
# TP en R (R de base).
#
#   Rscript tp_m2s02.R        exécute les six parties
#   Rscript tp_m2s02.R 4      exécute seulement la partie 4
#
# Données : serie_ar1_bruitee_simulee.csv, 300 dates SIMULÉES (simuler_series.R) :
# un signal s_t = 0,9 s_(t-1) + e_t observé avec une erreur de mesure, y_t = s_t + 1,5 n_t.
# La colonne signal n'est utilisée qu'à la partie 6, à titre d'illustration.
# Découpage chronologique : estimation t <= 200, validation 201 à 250, test 251 à 300.

M <- 2147483647

f <- function(v, k = 4) sprintf(paste0("%.", k, "f"), v)

# Affiche "nom : v1 v2 ..." avec k décimales.
montrer <- function(nom, v, k = 4) {
  v <- as.vector(v)
  v[abs(v) < 0.5 * 10^-k] <- 0  # évite l affichage -0.0000
  cat(nom, ":", paste(f(v, k), collapse = " "), "\n")
}

# Générateur de Park et Miller : s <- 16807 s mod (2^31 - 1) ; dix valeurs jetées.
park_miller <- function(graine) {
  s <- graine
  tirer <- function(n) {
    u <- numeric(n)
    for (i in seq_len(n)) { s <<- (16807 * s) %% M; u[i] <- s / M }
    u
  }
  tirer(10)
  tirer
}

# Colonne "y" : la série observée ; colonne "signal" : le signal (simulé, invisible en pratique).
lire <- function(colonne = "y", fichier = "serie_ar1_bruitee_simulee.csv") read.csv(fichier)[[colonne]]

# Racine de l'erreur quadratique moyenne.
rmse <- function(a, b) sqrt(mean((a - b)^2))

# Autocorrélation d'ordre k (même définition que acf).
autocorr <- function(y, k = 1) {
  d <- y - mean(y); n <- length(y)
  sum(d[(k + 1):n] * d[1:(n - k)]) / sum(d * d)
}

# Fenêtres glissantes : ligne t = (y_(t-p), ..., y_(t-1)), pour t = p+1, ..., n.
fenetres <- function(y, p) matrix(sapply((p + 1):length(y), function(t) y[(t - p):(t - 1)]), ncol = p, byrow = TRUE)

# Moindres carrés avec constante : (a, b_1, ..., b_p).
mco <- function(X, y) {
  A <- cbind(1, X)
  as.vector(solve(t(A) %*% A, t(A) %*% y))
}

# Prévision d'un modèle linéaire estimé par mco.
prevoir <- function(b, X) as.vector(b[1] + X %*% b[-1])

# Passage avant d'un réseau récurrent : h_t = tanh(W h_(t-1) + U x_t + b), h_0 = 0.
# Renvoie la matrice des états, une ligne par date.
etats <- function(x, W, U, b = rep(0, length(U))) {
  H <- matrix(0, length(x), length(U)); h <- rep(0, length(U))
  for (t in seq_along(x)) {
    h <- tanh(as.vector(W %*% h) + U * x[t] + b)
    H[t, ] <- h
  }
  H
}

# Réseau récurrent linéaire scalaire : h_t = w h_(t-1) + u x_t, h_0 = 0.
etats_lineaires <- function(x, w, u = 1) {
  h <- numeric(length(x)); p <- 0
  for (t in seq_along(x)) { p <- w * p + u * x[t]; h[t] <- p }
  h
}

# Pour un w donné : états, puis c et v par moindres carrés sur l'estimation.
# Renvoie (c, v, RMSE de validation, RMSE de test) ; la prévision de y_(t+1) est c + v h_t.
rnn_lineaire <- function(y, w) {
  h <- etats_lineaires(y, w)
  H <- h[1:299]; cible <- y[2:300]; t <- 2:300                  # t : date de la cible
  b <- mco(matrix(H[t <= 200]), cible[t <= 200])
  e_val <- t > 200 & t <= 250
  c(b, rmse(cible[e_val], b[1] + b[2] * H[e_val]), rmse(cible[t > 250], b[1] + b[2] * H[t > 250]))
}

partie1 <- function() {
  y <- lire("y"); s <- lire("signal")
  montrer("écarts-types de y et du signal", c(sd(y), sd(s)), 3)
  montrer("autocorrélation 1 de y et du signal", c(autocorr(y), autocorr(s)), 3)
  val <- numeric(12)
  for (p in 1:12) {
    X <- fenetres(y, p); c <- y[(p + 1):300]; t <- (p + 1):300
    b <- mco(X[t <= 200, , drop = FALSE], c[t <= 200])
    e <- t > 200 & t <= 250
    val[p] <- rmse(c[e], prevoir(b, X[e, , drop = FALSE]))
    if (p %in% c(1, 11)) montrer(paste0("AR(", p, ") : RMSE de validation, test"), c(val[p], rmse(c[t > 250], prevoir(b, X[t > 250, , drop = FALSE]))))
  }
  cat("p retenu par la validation :", which.min(val), "\n")
  te <- 251:300
  montrer("naïve, moyenne : RMSE de test", c(rmse(y[te], y[te - 1]), rmse(y[te], mean(y[1:200]))))
}

partie2 <- function() {
  for (w in c(0.5, 0.9)) montrer(paste0("état scalaire, w = ", w, ", entrées 1 0 0"), etats(c(1, 0, 0), matrix(w), 1)[, 1])
  W <- matrix(c(0.5, -0.3, 0.2, 0.4), 2, 2, byrow = TRUE)
  U <- c(1, 0.5)
  H <- etats(c(1, 0), W, U)
  montrer("état de dimension 2, h_1", H[1, ])
  montrer("état de dimension 2, h_2", H[2, ])
  cat("paramètres, H = 4, une série :", 4 * 4 + 4 * 1 + 4 + 4 + 1, "\n")
}

partie3 <- function() {
  y <- lire("y")
  for (w in c(0.5, 0.6, 0.9)) {
    h <- etats_lineaires(y, w)
    somme <- sum(w^(0:299) * rev(y))                            # somme des w^k y_(300-k)
    montrer(paste0("w = ", w, " : h_300 par la boucle, par la somme, demi-vie"), c(h[300], somme, log(2) / log(1 / w)))
  }
}

partie4 <- function() {
  y <- lire("y")
  grille <- round(seq(0, 0.95, by = 0.05), 2)
  res <- t(sapply(grille, function(w) rnn_lineaire(y, w)))
  montrer("RMSE de validation, w = 0 à 0,45", res[1:10, 3])
  montrer("RMSE de validation, w = 0,5 à 0,95", res[11:20, 3])
  k <- which.min(res[, 3])
  montrer("w retenu", grille[k], 2)
  montrer("c, v, RMSE de validation, de test", res[k, ])
  montrer("w = 0 (l'AR(1)) : c, v, RMSE de validation, de test", res[1, ])
}

partie5 <- function() {
  y <- lire("y")
  alphas <- round(seq(0.05, 1, by = 0.05), 2)
  val <- numeric(length(alphas)); test <- numeric(length(alphas))
  for (i in seq_along(alphas)) {
    a <- alphas[i]
    prev <- c(0, etats_lineaires(y, 1 - a, a)[1:299])             # prévision de y_t : h_(t-1)
    val[i] <- rmse(y[201:250], prev[201:250]); test[i] <- rmse(y[251:300], prev[251:300])
  }
  k <- which.min(val)
  montrer("lissage exponentiel : alpha retenu", alphas[k], 2)
  montrer("RMSE de validation, de test", c(val[k], test[k]))
  montrer("alpha = 1 (la naïve) : RMSE de test", test[length(test)])
}

partie6 <- function() {
  y <- lire("y"); s <- lire("signal")
  phi <- 0.9; var_e <- 1; var_n <- 2.25; P <- 1
  for (i in 1:2000) {                                           # régime permanent du filtre de Kalman
    Pp <- phi^2 * P + var_e
    K <- Pp / (Pp + var_n)
    P <- (1 - K) * Pp
  }
  montrer("Kalman : P prédit, gain K, poids récurrent (1 - K) phi", c(Pp, K, (1 - K) * phi))
  filtre <- etats_lineaires(y, (1 - K) * phi, K)                # état filtré : RNN linéaire, u = K
  prev <- c(0, phi * filtre[1:299])                             # prévision de y_t : phi * état de la veille
  montrer("Kalman : RMSE de validation, de test", c(rmse(y[201:250], prev[201:250]), rmse(y[251:300], prev[251:300])))
  montrer("écart au signal (test) : état filtré, y", c(rmse(s[251:300], filtre[251:300]), rmse(s[251:300], y[251:300])))
  g <- park_miller(31)
  W <- matrix(g(16) - 0.5, 4, 4, byrow = TRUE)
  U <- g(4) - 0.5
  H <- etats(y, W, U)
  montrer("RNN tanh à 4 états, poids au hasard : h_1", H[1, ])
  montrer("RNN tanh à 4 états, poids au hasard : h_2", H[2, ])
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6)
args <- commandArgs(trailingOnly = TRUE)
choix <- if (length(args)) as.integer(args) else seq_along(PARTIES)
for (k in choix) {
  cat("--- partie", k, "\n")
  PARTIES[[k]]()
}
