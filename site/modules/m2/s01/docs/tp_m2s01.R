# Module 2, séance 2.1 — Des séries temporelles aux séquences.
# TP en R (R de base).
#
#   Rscript tp_m2s01.R        exécute les six parties
#   Rscript tp_m2s01.R 3      exécute seulement la partie 3
#
# Données : serie_ar1_simulee.csv, 300 valeurs SIMULÉES (simuler_series.R) d'un AR(1) :
# y_t = 0,7 y_(t-1) + e_t. Aucune valeur ne décrit une économie réelle.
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
# Les entiers restent exacts : 16807 * s < 2^53.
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

# Fenêtres glissantes : ligne t = (y_(t-p), ..., y_(t-1)), pour t = p+1, ..., n.
fenetres <- function(y, p) matrix(sapply((p + 1):length(y), function(t) y[(t - p):(t - 1)]), ncol = p, byrow = TRUE)

# Racine de l'erreur quadratique moyenne.
rmse <- function(a, b) sqrt(mean((a - b)^2))

# Moindres carrés avec constante : (a, b_1, ..., b_p).
mco <- function(X, y) {
  A <- cbind(1, X)
  as.vector(solve(t(A) %*% A, t(A) %*% y))
}

# Prévision d'un modèle linéaire estimé par mco.
prevoir <- function(b, X) as.vector(b[1] + X %*% b[-1])

# MLP à une couche cachée de H neurones tanh, sortie linéaire, perte quadratique moyenne,
# descente de gradient ; poids de départ uniformes sur [-0,5 ; 0,5] (Park-Miller).
mlp <- function(X, y, H = 4, pas = 0.05, etapes = 5000, graine = 31) {
  g <- park_miller(graine)
  p <- ncol(X); m <- length(y)
  W1 <- matrix(g(H * p) - 0.5, H, p, byrow = TRUE)
  w2 <- g(H) - 0.5
  b1 <- rep(0, H); b2 <- 0
  for (k in seq_len(etapes)) {
    A <- tanh(sweep(X %*% t(W1), 2, b1, "+"))
    g_s <- 2 * (as.vector(A %*% w2) + b2 - y) / m   # dérivée de la perte par rapport aux sorties
    g_z <- outer(g_s, w2) * (1 - A^2)               # rétropropagation dans la couche cachée
    W1 <- W1 - pas * t(g_z) %*% X
    b1 <- b1 - pas * colSums(g_z)
    w2 <- w2 - pas * as.vector(t(A) %*% g_s)
    b2 <- b2 - pas * sum(g_s)
  }
  function(Z) as.vector(tanh(sweep(Z %*% t(W1), 2, b1, "+")) %*% w2) + b2
}

# La série simulée, dans l'ordre des dates.
lire <- function(fichier = "serie_ar1_simulee.csv") read.csv(fichier)$y

# Autocorrélation d'ordre k (même définition que acf).
autocorr <- function(y, k = 1) {
  d <- y - mean(y); n <- length(y)
  sum(d[(k + 1):n] * d[1:(n - k)]) / sum(d * d)
}

partie1 <- function() {
  y <- lire()
  montrer("y_1 à y_4", y[1:4])
  montrer("moyenne, écart-type", c(mean(y), sd(y)), 3)
  montrer("autocorrélations, retards 1 à 3", sapply(1:3, function(k) autocorr(y, k)), 3)
  ordre <- order(park_miller(5)(300))
  montrer("autocorrélation 1, dates mélangées", autocorr(y[ordre]), 3)
}

partie2 <- function() {
  y <- lire()
  X <- fenetres(y[1:8], 3); cible <- y[4:8]
  for (i in 1:5) montrer(paste0("fenêtre ", i, " -> cible"), c(X[i, ], cible[i]), 2)
  X <- fenetres(y, 3)
  t <- 4:300                                       # date de chaque cible
  cat("dimensions de X :", nrow(X), ncol(X), "\n")
  cat("fenêtres d'estimation, validation, test :", sum(t <= 200), sum(t > 200 & t <= 250), sum(t > 250), "\n")
}

partie3 <- function() {
  y <- lire()
  va <- 201:250; te <- 251:300
  montrer("moyenne d'estimation", mean(y[1:200]))
  montrer("naïve : validation, test", c(rmse(y[va], y[va - 1]), rmse(y[te], y[te - 1])))
  montrer("moyenne : validation, test", c(rmse(y[va], mean(y[1:200])), rmse(y[te], mean(y[1:200]))))
}

partie4 <- function() {
  y <- lire()
  val <- numeric(12)
  for (p in 1:12) {
    X <- fenetres(y, p); cible <- y[(p + 1):300]; t <- (p + 1):300
    b <- mco(X[t <= 200, , drop = FALSE], cible[t <= 200])
    e <- t > 200 & t <= 250
    val[p] <- rmse(cible[e], prevoir(b, X[e, , drop = FALSE]))
    if (p == 1) montrer("AR(1) : a, b_1", b)
    if (p %in% c(1, 12)) montrer(paste0("AR(", p, ") : RMSE de test"), rmse(cible[t > 250], prevoir(b, X[t > 250, , drop = FALSE])))
  }
  montrer("RMSE de validation, p = 1 à 6", val[1:6])
  montrer("RMSE de validation, p = 7 à 12", val[7:12])
  cat("p retenu :", which.min(val), "\n")
}

partie5 <- function() {
  y <- lire()
  x <- y[1:199]; cible <- y[2:200]                 # neurone linéaire, p = 1, dates 2 à 200
  b <- 0; w <- 0
  for (k in 1:100) {
    r <- b + w * x - cible
    nb <- b - 0.1 * 2 * mean(r); w <- w - 0.1 * 2 * mean(r * x); b <- nb
    if (k %in% c(1, 10, 100)) montrer(paste0("neurone linéaire, pas ", k, " : b, w, perte"), c(b, w, mean((b + w * x - cible)^2)))
  }
  for (p in c(1, 3)) {
    X <- fenetres(y, p); c <- y[(p + 1):300]; t <- (p + 1):300
    reseau <- mlp(X[t <= 200, , drop = FALSE], c[t <= 200])
    montrer(paste0("MLP p = ", p, " : RMSE estimation, test"),
            c(rmse(c[t <= 200], reseau(X[t <= 200, , drop = FALSE])), rmse(c[t > 250], reseau(X[t > 250, , drop = FALSE]))))
  }
}

partie6 <- function() {
  y <- lire()
  z <- 0.05 * (1:300) + y                          # série en niveau, avec une tendance
  X <- fenetres(z, 3); c <- z[4:300]; t <- 4:300
  ordre <- order(park_miller(77)(length(c)))
  decoupages <- list("aléatoire" = list(sort(ordre[51:297]), sort(ordre[1:50])),
                     "chronologique" = list(which(t <= 250), which(t > 250)))
  for (nom in names(decoupages)) {
    e <- decoupages[[nom]][[1]]; s <- decoupages[[nom]][[2]]
    mu <- mean(X[e, ]); sd_ <- sqrt(mean((X[e, ] - mu)^2))   # centrer-réduire avec l'estimation seule
    reseau <- mlp((X[e, ] - mu) / sd_, (c[e] - mu) / sd_)
    prev <- reseau((X[s, ] - mu) / sd_) * sd_ + mu
    montrer(paste0(nom, " : RMSE de test MLP, AR(3)"), c(rmse(c[s], prev), rmse(c[s], prevoir(mco(X[e, ], c[e]), X[s, ]))))
    montrer(paste0(nom, " : plus haut niveau vu à l'estimation"), max(c[e]), 2)
  }
  d <- diff(z)                                     # d[i] = z_(i+1) - z_i
  Xd <- fenetres(d, 3); cd <- d[4:299]; td <- 5:300
  e <- td <= 250; s <- td > 250
  mu <- mean(Xd[e, ]); sd_ <- sqrt(mean((Xd[e, ] - mu)^2))
  reseau <- mlp((Xd[e, ] - mu) / sd_, (cd[e] - mu) / sd_)
  niveau <- z[td[s] - 1] + reseau((Xd[s, ] - mu) / sd_) * sd_ + mu   # dernier niveau connu + variation prévue
  montrer("différences, chronologique : RMSE de test MLP", rmse(z[td[s]], niveau))
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6)
args <- commandArgs(trailingOnly = TRUE)
choix <- if (length(args)) as.integer(args) else seq_along(PARTIES)
for (k in choix) {
  cat("--- partie", k, "\n")
  PARTIES[[k]]()
}
