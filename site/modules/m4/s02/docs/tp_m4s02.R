# ============================================================================================
#  Module 4, séance 4.2 — La régression quantile
#  Apprendre directement les deux bords d'un intervalle, avec une perte asymétrique
#  Partie 1 : nombres inventés ; 2 à 4 : SIMULATION ; 5 à 7 : données RÉELLES (IPC d'Alger, ONS et Banque d'Algérie)
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m4s02.R        toutes les parties ;   Rscript tp_m4s02.R 5    une seule partie
# ============================================================================================
M <- 2147483647
f <- function(v, k = 3) { r <- sprintf(paste0("%.", k, "f"), ifelse(abs(v) < 0.5 * 10^-k, 0, v)); r[is.infinite(v)] <- "infini"; r }
dire <- function(...) cat(..., "\n", sep = "")

# Générateur de Park et Miller : x <- 16807 x mod (2^31 - 1) ; dix valeurs jetées. Uniformes, puis lois par inversion.
uniformes <- function(graine, n) {
  x <- graine; u <- numeric(n + 10)
  for (i in seq_len(n + 10)) { x <- (16807 * x) %% M; u[i] <- x / M }
  u[-(1:10)]
}

# Perte quantile au niveau tau : tau par point quand y dépasse q, 1 - tau par point quand y est dessous.
perte <- function(y, q, tau) (y - q) * (tau - (y < q))

# Score d'intervalle à 80 % (séance 4.1), et bilan : part hors, largeur moyenne, score moyen.
score <- function(y, l, u, alpha = 0.2) (u - l) + 2 / alpha * (pmax(l - y, 0) + pmax(y - u, 0))
bilan <- function(y, l, u) paste0("hors ", f(100 * mean(y < l | y > u), 1), " %, largeur ", f(mean(u - l), 2), ", score ", f(mean(score(y, l, u)), 2))

# Régression quantile exacte. La meilleure droite passe par p observations : on part de p observations indépendantes,
# puis on glisse d'une arête à l'autre tant que la perte baisse. h : les p observations où le résidu est nul.
depart <- function(X) {
  Q <- NULL; h <- integer(0)
  for (i in seq_len(nrow(X))) {
    v <- X[i, ]; if (!is.null(Q)) for (j in seq_len(ncol(Q))) v <- v - sum(Q[, j] * v) * Q[, j]
    if (sqrt(sum(v^2)) > 1e-6 * max(1, sqrt(sum(X[i, ]^2)))) { Q <- cbind(Q, v / sqrt(sum(v^2))); h <- c(h, i) }
    if (length(h) == ncol(X)) return(h)
  }
}
regression_quantile <- function(X, y, tau) {
  h <- depart(X); p <- ncol(X); tau <- tau + 1e-6                 # décalage infime : la solution devient unique quand n x tau est entier
  repeat {
    B <- solve(X[h, , drop = FALSE]); b <- as.vector(B %*% y[h]); r <- as.vector(y - X %*% b); A <- X %*% B
    psi <- tau - (r < 0); psi[h] <- 0; g <- -as.vector(psi %*% A)
    pente <- c(g + 1 - tau, -g + tau); k <- which.min(pente); if (pente[k] > -1e-9) return(b)     # aucune arête ne descend : fini
    j <- (k - 1) %% p + 1; a <- A[, j] * (if (k <= p) 1 else -1); a[h] <- 0
    t <- ifelse(abs(a) > 1e-12, r / a, -1); s <- which(t > 0); s <- s[order(t[s])]
    h[j] <- s[which(pente[k] + cumsum(abs(a[s])) >= 0)[1]]                                        # la perte remonte : on s'arrête là
  }
}

# Réseau quantile : une couche cachée tanh, deux sorties. l = sortie 1 ; u = l + softplus(sortie 2) : les bords ne se croisent jamais.
# Perte : somme des pertes quantiles à 10 et 90 % ; gradient écrit à la main ; descente Adam sur tout l'échantillon.
reseau_quantile <- function(x, y, H, pas, graine, taux = 0.01) {
  Z <- qnorm(uniformes(graine, 4 * H)); w <- list(Z[1:H], Z[H + 1:H], matrix(Z[2 * H + 1:(2 * H)], H) * 0.3, c(-1, 1)); m <- lapply(w, `*`, 0); v <- m; n <- length(y)
  for (k in seq_len(pas)) {
    C <- tanh(outer(x, w[[1]]) + rep(w[[2]], each = n)); S <- C %*% w[[3]] + rep(w[[4]], each = n); l <- S[, 1]; u <- l + log1p(exp(S[, 2]))
    gl <- ((y < l) - 0.1) / n; gu <- ((y < u) - 0.9) / n; G <- cbind(gl + gu, gu / (1 + exp(-S[, 2]))); D <- (G %*% t(w[[3]])) * (1 - C^2)
    g <- list(colSums(D * x), colSums(D), t(C) %*% G, colSums(G))
    for (i in 1:4) { m[[i]] <- 0.9 * m[[i]] + 0.1 * g[[i]]; v[[i]] <- 0.999 * v[[i]] + 0.001 * g[[i]]^2; w[[i]] <- w[[i]] - taux * (m[[i]] / (1 - 0.9^k)) / (sqrt(v[[i]] / (1 - 0.999^k)) + 1e-8) }
  }
  function(x) { S <- tanh(outer(x, w[[1]]) + rep(w[[2]], each = length(x))) %*% w[[3]] + rep(w[[4]], each = length(x)); cbind(S[, 1], S[, 1] + log1p(exp(S[, 2]))) }
}

# Calendrier hégirien arithmétique : date grégorienne du 1er jour d'un mois hégirien, puis part de Ramadan de chaque mois.
# r[1] = décembre 2001, r[t + 1] = mois t (t = 1 : janvier 2002).
date_hegire <- function(an, mois) {
  jj <- 1 + ceiling(29.5 * (mois - 1)) + (an - 1) * 354 + floor((3 + 11 * an) / 30) + 1948439.5 - 1
  as.Date(jj - 2440587.5, origin = "1970-01-01")
}
parts_ramadan <- function(n) {
  A <- date_hegire(1420:1450, 9); B <- date_hegire(1420:1450, 10)
  sapply(0:(n - 1), function(k) {
    an <- 2002 + (k - 1) %/% 12; q <- (k - 1) %% 12 + 1
    d0 <- as.Date(sprintf("%d-%02d-01", an, q)); d1 <- as.Date(sprintf("%d-%02d-01", an + q %/% 12, q %% 12 + 1))
    sum(pmax(0, as.numeric(pmin(d1, B)) - as.numeric(pmax(d0, A)))) / as.numeric(d1 - d0)
  })
}

# La série réelle : 297 mois, janvier 2002 à septembre 2026 ; pi = inflation mensuelle en %.
I <- read.csv("ipc_alger_2002_2026.csv")$indice; N <- length(I); pi <- c(NA, 100 * (I[-1] / I[-N] - 1)); r <- parts_ramadan(N + 13)

# La référence du projet (module 3) : 12 mois, deux retards, Ramadan du mois et du mois d'avant, par moindres carrés.
reference <- function(fin) {
  t <- 4:fin; X <- cbind(diag(12)[(t - 1) %% 12 + 1, ], pi[t - 1], pi[t - 2], r[t + 1], r[t])
  b <- as.vector(solve(crossprod(X), crossprod(X, pi[t]))); list(b = b, s = sqrt(sum((pi[t] - X %*% b)^2) / (length(t) - 16)))
}

# Inflation cumulée prévue sur H mois (o mois connus), et écart-type normal de son erreur : sigma x racine(somme des c_j^2),
# où c_j = psi_0 + ... + psi_j (les chocs s'additionnent dans le cumul).
prevoir <- function(m, o, H) {
  b <- m$b; y1 <- pi[o]; y2 <- pi[o - 1]; J <- 1
  for (t in o + 1:H) { v <- b[(t - 1) %% 12 + 1] + b[13] * y1 + b[14] * y2 + b[15] * r[t + 1] + b[16] * r[t]; y2 <- y1; y1 <- v; J <- J * (1 + v / 100) }
  psi <- c(1, b[13]); while (length(psi) < H) { k <- length(psi); psi <- c(psi, b[13] * psi[k] + b[14] * psi[k - 1]) }
  c(100 * (J - 1), m$s * sqrt(sum(cumsum(psi[1:H])^2)))
}

# Trois intervalles à 80 % pour l'inflation cumulée des H mois suivants, chaque mois depuis janvier 2008 :
#   "normal"  : la référence du module 3, plus ou moins 1,28 écart-type ;
#   "complet" : régression quantile. H = 1 : les 16 variables de la référence, chaque janvier ;
#               H = 12 : une constante et l'inflation des 12 derniers mois, chaque mois ;
#   "sobre"   : la référence, plus les quantiles à 10 et 90 % de ses erreurs déjà connues (au moins 36).
# Colonnes : origine o (mois connus), observé y, puis bas et haut de chaque méthode.
DEBUT <- 72; NOMS <- c("normal", "complet", "sobre"); ETIQUETTES <- c("normal ", "complet", "sobre  ")
cumul <- function(o, H) 100 * (I[o + H] / I[o] - 1)
variables <- function(t) cbind(diag(12)[(t - 1) %% 12 + 1, , drop = FALSE], pi[t - 1], pi[t - 2], r[t + 1], r[t])
intervalles <- function(H) {
  O <- DEBUT:(N - H); y <- cumul(O, H); A <- lapply(seq(DEBUT, N - 1, 12), reference); z <- qnorm(0.9)
  P <- t(sapply(O, function(o) prevoir(A[[(o - DEBUT) %/% 12 + 1]], o, H))); e <- y - P[, 1]; L <- matrix(NA, length(O), 4)
  for (i in seq_along(O)) {
    o <- O[i]
    if (H == 1) { if (i == 1 || o %% 12 == 0) { t <- 4:o; X <- variables(t); b <- sapply(c(0.1, 0.9), function(q) regression_quantile(X, pi[t], q)) }; x <- variables(o + 1) }
    else { k <- 13:(o - H); X <- cbind(1, cumul(k - 12, 12)); b <- sapply(c(0.1, 0.9), function(q) regression_quantile(X, cumul(k, H), q)); x <- cbind(1, cumul(o - 12, 12)) }
    L[i, 1:2] <- sort(x %*% b)                                                                     # bords remis dans l'ordre s'ils se croisent
    if (i > 36 + H) { c <- e[1:(i - H)]; L[i, 3:4] <- P[i, 1] + sapply(c(0.1, 0.9), function(q) regression_quantile(matrix(1, length(c)), c, q)) }
  }
  cbind(O, y, P[, 1] - z * P[, 2], P[, 1] + z * P[, 2], L)
}

# Comparer deux scores (Diebold et Mariano), comme en 4.1 : écart moyen et t, avec H - 1 autocovariances.
test_ecart <- function(d, H) {
  n <- length(d); z <- d - mean(d); v <- sum(z^2) / n
  if (H > 1) for (k in 1:(H - 1)) v <- v + 2 * (1 - k / H) * sum(z[-(1:k)] * z[1:(n - k)]) / n
  c(mean(d), mean(d) / sqrt(v / n))
}
tableau <- function(H) {
  T <- intervalles(H)
  for (p in list(c(192, 228, "2018-2020"), c(228, 288, "2021-2025"))) for (j in 1:3) {
    w <- T[, 1] >= as.numeric(p[1]) & T[, 1] + H <= as.numeric(p[2]); y <- T[w, 2]; l <- T[w, 2 * j + 1]; u <- T[w, 2 * j + 2]; s <- score(y, l, u); if (j == 1) s1 <- s
    dire(p[3], ", ", ETIQUETTES[j], " : ", bilan(y, l, u), " ; dessous ", f(100 * mean(y < l), 1), " %, dessus ", f(100 * mean(y > u), 1), " %",
         if (j > 1) { q <- test_ecart(s - s1, H); paste0(" ; écart au normal ", f(q[1], 2), ", t = ", f(q[2], 2)) } else "")
  }
}

partie1 <- function() {
  y <- c(1, 2, 3, 5, 9)
  for (tau in c(0.5, 0.7, 0.9)) dire("tau = ", f(tau, 1), " : perte totale en q = 1, 2, 3, 5, 9 : ", paste(f(sapply(y, function(q) sum(perte(y, q, tau))), 1), collapse = " "), " ; régression quantile : ", f(regression_quantile(matrix(1, 5), y, tau), 1))
}

# Éventail : y = 1 + 2 x + (0,5 + x) e, avec x entre 0 et 2 et e normale. 400 observations, puis 20 000 nouvelles.
partie2 <- function() {
  tirer <- function(graine, n) { u <- matrix(uniformes(graine, 2 * n), 2); x <- 2 * u[1, ]; list(x = x, y = 1 + 2 * x + (0.5 + x) * qnorm(u[2, ])) }
  A <- tirer(4201, 400); T <- tirer(4202, 20000); X <- cbind(1, A$x); XT <- cbind(1, T$x); b <- list()
  for (tau in c(0.1, 0.5, 0.9)) { b[[f(tau, 1)]] <- regression_quantile(X, A$y, tau); v <- b[[f(tau, 1)]]; dire("tau = ", f(tau, 1), " : constante ", f(v[1], 2), " (vraie ", f(1 + 0.5 * qnorm(tau), 2), "), pente ", f(v[2], 2), " (vraie ", f(2 + qnorm(tau), 2), ")") }
  m <- as.vector(solve(crossprod(X), crossprod(X, A$y))); s <- sqrt(sum((A$y - X %*% m)^2) / 398); dire("moindres carrés : constante ", f(m[1], 2), ", pente ", f(m[2], 2), ", écart-type ", f(s, 2))
  Q <- list("normal  " = cbind(XT %*% m - qnorm(0.9) * s, XT %*% m + qnorm(0.9) * s), "quantile" = cbind(XT %*% b[["0.1"]], XT %*% b[["0.9"]]), "vrai    " = cbind(1 + 2 * T$x - qnorm(0.9) * (0.5 + T$x), 1 + 2 * T$x + qnorm(0.9) * (0.5 + T$x)))
  for (k in names(Q)) { l <- Q[[k]][, 1]; u <- Q[[k]][, 2]; h <- T$y < l | T$y > u; dire(k, " : ", bilan(T$y, l, u), " ; hors pour x < 0,5 : ", f(100 * mean(h[T$x < 0.5]), 1), " %, pour x > 1,5 : ", f(100 * mean(h[T$x > 1.5]), 1), " %") }
}

# Une courbe : y = sin(2 pi x) + (0,1 + 0,6 x) e, avec x entre 0 et 1. Droites quantiles contre réseau quantile.
partie3 <- function() {
  tirer <- function(graine, n) { u <- matrix(uniformes(graine, 2 * n), 2); x <- u[1, ]; list(x = x, y = sin(2 * base::pi * x) + (0.1 + 0.6 * x) * qnorm(u[2, ])) }
  A <- tirer(4203, 400); T <- tirer(4204, 20000); X <- cbind(1, A$x); XT <- cbind(1, T$x); g <- reseau_quantile(4 * A$x - 2, A$y, 10, 3000, 4205); s <- qnorm(0.9) * (0.1 + 0.6 * T$x)
  Q <- list("droites" = cbind(XT %*% regression_quantile(X, A$y, 0.1), XT %*% regression_quantile(X, A$y, 0.9)), "réseau " = g(4 * T$x - 2), "vrai   " = cbind(sin(2 * base::pi * T$x) - s, sin(2 * base::pi * T$x) + s))
  for (k in names(Q)) { l <- Q[[k]][, 1]; u <- Q[[k]][, 2]; h <- T$y < l | T$y > u; dire(k, " : ", bilan(T$y, l, u), " ; hors par quart de x : ", paste(f(100 * tapply(h, pmin(floor(4 * T$x), 3), mean), 1), collapse = " ")) }
}

# Trop de coefficients : y est un bruit normal sans lien avec les 15 variables. Part hors de l'intervalle, sur l'échantillon et en dehors.
partie4 <- function(reps = 100) for (p in c(2, 16)) for (n in c(60, 120, 240, 480)) {
  z <- matrix(qnorm(uniformes(4206, reps * (n + 50) * p)), p); a <- d <- 0
  for (k in seq_len(reps)) {
    V <- t(z[, (k - 1) * (n + 50) + 1:(n + 50)]); y <- V[, p]; X <- cbind(1, V[, -p]); i <- 1:n
    B <- sapply(c(0.1, 0.9), function(q) regression_quantile(X[i, ], y[i], q)); h <- y < X %*% B[, 1] | y > X %*% B[, 2]; a <- a + mean(h[i] & abs(y[i] - X[i, ] %*% B[, 1]) > 1e-9 & abs(y[i] - X[i, ] %*% B[, 2]) > 1e-9); d <- d + mean(h[-i])
  }
  dire(sprintf("%2d", p), " coefficients, n = ", sprintf("%3d", n), " : hors ", f(100 * a / reps, 1), " % sur l'échantillon, ", f(100 * d / reps, 1), " % sur de nouvelles données")
}

partie5 <- function() {
  tableau(1)
}

partie6 <- function() {
  tableau(12)
}

# Les pentes : inflation des 12 mois suivants selon l'inflation des 12 derniers mois, sur toutes les données (origines de janvier 2003 à septembre 2025).
partie7 <- function() {
  k <- 13:(N - 12); x <- cumul(k - 12, 12); y <- cumul(k, 12); dire(length(k), " observations qui se chevauchent")
  for (tau in c(0.1, 0.25, 0.5, 0.75, 0.9)) { b <- regression_quantile(cbind(1, x), y, tau); dire("tau = ", f(tau, 2), " : constante ", f(b[1], 2), ", pente ", f(b[2], 2), " ; quantile prévu si l'inflation passée vaut 2, 5, 9 % : ", paste(f(b[1] + b[2] * c(2, 5, 9), 1), collapse = " ")) }
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
