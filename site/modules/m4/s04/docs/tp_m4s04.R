# ============================================================================================
#  Module 4, séance 4.4 — Les réseaux qui doutent
#  Plusieurs réseaux au lieu d'un, dropout : séparer le bruit et le doute
#  Partie 1 : nombres inventés ; 2 et 3 : SIMULATION ; 4 à 7 : données RÉELLES (IPC d'Alger, ONS et Banque d'Algérie)
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m4s04.R        toutes les parties ;   Rscript tp_m4s04.R 5    une seule partie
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

# Score d'intervalle à 80 % (séance 4.1), et bilan : part hors, largeur moyenne, score moyen.
score <- function(y, l, u, alpha = 0.2) (u - l) + 2 / alpha * (pmax(l - y, 0) + pmax(y - u, 0))
bilan <- function(y, l, u) paste0("hors ", f(100 * mean(y < l | y > u), 1), " %, largeur ", f(mean(u - l), 2), ", score ", f(mean(score(y, l, u)), 2))

# Réseau à deux sorties : la prévision mu et le logarithme de la variance s (Nix et Weigend, 1994).
# Perte : 1/2 [ s + (y - mu)^2 / exp(s) ] ; gradient écrit à la main ; Adam sur tout l'échantillon ; decrois : pénalité sur les poids.
# Le pas de descente diminue jusqu'à zéro : l'apprentissage se pose, et les deux langages donnent le même résultat.
# Z : tirages normaux pour le départ. p > 0 : dropout, à chaque pas un masque éteint chaque neurone avec probabilité p (U : uniformes).
nb_poids <- function(d, H) d * H + 3 * H
reseau <- function(X, y, H, pas, Z, echelle, decrois = 0, p = 0, U = NULL, taux = 0.01) {
  n <- length(y); d <- ncol(X); w <- list(matrix(Z[1:(d * H)], d) * echelle, Z[d * H + 1:H] * echelle, matrix(Z[d * H + H + 1:(2 * H)], H) * 0.3, c(mean(y), log(mean((y - mean(y))^2)))); m <- lapply(w, `*`, 0); v <- m
  for (k in seq_len(pas)) {
    a <- if (p > 0) (U[(k - 1) * H + 1:H] >= p) / (1 - p) else rep(1, H)
    C <- tanh(X %*% w[[1]] + rep(w[[2]], each = n)) * rep(a, each = n); S <- C %*% w[[3]] + rep(w[[4]], each = n); e <- y - S[, 1]; q <- exp(-S[, 2])
    G <- cbind(-e * q, 0.5 * (1 - e^2 * q)) / n; D <- (G %*% t(w[[3]])) * (rep(a, each = n) - ifelse(rep(a, each = n) > 0, C^2 / rep(pmax(a, 1e-300), each = n), 0))
    g <- list(t(X) %*% D + decrois * w[[1]], colSums(D), t(C) %*% G + decrois * w[[3]], colSums(G))
    for (i in 1:4) { m[[i]] <- 0.9 * m[[i]] + 0.1 * g[[i]]; v[[i]] <- 0.999 * v[[i]] + 0.001 * g[[i]]^2; w[[i]] <- w[[i]] - taux * (1 - (k - 1) / pas) * (m[[i]] / (1 - 0.9^k)) / (sqrt(v[[i]] / (1 - 0.999^k)) + 1e-8) }
  }
  w
}
sortie <- function(w, X, a = 1) { S <- (tanh(X %*% w[[1]] + rep(w[[2]], each = nrow(X))) * rep(a, each = nrow(X))) %*% w[[3]] + rep(w[[4]], each = nrow(X)); list(mu = S[, 1], v = exp(S[, 2])) }

# Réunir plusieurs avis : prévision = moyenne des mu ; bruit = moyenne des variances ; doute = variance des mu.
reunir <- function(L) { mu <- sapply(L, `[[`, "mu"); v <- sapply(L, `[[`, "v"); m <- rowMeans(mu); list(m = m, bruit = rowMeans(v), doute = rowMeans((mu - m)^2)) }
bords <- function(A, z = qnorm(0.9)) { s <- sqrt(A$bruit + A$doute); list(l = A$m - z * s, u = A$m + z * s) }

# Ensemble de K réseaux : mêmes données, départs différents. Dropout : un seul réseau, T passages, un masque par passage.
ensemble <- function(X, y, XT, K, H, pas, graine, echelle, decrois) { q <- nb_poids(ncol(X), H); Z <- qnorm(uniformes(graine, K * q)); lapply(1:K, function(k) sortie(reseau(X, y, H, pas, Z[(k - 1) * q + 1:q], echelle, decrois), XT)) }
avec_dropout <- function(X, y, XT, H, pas, graine, echelle, decrois, p, T = 200) {
  w <- reseau(X, y, H, pas, qnorm(uniformes(graine, nb_poids(ncol(X), H))), echelle, decrois, p, uniformes(graine + 1000, pas * H)); U <- matrix(uniformes(graine + 2000, T * H), H)
  lapply(1:T, function(t) sortie(w, XT, (U[, t] >= p) / (1 - p)))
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

# Les réseaux à Alger. Réestimés chaque janvier de 2018 à 2025, avec les seules données connues ; variables centrées et réduites.
#   H = 1 : les 16 variables de la référence ; H = 12 : l'inflation des 12 derniers mois seule, pour prévoir les 12 suivants.
# Réglages (6 neurones, 300 pas, pénalité 0,03, dropout 10 % avec 12 neurones) choisis avant 2021. Colonnes : o, y, m et s de la référence, puis avis.
cumul <- function(o, H) 100 * (I[o + H] / I[o] - 1)
variables <- function(t) cbind(diag(12)[(t - 1) %% 12 + 1, , drop = FALSE], pi[t - 1], pi[t - 2], r[t + 1], r[t])
avis_alger <- function(H, K = 10) {
  R <- list(o = NULL, y = NULL, ref = NULL, ens = NULL, dro = NULL)
  for (f in seq(192, 276, 12)) {
    o <- f:min(f + 11, 288 - H); b <- reference(f)
    if (H == 1) { t <- 4:f; X <- variables(t); y <- pi[t]; XT <- variables(o + 1) } else { k <- 13:(f - H); X <- cbind(cumul(k - 12, 12)); y <- cumul(k, H); XT <- cbind(cumul(o - 12, 12)) }
    m <- colMeans(X); s <- sqrt(colMeans((X - rep(m, each = nrow(X)))^2)); my <- mean(y); sy <- sqrt(mean((y - my)^2)); X <- (X - rep(m, each = nrow(X))) / rep(s, each = nrow(X)); XT <- (XT - rep(m, each = nrow(XT))) / rep(s, each = nrow(XT)); y <- (y - my) / sy
    remettre <- function(L) lapply(L, function(a) list(mu = my + sy * a$mu, v = sy^2 * a$v))
    E <- remettre(ensemble(X, y, XT, K, 6, 300, 4400 + f, 0.3, 0.03)); D <- remettre(avec_dropout(X, y, XT, 12, 300, 4401 + f, 0.3, 0.03, 0.1))
    R$o <- c(R$o, o); R$y <- c(R$y, cumul(o, H)); R$ref <- cbind(R$ref, sapply(o, function(q) prevoir(b, q, H))); R$ens <- c(R$ens, list(E)); R$dro <- c(R$dro, list(D))
  }
  coller <- function(L) lapply(seq_along(L[[1]]), function(k) list(mu = unlist(lapply(L, function(a) a[[k]]$mu)), v = unlist(lapply(L, function(a) a[[k]]$v))))
  R$ens <- coller(R$ens); R$dro <- coller(R$dro); R
}
PERIODES <- list(c(192, 228, "2018-2020"), c(228, 288, "2021-2025"))
tableau <- function(H) {
  R <- avis_alger(H); N3 <- list("référence" = list(m = R$ref[1, ], bruit = R$ref[2, ]^2, doute = 0 * R$y), "un réseau" = reunir(R$ens[1]), "ensemble " = reunir(R$ens), "dropout  " = reunir(R$dro))
  for (p in PERIODES) { w <- R$o >= as.numeric(p[1]) & R$o + H <= as.numeric(p[2])
    for (k in seq_along(N3)) { A <- N3[[k]]; B <- bords(A); dire(p[3], ", ", c("référence", "un réseau", "ensemble ", "dropout  ")[k], " : ", bilan(R$y[w], B$l[w], B$u[w]), " ; bruit ", f(sqrt(mean(A$bruit[w])), 2), ", doute ", f(sqrt(mean(A$doute[w])), 2), ", erreur ", f(sqrt(mean((R$y[w] - A$m[w])^2)), 2)) } }
}

# Un trou dans les données : y = sin(3 x) + 0,15 e ; 120 points entre -1 et -0,2 et entre 0,4 et 1 ; rien au milieu, rien au-delà de 1.
# Dix échantillons ; on juge avec 40 nouvelles observations en chacun des 121 points de la grille.
F0 <- function(x) sin(3 * x)
echantillon <- function(k) { u <- matrix(uniformes(4410 + k, 240), 2); x <- ifelse(u[1, ] < 0.5, -1 + 1.6 * u[1, ], 0.4 + 1.2 * (u[1, ] - 0.5)); list(x = x, y = F0(x) + 0.15 * qnorm(u[2, ])) }
avis_trou <- function(k, g, K = 10) { A <- echantillon(k); X <- cbind(A$x); G <- cbind(g); list(ensemble(X, A$y, G, K, 10, 1000, 4430 + k, 2, 0), avec_dropout(X, A$y, G, 20, 1000, 4450 + k, 2, 0, 0.1)) }

partie1 <- function() {
  mu <- c(4.0, 4.4, 3.8, 4.6, 4.2); A <- reunir(lapply(mu, function(m) list(mu = c(m, m), v = c(0.36, 0.36)))); y <- 4.5
  dire("cinq réseaux : moyenne ", f(A$m[1], 2), ", bruit ", f(A$bruit[1], 2), ", doute ", f(A$doute[1], 2), " ; intervalle à 80 % : ", f(bords(A)$l[1], 2), " à ", f(bords(A)$u[1], 2), " (sans le doute : ", f(4.2 - qnorm(0.9) * 0.6, 2), " à ", f(4.2 + qnorm(0.9) * 0.6, 2), ")")
  dire("si y = 4,5 : erreur quadratique moyenne des réseaux ", f(mean((y - mu)^2), 2), " ; de leur moyenne ", f((y - mean(mu))^2, 2), " ; différence = doute ", f(mean((y - mu)^2) - (y - mean(mu))^2, 2))
  s <- c(1, 1 + 2 * 2, 1 + 2 * 1, 1 + 2 * 2 + 2 * 1); dire("dropout, quatre masques : sorties ", paste(f(s, 0), collapse = " "), " ; moyenne ", f(mean(s), 0), ", variance ", f(mean((s - mean(s))^2), 0))
}

partie2 <- function() {
  g <- -1 + (0:120) / 48; z <- cut(g, c(-1.01, -0.2, 0.3999, 1, 1.6), labels = FALSE); noms <- c("données à gauche", "trou", "données à droite", "au-delà"); T <- array(0, c(3, 4, 4))
  for (k in 1:10) {
    L <- avis_trou(k, g); e <- matrix(0.15 * qnorm(uniformes(4470 + k, 40 * 121)), 121); C <- list(reunir(L[[1]][1]), reunir(L[[1]]), reunir(L[[2]]))
    for (j in 1:3) { B <- bords(C[[j]]); h <- rowMeans(F0(g) + e < B$l | F0(g) + e > B$u); for (q in 1:4) { w <- z == q; T[j, q, ] <- T[j, q, ] + c(mean(h[w]), mean(C[[j]]$bruit[w]), mean(C[[j]]$doute[w]), mean((C[[j]]$m[w] - F0(g[w]))^2)) / 10 } }
  }
  for (j in 1:3) for (q in 1:4) dire(c("un réseau", "ensemble ", "dropout  ")[j], ", ", noms[q], " : hors ", f(100 * T[j, q, 1], 1), " %, bruit ", f(sqrt(T[j, q, 2]), 2), ", doute ", f(sqrt(T[j, q, 3]), 2), ", erreur sur la vraie courbe ", f(sqrt(T[j, q, 4]), 2))
}

# Combien de réseaux ? Même laboratoire, premier échantillon, ensembles de 1 à 20 réseaux.
partie3 <- function() {
  g <- -1 + (0:120) / 48; L <- avis_trou(1, g, 20)[[1]]; t <- g > -0.2 & g < 0.3999
  for (K in c(1, 2, 5, 10, 20)) { A <- reunir(L[1:K]); dire(sprintf("%2d", K), if (K == 1) " réseau " else " réseaux", " : doute dans le trou ", f(sqrt(mean(A$doute[t])), 3), ", doute dans les données ", f(sqrt(mean(A$doute[!t & g <= 1])), 3), " ; erreur dans le trou ", f(sqrt(mean((A$m - F0(g))[t]^2)), 3)) }
}

partie4 <- function() {
  tableau(1)
}

# Combien de réseaux à Alger ? Un mois, 2021-2025. Erreur moyenne des réseaux = erreur de l'ensemble + doute.
partie5 <- function() {
  R <- avis_alger(1, 20); w <- R$o >= 228
  for (K in c(1, 2, 5, 10, 20)) { A <- reunir(R$ens[1:K]); B <- bords(A); e1 <- mean(sapply(R$ens[1:K], function(a) mean((R$y[w] - a$mu[w])^2))); dire(sprintf("%2d", K), if (K == 1) " réseau " else " réseaux", " : ", bilan(R$y[w], B$l[w], B$u[w]), " ; erreur quadratique d'un réseau ", f(e1, 2), " = ensemble ", f(mean((R$y[w] - A$m[w])^2), 2), " + doute ", f(mean(A$doute[w]), 2)) }
}

partie6 <- function() {
  tableau(12)
}

# Le doute annonce-t-il l'erreur ? 96 mois de 2018 à 2025, coupés en deux selon le doute de l'ensemble.
partie7 <- function() {
  for (H in c(1, 12)) {
    R <- avis_alger(H); A <- reunir(R$ens); w <- R$o + H <= 288; d <- sqrt(A$doute[w]); e <- abs(R$y - A$m)[w]; h <- d > sort(d)[length(d) %/% 2]
    dire(sprintf("%2d", H), " mois : erreur absolue moyenne quand le doute est faible ", f(mean(e[!h]), 2), ", quand il est fort ", f(mean(e[h]), 2), " ; corrélation des rangs ", f(cor(rank(d), rank(e)), 2), " ; doute moyen ", f(mean(d), 2))
  }
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
