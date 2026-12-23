# ============================================================================================
#  Module 4, séance 4.5 — Les ruptures de niveau
#  Surveiller les erreurs (CUSUM), tester une rupture (sup-F), suivre un niveau qui bouge (filtre de Kalman)
#  Partie 1 : nombres inventés ; 2 et 3 : SIMULATION ; 4 à 7 : données RÉELLES (IPC d'Alger, ONS et Banque d'Algérie)
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m4s05.R        toutes les parties ;   Rscript tp_m4s05.R 5    une seule partie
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

# Surveillance CUSUM (Page, 1954) des erreurs réduites z. haut : somme des dépassements vers le haut ; bas : vers le bas.
# k : tolérance par mois ; h : seuil d'alarme. Après une alarme, les deux compteurs repartent de zéro.
cusum <- function(z, k, h) {
  a <- b <- 0; H <- B <- numeric(length(z)); alarme <- integer(length(z))
  for (i in seq_along(z)) {
    a <- max(0, a + z[i] - k); b <- max(0, b - z[i] - k); H[i] <- a; B[i] <- b
    if (a > h || b > h) { alarme[i] <- if (a > h) 1L else -1L; a <- b <- 0 }
  }
  list(haut = H, bas = B, alarme = alarme)
}

# Test sup-F (Quandt ; Andrews, 1993) : une rupture de la constante à une date inconnue, entre 15 % et 85 % de l'échantillon.
# X : régresseurs qui restent stables. Pour chaque date, F compare la régression avec et sans la marche ; on garde le plus grand.
marches <- function(X) {
  n <- nrow(X); d <- (floor(0.15 * n) + 1):floor(0.85 * n); D <- sapply(d, function(j) as.numeric(1:n >= j))     # j : premier mois du nouveau niveau
  E <- D - X %*% solve(crossprod(X), crossprod(X, D)); list(d = d, E = E, s = colSums(E^2), n = n, p = ncol(X), X = X)
}
sup_F <- function(m, y) {
  u <- y - m$X %*% solve(crossprod(m$X), crossprod(m$X, y)); g <- as.vector(t(m$E) %*% u)^2 / m$s; F <- g / ((sum(u^2) - g) / (m$n - m$p - 1)); c(max(F), m$d[which.max(F)], F)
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

# Niveau mobile (Harvey, 1989) : pi_t = niveau_t + saison + Ramadan + bruit ; niveau_t = niveau_(t-1) + choc. q = variance du choc / variance du bruit.
# État : le niveau, 11 effets de mois (somme nulle), 2 effets du Ramadan. Départ très vague ; les 17 premiers mois ne comptent pas dans la vraisemblance.
# Sortie, pour chaque mois : état estimé, sa variance (en unités de bruit), variance du bruit, log-vraisemblance cumulée.
rm0 <- mean(r[2:200]); regresseurs <- function(t) { D <- diag(12)[(t - 1) %% 12 + 1, , drop = FALSE]; cbind(1, D[, -1, drop = FALSE] - D[, 1], r[t + 1] - rm0, r[t] - rm0) }
kalman <- function(q) {
  G <- regresseurs(1:N); a <- rep(0, 14); P <- diag(14) * 1e4; ss <- ll <- 0; m <- 0; A <- vector("list", N)
  for (t in 2:N) {
    P[1, 1] <- P[1, 1] + (t > 2) * q; g <- G[t, ]; v <- pi[t] - sum(g * a); Pg <- as.vector(P %*% g); F <- sum(g * Pg) + 1; K <- Pg / F
    a <- a + K * v; P <- P - outer(K, Pg); if (t > 18) { ss <- ss + v^2 / F; ll <- ll + log(F); m <- m + 1 }
    A[[t]] <- list(a = a, P = P, s2 = ss / max(m, 1), L = if (m > 0) -0.5 * (m * log(ss / m) + ll) else NA)
  }
  A
}
QS <- c(0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
prevoir_niveau <- function(A, q, o, H) {                     # inflation cumulée des H mois suivants, et écart-type de l'erreur
  G <- regresseurs(o + 1:H); z <- A[[o]]; c <- colSums(G); c(100 * (prod(1 + G %*% z$a / 100) - 1), sqrt(z$s2 * (sum(c * (z$P %*% c)) + H + q * sum((1:H)^2))))
}

# Erreurs à un mois de la référence, réduites par l'écart-type annoncé : origines de janvier 2008 à août 2026.
cumul <- function(o, H) 100 * (I[o + H] / I[o] - 1); nom_mois <- function(t) sprintf("%02d/%d", (t - 1) %% 12 + 1, 2002 + (t - 1) %/% 12)
erreurs_reduites <- function() { A <- lapply(seq(72, N - 1, 12), reference); sapply(72:(N - 1), function(o) { p <- prevoir(A[[(o - 72) %/% 12 + 1]], o, 1); (cumul(o, 1) - p[1]) / p[2] }) }

# Régresseurs stables du sup-F : les douze mois et les deux effets du Ramadan.
stables <- function(t) cbind(diag(12)[(t - 1) %% 12 + 1, ], r[t + 1], r[t])

partie1 <- function() {
  z <- c(0.8, 1.5, -0.2, 1.9, 1.2, 1.1); C <- cusum(z, 0.5, 3); dire("CUSUM, k = 0,5, h = 3 : compteur ", paste(f(C$haut, 1), collapse = " "), " ; alarme au mois ", which(C$alarme != 0)[1])
  a <- 4; P <- 1; for (y in c(6, 5.5, 3.75)) { K <- P / (P + 3); a <- a + K * (y - a); P <- (1 - K) * P + 0.25; dire("Kalman, observation ", f(y, 2), " : gain ", f(K, 2), ", niveau ", f(a, 2), ", variance avant le mois suivant ", f(P, 2)) }
}

# Laboratoire CUSUM : 2000 histoires de 120 mois. Sans rupture : part des histoires avec une fausse alarme. Avec une hausse de delta écarts-types
# dès le premier mois : délai médian, part détectée en 12 et 24 mois.
partie2 <- function(reps = 2000) {
  z <- matrix(qnorm(uniformes(4501, reps * 120)), 120)
  premiere <- function(z, k, h) { a <- b <- rep(0, ncol(z)); T <- rep(Inf, ncol(z)); for (i in 1:120) { a <- pmax(0, a + z[i, ] - k); b <- pmax(0, b - z[i, ] - k); s <- is.infinite(T) & (a > h | b > h); T[s] <- i }; T }
  for (p in list(c(0.5, 4), c(0.5, 5), c(0.25, 8))) {
    dire("k = ", f(p[1], 2), ", h = ", f(p[2], 0), " : fausse alarme en dix ans ", f(100 * mean(premiere(z, p[1], p[2]) <= 120), 1), " %")
    for (d in c(0.5, 1, 2)) { T <- premiere(z + d, p[1], p[2]); dire("   hausse de ", f(d, 1), " écart-type : délai médian ", f(sort(T)[reps / 2], 0), " mois, détectée en 12 mois ", f(100 * mean(T <= 12), 1), " %, en 24 mois ", f(100 * mean(T <= 24), 1), " %") }
  }
}

# Laboratoire sup-F, avec les mois et le Ramadan d'Alger comme régresseurs (295 mois). Seuil à 5 % sans rupture ; puissance avec trois ruptures.
partie3 <- function(reps = 1000) {
  t <- 3:N; n <- length(t); m <- marches(stables(t)); z <- matrix(qnorm(uniformes(4502, reps * n)), n); S <- apply(z, 2, function(y) sup_F(m, y)[1]); s <- sort(S)[ceiling(0.95 * reps)]
  dire(n, " mois, ", length(m$d), " dates essayées ; seuil du sup-F à 5 % : ", f(s, 2), " ; seuil si la date était connue : ", f(qf(0.95, 1, n - 15), 2), " ; sup-F dépasse ce dernier dans ", f(100 * mean(S > qf(0.95, 1, n - 15)), 1), " % des cas")
  for (c in list(c(150, n, 0.5, 1), c(226, n, 0.5, 2), c(226, 261, 0.5, 3), c(226, 261, 1, 3))) { P <- mean(apply(z, 2, function(y) { w <- c[1]:c[2]; y[w] <- y[w] + c[3]; sup_F(m, y)[1] }) > s); dire("hausse de ", f(c[3], 1), " écart-type, ", c("durable, au milieu", "durable, depuis décembre 2020", "36 mois seulement, puis retour")[c[4]], " : rupture détectée ", f(100 * P, 1), " %") }
}

partie4 <- function() {
  z <- erreurs_reduites(); o <- 72:(N - 1)
  for (p in list(c(0.5, 4), c(0.5, 5), c(0.25, 8))) { a <- cusum(z, p[1], p[2])$alarme; dire("k = ", f(p[1], 2), ", h = ", f(p[2], 0), " : alarmes ", paste(paste0(nom_mois(o[a != 0] + 1), ifelse(a[a != 0] > 0, " (hausse)", " (baisse)")), collapse = ", ")) }
  an <- 2002 + o %/% 12; for (b in list(c(2008, 2017), c(2018, 2020), c(2021, 2023), c(2024, 2025))) { w <- an >= b[1] & an <= b[2]; dire(b[1], "-", b[2], " : erreur réduite moyenne ", f(mean(z[w]), 2)) }
}

partie5 <- function() {
  for (g in list(c(3, N), c(3, 228), c(121, N))) { t <- g[1]:g[2]; F <- sup_F(marches(stables(t)), pi[t]); dire(nom_mois(g[1]), " à ", nom_mois(g[2]), " : sup-F ", f(F[1], 2), ", meilleure date ", nom_mois(t[F[2]]), if (g[2] == N) paste0(" ; F en 09/2020 : ", f(F[2 + 226 - g[1] - floor(0.15 * length(t))], 2)) else "") }
}

partie6 <- function() {
  A <- lapply(QS, kalman); for (fin in c(192, 228, 252, N)) { L <- sapply(A, function(a) a[[fin]]$L); dire("données jusqu'à ", nom_mois(fin), " : q le plus vraisemblable ", format(QS[which.max(L)], scientific = FALSE), " ; perte de log-vraisemblance pour q = 0 : ", f(max(L) - L[1], 2), ", pour q = 0,01 : ", f(max(L) - L[6], 2)) }
  for (o in c(192, 228, 240, 252, 264, 276, 288, N)) dire("niveau en ", nom_mois(o), ", en % par an : q = 0 : ", f(12 * A[[1]][[o]]$a[1], 1), " ; q = 0,001 : ", f(12 * A[[4]][[o]]$a[1], 1), " ; q = 0,01 : ", f(12 * A[[6]][[o]]$a[1], 1))
}

# Prévisions de 2018 à 2025 : la référence, puis le niveau mobile avec q estimé chaque janvier, puis avec q fixé.
partie7 <- function() {
  A <- lapply(QS, kalman); B <- lapply(seq(72, N - 1, 12), reference); z <- qnorm(0.9)
  for (H in c(1, 12)) {
    o <- 192:(288 - H); y <- cumul(o, H); L <- list("référence" = sapply(o, function(k) prevoir(B[[(k - 72) %/% 12 + 1]], k, H)), "q estimé " = sapply(o, function(k) { j <- which.max(sapply(A, function(a) a[[k - k %% 12]]$L)); prevoir_niveau(A[[j]], QS[j], k, H) }))
    for (j in c(1, 4, 6, 8)) L[[c("q = 0    ", "", "", "q = 0.001", "", "q = 0.01 ", "", "q = 0.1  ")[j]]] <- sapply(o, function(k) prevoir_niveau(A[[j]], QS[j], k, H))
    noms <- c("référence", "q estimé ", names(L)[3:6]); for (j in seq_along(L)) { P <- L[[j]]; a <- o + H <= 228; b <- o >= 228; g <- function(w) bilan(y[w], P[1, w] - z * P[2, w], P[1, w] + z * P[2, w]); dire(sprintf("%2d", H), " mois, ", noms[j], " : 2018-2020 ", g(a), " ; 2021-2025 ", g(b)) }
  }
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
