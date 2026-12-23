# ============================================================================================
#  Module 4, séance 4.1 — Que vaut un intervalle ?
#  Couverture, largeur, score d'intervalle : juger une prévision qui dit son incertitude
#  Partie 1 : nombres inventés ; 2 et 3 : SIMULATION ; 4 : calcul exact ; 5 à 7 : données RÉELLES (IPC d'Alger, ONS et Banque d'Algérie)
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m4s01.R        toutes les parties ;   Rscript tp_m4s01.R 5    une seule partie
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

# Score d'intervalle : largeur, plus une amende de 2/alpha par point de dépassement. Plus il est petit, mieux c'est.
largeur <- function(l, u) u - l
amende <- function(y, l, u, alpha) 2 / alpha * (pmax(l - y, 0) + pmax(y - u, 0))
score <- function(y, l, u, alpha) largeur(l, u) + amende(y, l, u, alpha)

# Score attendu quand y suit une loi normale centrée réduite et que l'intervalle est [-c ; c].
# Dépassement moyen d'un côté : phi(c) - c (1 - Phi(c)).
score_theorique <- function(c, alpha) 2 * c + 2 / alpha * 2 * (dnorm(c) - c * pnorm(-c))

# Deux tests sur la suite des sorties h (1 = hors de l'intervalle), par rapport de vraisemblance, loi du khi-deux à 1 degré :
# fréquence (Kupiec) : la part de sorties est-elle alpha ?  indépendance (Christoffersen) : une sortie en annonce-t-elle une autre ?
xlog <- function(n, p) if (n == 0) 0 else n * log(p)
test_frequence <- function(h, alpha) {
  n <- length(h); x <- sum(h); LR <- 2 * (xlog(x, x / n) + xlog(n - x, 1 - x / n) - xlog(x, alpha) - xlog(n - x, 1 - alpha))
  pchisq(LR, 1, lower.tail = FALSE)
}
test_independance <- function(h) {
  a <- h[-length(h)]; b <- h[-1]; n01 <- sum(!a & b); n00 <- sum(!a & !b); n11 <- sum(a & b); n10 <- sum(a & !b)
  p0 <- n01 / (n00 + n01); p1 <- n11 / (n10 + n11); p <- (n01 + n11) / length(b)
  LR <- 2 * (xlog(n01, p0) + xlog(n00, 1 - p0) + xlog(n11, p1) + xlog(n10, 1 - p1) - xlog(n01 + n11, p) - xlog(n00 + n10, 1 - p))
  c(p0, p1, pchisq(LR, 1, lower.tail = FALSE))
}

# Comparer deux scores (Diebold et Mariano) : moyenne des écarts divisée par son erreur-type, avec H - 1 autocovariances (Bartlett).
test_ecart <- function(d, H) {
  n <- length(d); z <- d - mean(d); v <- sum(z^2) / n
  if (H > 1) for (k in 1:(H - 1)) v <- v + 2 * (1 - k / H) * sum(z[-(1:k)] * z[1:(n - k)]) / n
  c(mean(d), mean(d) / sqrt(v / n))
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

# Trois prévisions de l'inflation cumulée sur H mois, faites chaque mois depuis janvier 2008, avec leur écart-type d'erreur :
#   "référence" : le modèle du module 3, réestimé chaque janvier ;
#   "moyenne"   : la moyenne des mêmes mois des années passées ; écart-type des écarts à ces moyennes ;
#   "naïve"     : la même période un an avant ; racine de la moyenne des carrés des erreurs passées de cette règle.
# Colonnes : origine o, valeur observée y, prévision m, écart-type s.
DEBUT <- 72; TEST <- 228
previsions <- function(H, methode) {
  x <- rep(NA_real_, N); o <- 1:(N - H); x[o] <- 100 * (I[o + H] / I[o] - 1); A <- lapply(seq(DEBUT, N - 1, 12), reference)
  t(sapply(DEBUT:(N - H), function(o) {
    k <- 1:(o - H); g <- (k - 1) %% 12
    if (methode == "référence") p <- prevoir(A[[(o - DEBUT) %/% 12 + 1]], o, H)
    if (methode == "moyenne") { m <- tapply(x[k], factor(g, 0:11), mean); p <- c(m[(o - 1) %% 12 + 1], sqrt(sum((x[k] - m[g + 1])^2) / (length(k) - 12))) }
    if (methode == "naïve") { j <- 13:(o - H); p <- c(x[o - 12], sqrt(mean((x[j] - x[j - 12])^2))) }
    c(o, x[o], p[1], p[2])
  }))
}

# Notes d'une méthode sur une période : sorties h, largeurs l, amendes a ; puis le tableau comparatif.
METHODES <- c("référence", "moyenne", "naïve"); ETIQUETTES <- c("référence", "moyenne  ", "naïve    "); names(ETIQUETTES) <- METHODES; PERIODES <- list(c(192, 228, "2018-2020"), c(228, 288, "2021-2025"))
fenetre <- function(P, H, p) P[P[, 1] >= as.numeric(p[1]) & P[, 1] + H <= as.numeric(p[2]), ]
noter <- function(P, alpha, k = 1) { q <- k * qnorm(1 - alpha / 2) * P[, 4]; list(h = abs(P[, 2] - P[, 3]) > q, l = 2 * q, a = amende(P[, 2], P[, 3] - q, P[, 3] + q, alpha)) }
tableau <- function(H, alpha) for (p in PERIODES) for (m in METHODES) {
  z <- noter(fenetre(previsions(H, m), H, p), alpha); if (m == "référence") ref <- z$l + z$a
  dire(p[3], ", ", ETIQUETTES[[m]], " : ", length(z$h), " prévisions, hors ", f(100 * mean(z$h), 1), " %, largeur ", f(mean(z$l), 2), " + amende ", f(mean(z$a), 2), " = score ", f(mean(z$l + z$a), 2),
       if (m != "référence") { q <- test_ecart(z$l + z$a - ref, H); paste0(" ; écart à la référence ", f(q[1], 2), ", t = ", f(q[2], 2)) } else "")
}

partie1 <- function() {
  y <- c(3.2, 5.0, 1.5, 4.1, 2.6); A <- score(y, 2, 4, 0.2); B <- score(y, 1, 6, 0.2)
  dire("observations : ", paste(f(y, 1), collapse = " ")); dire("A = [2 ; 4] : scores ", paste(f(A, 1), collapse = " "), " ; moyenne ", f(mean(A), 1), ", couverture ", f(100 * mean(y >= 2 & y <= 4), 0), " %")
  dire("B = [1 ; 6] : scores ", paste(f(B, 1), collapse = " "), " ; moyenne ", f(mean(B), 1), ", couverture ", f(100 * mean(y >= 1 & y <= 6), 0), " %")
}

partie2 <- function(n = 20000) {
  y <- qnorm(uniformes(4101, n))
  for (c in c(0.5, 0.8, 1, 1.28, 1.6, 2, 3)) dire("c = ", f(c, 2), " : couverture ", f(100 * (1 - 2 * pnorm(-c)), 1), " %, largeur ", f(2 * c, 2), " + amende ", f(score_theorique(c, 0.2) - 2 * c, 2), " = score ", f(score_theorique(c, 0.2), 2), " ; simulé ", f(mean(score(y, -c, c, 0.2)), 2))
  c <- seq(0.01, 4, 0.01); dire("minimum en c = ", f(c[which.min(score_theorique(c, 0.2))], 2), " ; quantile normal à 90 % : ", f(qnorm(0.9), 4))
}

# Trois prévisionnistes, une même couverture de 80 %. L'écart-type vaut 0,5 les mois calmes et 1,5 les mois agités.
partie3 <- function(n = 20000) {
  u <- matrix(uniformes(4102, 3 * n), 3); s <- ifelse(u[1, ] < 0.5, 0.5, 1.5); y <- s * qnorm(u[2, ])
  bas <- 0; haut <- 5; for (i in 1:60) { m <- (bas + haut) / 2; if (1 - pnorm(-m / 0.5) - pnorm(-m / 1.5) < 0.8) bas <- m else haut <- m }
  dire("demi-largeur constante qui couvre 80 % en moyenne : ", f(m, 3))
  Q <- list("attentif" = qnorm(0.9) * s, "constant" = rep(m, n), "tricheur" = ifelse(u[3, ] < 0.8, 10, 0))
  for (k in names(Q)) { q <- Q[[k]]; d <- abs(y) <= q; dire(sprintf("%-8s", k), " : couverture ", f(100 * mean(d), 1), " % (mois calmes ", f(100 * mean(d[s == 0.5]), 1), ", agités ", f(100 * mean(d[s == 1.5]), 1), "), largeur ", f(mean(2 * q), 2), ", score ", f(mean(score(y, -q, q, 0.2)), 2)) }
}

partie4 <- function() for (n in c(36, 60, 120, 600)) {
  a <- qbinom(0.025, n, 0.2); b <- qbinom(0.975, n, 0.2); puis <- function(p) 1 - (pbinom(b, n, p) - pbinom(a - 1, n, p))
  dire("n = ", n, " : entre ", a, " et ", b, " sorties (", f(100 * a / n, 1), " à ", f(100 * b / n, 1), " %), rien à dire ; chances de voir 30 % au lieu de 20 : ", f(100 * puis(0.3), 0), " %, 40 % : ", f(100 * puis(0.4), 0), " %")
}

partie5 <- function() {
  tableau(1, 0.2)
  for (m in METHODES) { h <- noter(fenetre(previsions(1, m), 1, PERIODES[[2]]), 0.2)$h; q <- test_independance(h); dire("2021-2025, ", ETIQUETTES[[m]], " : ", sum(h), " sorties sur ", length(h), " ; p (fréquence) ", f(test_frequence(h, 0.2), 3), " ; sortie après un mois dedans ", f(100 * q[1], 1), " %, après une sortie ", f(100 * q[2], 1), " %, p (indépendance) ", f(q[3], 3)) }
}

partie6 <- function() {
  tableau(12, 0.2)
}

partie7 <- function() for (H in c(1, 12)) for (k in c(0.5, 0.75, 1, 1.25, 1.5, 2, 3)) {
  v <- sapply(PERIODES, function(p) { z <- noter(fenetre(previsions(H, "référence"), H, p), 0.2, k); c(100 * mean(z$h), mean(z$l + z$a)) })
  dire(sprintf("%2d", H), " mois, largeur x ", f(k, 2), " : 2018-2020 ", f(v[1, 1], 1), " % hors, score ", f(v[2, 1], 2), " ; 2021-2025 ", f(v[1, 2], 1), " % hors, score ", f(v[2, 2], 2))
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
