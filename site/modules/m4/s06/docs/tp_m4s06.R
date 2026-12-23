# ============================================================================================
#  Module 4, séance 4.6 — L'année entière
#  Des trajectoires plutôt que des mois ; une prévision pour 2027, figée avant de connaître la réponse
#  Partie 1 : nombres inventés ; 2 à 7 : données RÉELLES (IPC d'Alger, ONS et Banque d'Algérie), et tirages simulés à partir des modèles
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m4s06.R        toutes les parties ;   Rscript tp_m4s06.R 5    une seule partie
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

# Calendrier hégirien arithmétique : date grégorienne du 1er jour d'un mois hégirien, puis part de Ramadan de chaque mois.
# r[1] = décembre 2001, r[t + 1] = mois t (t = 1 : janvier 2002).
date_hegire <- function(an, mois) {
  jj <- 1 + ceiling(29.5 * (mois - 1)) + (an - 1) * 354 + floor((3 + 11 * an) / 30) + 1948439.5 - 1
  as.Date(jj - 2440587.5, origin = "1970-01-01")
}
parts_ramadan <- function(n) {
  A <- date_hegire(1420:1451, 9); B <- date_hegire(1420:1451, 10)
  sapply(0:(n - 1), function(k) {
    an <- 2002 + (k - 1) %/% 12; q <- (k - 1) %% 12 + 1
    d0 <- as.Date(sprintf("%d-%02d-01", an, q)); d1 <- as.Date(sprintf("%d-%02d-01", an + q %/% 12, q %% 12 + 1))
    sum(pmax(0, as.numeric(pmin(d1, B)) - as.numeric(pmax(d0, A)))) / as.numeric(d1 - d0)
  })
}

# La série réelle : 298 mois, janvier 2002 à octobre 2026 (octobre 2026 est calculé à partir des taux publiés) ; pi = inflation mensuelle en %.
I <- read.csv("ipc_alger_2002_2026.csv")$indice; N <- length(I); pi <- c(NA, 100 * (I[-1] / I[-N] - 1)); r <- parts_ramadan(N + 15)

# La référence du projet (module 3) : 12 mois, deux retards, Ramadan du mois et du mois d'avant, par moindres carrés.
reference <- function(fin) {
  t <- 4:fin; X <- cbind(diag(12)[(t - 1) %% 12 + 1, ], pi[t - 1], pi[t - 2], r[t + 1], r[t])
  b <- as.vector(solve(crossprod(X), crossprod(X, pi[t]))); list(b = b, s = sqrt(sum((pi[t] - X %*% b)^2) / (length(t) - 16)))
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
# Trajectoires : H mois à venir après le mois o, une colonne par histoire. Z : tirages normaux, H lignes.
#   référence : prévision + effet des chocs, qui se transmettent par les deux retards ;
#   niveau mobile (q = 0,01) : loi normale jointe des H mois ; le niveau et ses chocs sont communs à tous les mois.
Q0 <- 0.01; A0 <- kalman(Q0)
traj_reference <- function(o, Z) {
  H <- nrow(Z); m <- reference(o); b <- m$b; y <- c(pi[o - 1], pi[o]); for (t in o + 1:H) { k <- length(y); y <- c(y, b[(t - 1) %% 12 + 1] + b[13] * y[k] + b[14] * y[k - 1] + b[15] * r[t + 1] + b[16] * r[t]) }
  psi <- c(1, b[13]); while (length(psi) < H) { k <- length(psi); psi <- c(psi, b[13] * psi[k] + b[14] * psi[k - 1]) }
  L <- matrix(0, H, H); for (i in 1:H) L[i, 1:i] <- psi[i:1]; y[-(1:2)] + m$s * L %*% Z
}
traj_niveau <- function(o, Z) {
  H <- nrow(Z); G <- regresseurs(o + 1:H); z <- A0[[o]]; V <- z$s2 * (G %*% z$P %*% t(G) + Q0 * outer(1:H, 1:H, pmin) + diag(H)); as.vector(G %*% z$a) + t(chol(V)) %*% Z
}
# Deux mesures annuelles pour l'année qui commence m mois après o (m = 2 : o est un mois d'octobre) : moyenne annuelle et glissement de décembre.
annuel <- function(o, T, m = 2) {
  X <- rbind(matrix(I[(o + m - 11):o], 12 - m, ncol(T)), I[o] * apply(1 + T / 100, 2, cumprod)); avant <- X[1:12, , drop = FALSE]; apres <- X[13:24, , drop = FALSE]
  rbind(moyenne = 100 * (colSums(apres) / colSums(avant) - 1), glissement = 100 * (apres[12, ] / avant[12, ] - 1))
}
quantile_rang <- function(x, p) sort(x)[ceiling(p * length(x) - 1e-9)]
score <- function(y, l, u, alpha = 0.2) (u - l) + 2 / alpha * (pmax(l - y, 0) + pmax(y - u, 0))
tirages <- function(n, H = 14) matrix(qnorm(uniformes(4601, 2 * n * H)), H)
trois <- function(o, Z) { n <- ncol(Z) / 2; a <- traj_reference(o, Z[, 1:n]); b <- traj_niveau(o, Z[, n + 1:n]); list("référence" = a, "niveau   " = b, "mélange  " = cbind(a, b)) }
nom_mois <- function(t) sprintf("%02d/%d", (t - 1) %% 12 + 1, 2002 + (t - 1) %/% 12)

# Lignes du fichier à figer. La prévision officielle de la séance est le mélange à parts égales. Un fichier texte, son empreinte MD5.
lignes_figees <- function(n = 4000) {
  T <- trois(N, tirages(n)); L <- "mesure,modele,q025,q100,q500,q900,q975"; g <- function(nom, k, x) paste(nom, trimws(k), paste(f(sapply(c(0.025, 0.1, 0.5, 0.9, 0.975), function(p) quantile_rang(x, p)), 2), collapse = ","), sep = ",")
  for (k in names(T)) { A <- annuel(N, T[[k]]); L <- c(L, g("moyenne annuelle 2027", k, A[1, ]), g("glissement decembre 2027", k, A[2, ])); for (i in 1:14) L <- c(L, g(paste("mois", nom_mois(N + i)), k, T[[k]][i, ])) }
  L
}

partie1 <- function() {
  x <- c(100, 102, 104, 106); dire("année 1 : moyenne ", f(mean(x), 0), " ; si les prix ne bougent plus de 106 : hausse moyenne de l'année 2 = ", f(100 * (106 / mean(x) - 1), 2), " % (l'acquis)")
  y <- c(107, 108, 109, 110); dire("avec 107, 108, 109, 110 : moyenne annuelle ", f(100 * (mean(y) / mean(x) - 1), 2), " %, glissement ", f(100 * (110 / 106 - 1), 2), " %")
  for (rho in c(0, 0.3, 1)) dire("deux mois, écart-type 1 chacun, corrélation ", f(rho, 1), " : écart-type de la somme ", f(sqrt(2 + 2 * rho), 2))
}

# Ce que l'on sait déjà de 2027 : l'acquis à la fin d'octobre 2026 ; et le poids de chaque mois dans les deux mesures (effet d'un point de plus ce mois-là).
partie2 <- function() {
  z <- matrix(0, 14, 1); a <- annuel(N, z); dire("indice d'octobre 2026 : ", f(I[N], 2), " ; si les prix ne bougeaient plus : moyenne annuelle de 2027 = ", f(a[1], 2), " %, glissement = ", f(a[2], 2), " %")
  w <- sapply(1:14, function(j) { u <- z; u[j] <- 0.01; (annuel(N, u) - a) / 0.01 }); dire("poids dans la moyenne : ", paste(paste0(sapply(N + 1:14, nom_mois), " ", f(w[1, ], 2)), collapse = ", "))
  dire("poids dans le glissement : novembre et décembre 2026 ", f(w[2, 1], 2), ", chaque mois de 2027 ", f(w[2, 14], 2))
}

partie3 <- function(n = 4000) {
  T <- trois(N, tirages(n)); for (k in names(T)) { A <- annuel(N, T[[k]]); for (j in 1:2) { x <- A[j, ]; dire("2027, ", k, ", ", c("moyenne annuelle", "glissement      ")[j], " : médiane ", f(quantile_rang(x, 0.5), 1), " %, 80 % : ", f(quantile_rang(x, 0.1), 1), " à ", f(quantile_rang(x, 0.9), 1), ", 95 % : ", f(quantile_rang(x, 0.025), 1), " à ", f(quantile_rang(x, 0.975), 1), " ; probabilité de dépasser 5 % : ", f(100 * mean(x > 5), 0), " %") } }
}

# Erreurs communes : bandes mois par mois, bande pour toute la trajectoire, et somme des mois.
partie4 <- function(n = 4000) {
  T <- trois(N, tirages(n)); for (k in names(T)[1:2]) {
    X <- T[[k]]; l <- apply(X, 1, quantile_rang, 0.1); u <- apply(X, 1, quantile_rang, 0.9); m <- rowMeans(X); s <- sqrt(rowMeans((X - m)^2)); c <- quantile_rang(apply(abs(X - m) / s, 2, max), 0.8); S <- colSums(X)
    C <- crossprod(t((X - m) / s)) / ncol(X); dire(k, " : trajectoires entièrement dans les bandes mensuelles à 80 % : ", f(100 * mean(colSums(X < l | X > u) == 0), 1), " % ; bande pour toute la trajectoire : ", f(c, 2), " écarts-types au lieu de 1.28")
    dire("            corrélation moyenne entre deux mois ", f((sum(C) - 14) / 182, 2), " ; écart-type de la somme des 14 mois : ", f(sqrt(mean((S - mean(S))^2)), 2), " ; si les mois étaient indépendants : ", f(sqrt(sum(s^2)), 2), " ; si l'on ajoutait les écarts-types : ", f(sum(s), 2)) }
}

# Rejouer le passé : chaque fin octobre de 2008 à 2024, prévoir l'année suivante avec les seules données connues (q = 0,01 fixé, choisi en 4.5).
partie5 <- function(n = 1000) {
  Z <- tirages(n); an <- 2009:2025; O <- 12 * (an - 2002) - 2; R <- list(); y <- sapply(O, function(o) annuel(o, matrix(pi[o + 1:14], 14, 1)))
  for (o in O) R[[length(R) + 1]] <- lapply(trois(o, Z), function(T) { A <- annuel(o, T); apply(A, 1, function(x) c(quantile_rang(x, 0.1), quantile_rang(x, 0.5), quantile_rang(x, 0.9))) })
  dire("moyenne annuelle : ", paste(paste0(an, " ", f(y[1, ], 1)), collapse = ", "))
  for (j in 1:2) for (k in names(R[[1]])) { B <- sapply(R, function(q) q[[k]][, j]); h <- y[j, ] < B[1, ] | y[j, ] > B[3, ]; s <- score(y[j, ], B[1, ], B[3, ]); dire(c("moyenne annuelle, ", "glissement,       ")[j], k, " : hors ", sum(h), " sur 17 (", if (any(h)) paste(an[h], collapse = " ") else "aucune", "), largeur ", f(mean(B[3, ] - B[1, ]), 2), ", score ", f(mean(s), 2), ", erreur absolue moyenne ", f(mean(abs(y[j, ] - B[2, ])), 2)) }
}

partie6 <- function() {
  L <- lignes_figees(); fich <- file("previsions_2027_R.csv", "wb"); writeLines(L, fich, sep = "\n", useBytes = TRUE); close(fich)
  dire(length(L) - 1, " lignes ; empreinte MD5 : ", unname(tools::md5sum("previsions_2027_R.csv"))); for (l in L[grep("lange", L)]) dire(l)
}

# Juger : la règle, écrite d'avance, appliquée ici à une année déjà connue (2025, prévue fin octobre 2024).
partie7 <- function(n = 4000) {
  o <- 274; T <- trois(o, tirages(n)); y <- annuel(o, matrix(pi[o + 1:14], 14, 1))
  for (j in 1:2) for (k in names(T)) { x <- annuel(o, T[[k]])[j, ]; l <- quantile_rang(x, 0.1); u <- quantile_rang(x, 0.9); dire("2025, ", c("moyenne annuelle", "glissement      ")[j], ", ", k, " : prévu ", f(quantile_rang(x, 0.5), 1), " [", f(l, 1), " ; ", f(u, 1), "], observé ", f(y[j], 1), ", score ", f(score(y[j], l, u), 2)) }
  for (k in names(T)) { X <- T[[k]]; l <- apply(X, 1, quantile_rang, 0.1); u <- apply(X, 1, quantile_rang, 0.9); v <- pi[o + 3:14]; dire("2025, douze mois, ", k, " : hors ", sum(v < l[3:14] | v > u[3:14]), " sur 12, score moyen ", f(mean(score(v, l[3:14], u[3:14])), 2)) }
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
