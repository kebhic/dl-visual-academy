# ============================================================================================
#  Module 8, séance 8.4 — Un seul réseau pour tous
#  Un réseau commun à tous les pays, et deux nombres appris pour dire de quel pays on parle
#  Partie 1 : nombres inventés ; 2 à 7 : données RÉELLES (PIB et CO2 : Our World in Data ; inflation : Banque mondiale)
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m8s04.R        toutes les parties (une à deux minutes) ;   Rscript tp_m8s04.R 4    une seule partie
# ============================================================================================
invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
f <- function(v, k = 2) sprintf(paste0("%.", k, "f"), ifelse(abs(v) < 0.5 * 10^-k, 0, v))
dire <- function(...) cat(..., "\n", sep = "")
ligne <- function(v, k = 2) paste(f(v, k), collapse = " ")

# Les données : un pays par ligne, une année par colonne (1990 à 2022) ; logarithmes du PIB (X) et du CO2 (Y) par habitant.
LU <- read.csv("panel_pays.csv", encoding = "UTF-8")
CODE <- LU$code[LU$annee == 1990]; NOM <- LU$pays[LU$annee == 1990]
X <- log(matrix(LU$pib, ncol = 33, byrow = TRUE)); Y <- log(matrix(LU$co2, ncol = 33, byrow = TRUE))
N <- nrow(X); ALG <- which(CODE == "DZA")

# Générateur de Park et Miller, puis nombres « normaux » par la méthode de Box et Muller : les départs des réseaux.
uniformes <- function(graine, n) {
  x <- graine; u <- numeric(n + 10)
  for (i in seq_len(n + 10)) { x <- (16807 * x) %% 2147483647; u[i] <- x / 2147483647 }
  u[-(1:10)]
}
normales <- function(graine, n) { u <- matrix(uniformes(graine, 2 * n), 2); sqrt(-2 * log(u[1, ])) * cos(2 * pi * u[2, ]) }
HASARD <- matrix(normales(841007, 6000), 2000); H <- 8

# Le réseau : 8 neurones. Entrées : x, et les d nombres du pays (une ligne du tableau E). Sortie : c0 + c1 x + somme des v tanh(w x + b + U e).
cache <- function(P, x, i) tanh(outer(x, P$w) + rep(P$b, each = length(x)) + (P$E %*% t(P$U))[i, , drop = FALSE])
sortie <- function(P, x, i) as.vector(cache(P, x, i) %*% P$v) + P$c[1] + P$c[2] * x

# Apprendre : tous les poids ET les nombres des pays, ensemble (descente de gradient Adam, pas de plus en plus petits, petite pénalité sur w, U et v).
apprendre <- function(x, y, i, n, d, depart, pas = 1500, lr = 0.08, pen = 0.001) {
  z <- HASARD[, depart]; tab <- function(a, l) matrix(z[a + seq_len(l * d)], l, d, byrow = TRUE)
  P <- list(w = z[1:H] / 2, b = z[H + 1:H] / 2, U = tab(2 * H, H) / 2, v = numeric(H), c = numeric(2), E = tab(100, n) / 10); m <- s <- lapply(P, function(p) 0 * p)
  for (k in seq_len(pas)) {
    h <- cache(P, x, i); e <- (as.vector(h %*% P$v) + P$c[1] + P$c[2] * x - y) / length(y); D <- outer(e, P$v) * (1 - h * h); S <- unname(rowsum(D, i))
    G <- list(colSums(x * D) + pen * P$w, colSums(D), t(S) %*% P$E + pen * P$U, colSums(e * h) + pen * P$v, c(sum(e), sum(e * x)), S %*% P$U)
    for (j in 1:6) { m[[j]] <- 0.9 * m[[j]] + 0.1 * G[[j]]; s[[j]] <- 0.999 * s[[j]] + 0.001 * G[[j]]^2; P[[j]] <- P[[j]] - lr * (1 - k / pas) * (m[[j]] / (1 - 0.9^k)) / (sqrt(s[[j]] / (1 - 0.999^k)) + 1e-8) }
  }
  P
}

# Trois départs ; on apprend sur les cases « vues » (T premières années) et l'on calcule la sortie pour toutes les cases.
MEMOIRE <- list(); ecart <- function(z) sqrt(mean((z - mean(z))^2))
reseaux <- function(d, T, vues = NULL) {
  cle <- paste(d, T, is.null(vues)); if (!is.null(MEMOIRE[[cle]])) return(MEMOIRE[[cle]])
  if (is.null(vues)) vues <- matrix(1:33 <= T, N, 33, byrow = TRUE)
  k <- which(t(vues)); i <- (k - 1) %/% 33 + 1; a <- c(mean(X[, 1:T]), ecart(X[, 1:T])); b <- c(mean(Y[, 1:T]), ecart(Y[, 1:T])); x <- (as.vector(t(X)) - a[1]) / a[2]; y <- (as.vector(t(Y)) - b[1]) / b[2]
  R <- lapply(1:3, function(g) apprendre(x[k], y[k], i, N, d, g)); S <- lapply(R, function(P) matrix(sortie(P, x, rep(1:N, each = 33)), N, byrow = TRUE) * b[2] + b[1])
  MEMOIRE[[cle]] <<- list(R, S); MEMOIRE[[cle]]
}
moyenne <- function(d, T, vues = NULL) Reduce(`+`, reseaux(d, T, vues)[[2]]) / 3

# L'erreur : écart absolu moyen (en logarithme). L'ancrage : on garde la dernière valeur connue, et le modèle ne donne que la variation.
erreur <- function(P, a, b, lignes = 1:N) mean(abs(P - Y)[lignes, (a + 1):b])
ancrer <- function(P, t) P - P[, t] + Y[, t]

# Les droites : une seule pour tous ; une pente commune et une constante par pays ; une droite par pays. m : cases vues (0 ou 1).
droites <- function(m) {
  g <- sum(X * m) / sum(m); b <- sum((X - g) * Y * m) / sum((X - g)^2 * m); xb <- rowSums(X * m) / rowSums(m); yb <- rowSums(Y * m) / rowSums(m); u <- (X - xb) * m
  list(sum(Y * m) / sum(m) + b * (X - g), yb + sum(u * Y) / sum(u * u) * (X - xb), yb + rowSums(u * Y) / rowSums(u * u) * (X - xb))
}

partie1 <- function() {
  E <- rbind(c(0.5, 0.5), c(1, -1), c(-1, 1)); dire("(0, 1, 0) x E = ", ligne(c(0, 1, 0) %*% E, 0)); u <- c(0.6, 0.2)
  for (k in 2:3) { q <- sum(u * E[k, ]); dire(c("", "pays A", "pays B")[k], " : u.e = ", f(q, 1), ", neurone tanh(", f(0.5 + q, 1), ") = ", f(tanh(0.5 + q), 3), ", sortie ", f(1.1 + 0.5 * tanh(0.5 + q), 3)) }
  h <- tanh(0.9); e <- 1.1 + 0.5 * h - 1; g <- e * 0.5 * (1 - h * h) * u
  dire("pays A, vraie valeur 1 : écart ", f(e, 3), ", pente pour ses deux nombres ", ligne(g, 3), ", nouveaux nombres ", ligne(E[2, ] - g, 3))
}

partie2 <- function() {
  dire(N, " pays ; apprendre 1990-2012 : ", N * 23, " cases ; tester 2013-2022 : ", N * 10, " cases")
  for (d in c(0, 1, 2, 4)) dire(d, " nombre(s) par pays : ", 3 * H + 2 + H * d, " poids communs et ", N * d, " nombres de pays")
}

partie3 <- function() {
  dire("apprendre 1990-2007, régler sur 2008-2012")
  for (d in c(0, 1, 2, 4)) dire(d, " nombre(s) par pays : erreur ", f(erreur(moyenne(d, 18), 18, 23), 3))
}

partie4 <- function() {
  D <- droites(matrix(1:33 <= 23, N, 33, byrow = TRUE) * 1); reste <- matrix(Y[, 23], N, 33)
  L <- list("une droite pour tous" = D[[1]], "une constante par pays" = D[[2]], "une droite par pays" = D[[3]], "réseau sans le pays" = moyenne(0, 23), "réseau, 2 nombres par pays" = moyenne(2, 23))
  dire("rester à 2012 : ", f(erreur(reste, 23, 33), 3))
  for (q in names(L)) dire(q, " : ", f(erreur(L[[q]], 23, 33), 3), " ; ancré en 2012 : ", f(erreur(ancrer(L[[q]], 23), 23, 33), 3))
  dire("réseau, 2 nombres, départ par départ : ", ligne(sapply(reseaux(2, 23)[[2]], erreur, a = 23, b = 33), 3))
  d <- rowMeans(abs(reste - Y)[, 24:33]) - rowMeans(abs(ancrer(moyenne(2, 23), 23) - Y)[, 24:33])
  dire("gain du réseau ancré sur « rester à 2012 » : ", f(mean(d), 3), " (erreur type ", f(sd(d) / sqrt(N), 3), "), ", sum(d > 0), " pays sur ", N)
}

# Que disent les deux nombres ? On cherche si l'effet fixe et la pente propre d'un pays se lisent sur la carte (R2 d'une régression).
partie5 <- function() {
  x <- X[, 1:23]; y <- Y[, 1:23]; u <- x - rowMeans(x); fixe <- rowMeans(y) - sum(u * y) / sum(u * u) * rowMeans(x); pente <- rowSums(u * y) / rowSums(u * u)
  for (g in 1:3) {
    E <- scale(reseaux(2, 23)[[1]][[g]]$E, scale = FALSE); A <- solve(crossprod(E)); r <- sapply(list(fixe, pente), function(v) { v <- v - mean(v); 1 - sum((v - E %*% (A %*% crossprod(E, v)))^2) / sum(v * v) })
    d <- sweep(E, 2, E[ALG, ]); o <- order(rowSums((d %*% A) * d))[2:6]; dire("départ ", g, " : R2 effet du pays ", f(r[1]), ", pente du pays ", f(r[2]), " ; voisins de l'Algérie : ", paste(NOM[o], collapse = ", "))
  }
}

# Cinquante pays tirés au hasard (jamais l'Algérie) ne gardent que quatre années : 2009 à 2012.
partie6 <- function() {
  u <- uniformes(846113, N); u[ALG] <- 2; g <- sort(order(u)[1:50]); vues <- matrix(1:33 <= 23, N, 33, byrow = TRUE); vues[g, 1:19] <- FALSE; D <- droites(vues * 1)
  dire("50 pays n'ont plus que 4 années ; erreur 2013-2022 sur ces 50 pays")
  L <- list("rester à 2012" = matrix(Y[, 23], N, 33), "une droite pour tous" = D[[1]], "une constante par pays" = D[[2]], "une droite par pays" = D[[3]], "réseau, 2 nombres par pays" = moyenne(2, 23, vues))
  for (q in names(L)) dire(q, " : ", f(erreur(L[[q]], 23, 33, g), 3))
}

# L'inflation des 89 pays de la séance 8.3 : prévoir l'an prochain, de 2006 à 2025. Le pays compte-t-il encore ?
partie7 <- function() {
  Z <- read.csv("inflation_pays.csv", encoding = "UTF-8", na.strings = ""); k <- apply(Z[, -(1:2)], 1, max) < 40; M <- unname(as.matrix(Z[k, -(1:2)])); alg <- which(Z$code[k] == "DZA"); n <- nrow(M)
  R <- setNames(vector("list", 3), c("une droite pour tous", "réseau sans le pays", "réseau, 2 nombres par pays"))
  for (t in 17:36) {
    x <- as.vector(t(M[, 1:(t - 2)])); y <- as.vector(t(M[, 2:(t - 1)])); i <- rep(1:n, each = t - 2); m <- mean(x); s <- ecart(x); x <- (x - m) / s; y <- (y - m) / s; z <- (M[, t - 1] - m) / s
    b <- sum((x - mean(x)) * y) / sum((x - mean(x))^2); r <- function(d) Reduce(`+`, lapply(1:3, function(g) sortie(apprendre(x, y, i, n, d, g, 500), z, 1:n))) / 3
    P <- list(mean(y) + b * (z - mean(x)), r(0), r(2)); for (q in 1:3) R[[q]] <- rbind(R[[q]], abs(P[[q]] * s + m - M[, t]))
  }
  for (q in names(R)) dire(q, " : ", n, " pays ", f(mean(R[[q]]), 3), ", Algérie ", f(mean(R[[q]][, alg])))
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
