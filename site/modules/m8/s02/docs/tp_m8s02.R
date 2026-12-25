# ============================================================================================
#  Module 8, séance 8.2 — Comparer un pays à lui-même
#  Les effets fixes : retirer ce qui ne change pas dans un pays, puis ce qui change partout la même année
#  Partie 1 : nombres inventés ; 2 à 6 : données RÉELLES (162 pays, 1990-2022, Our World in Data) ; 7 : SIMULATION
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m8s02.R        toutes les parties (quelques secondes) ;   Rscript tp_m8s02.R 3    une seule partie
# ============================================================================================
invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
f <- function(v, k = 2) sprintf(paste0("%.", k, "f"), ifelse(abs(v) < 0.5 * 10^-k, 0, v))
dire <- function(...) cat(..., "\n", sep = "")
ligne <- function(v, k = 2) paste(f(v, k), collapse = " ")

# Les données : un pays par ligne, une année par colonne ; logarithmes du PIB (X) et du CO2 (Y) par habitant.
LU <- read.csv("panel_pays.csv", encoding = "UTF-8")
CODE <- LU$code[LU$annee == 1990]; NOM <- LU$pays[LU$annee == 1990]
X <- log(matrix(LU$pib, ncol = 33, byrow = TRUE)); Y <- log(matrix(LU$co2, ncol = 33, byrow = TRUE))
ALG <- which(CODE == "DZA"); KWT <- which(CODE == "KWT")

# Retirer à chaque pays sa moyenne.
centrer <- function(Z) Z - rowMeans(Z)

# Retirer ensuite à chaque année sa moyenne : ce qui arrive à tous la même année.
centrer2 <- function(Z) { Z <- centrer(Z); sweep(Z, 2, colMeans(Z)) }

# La pente, et deux erreurs types : la naïve (chaque case compte) et la groupée (chaque pays compte). p : effets fixes estimés.
estimer <- function(u, v, p) {
  d <- sum(u * u); b <- sum(u * v) / d; e <- v - b * u; n <- nrow(u)
  c(b, sqrt(sum(e * e) / (length(u) - p - 1) / d), sqrt(sum(rowSums(u * e)^2) * n / (n - 1)) / d)
}

# La variation sur h années : la valeur moins celle d'il y a h ans, puis on retire la moyenne de chaque année.
variation <- function(Z, h) { D <- Z[, (h + 1):33, drop = FALSE] - Z[, 1:(33 - h), drop = FALSE]; sweep(D, 2, colMeans(D)) }

# Générateur de Park et Miller, puis nombres « normaux » par la méthode de Box et Muller.
uniformes <- function(graine, n) {
  x <- graine; u <- numeric(n + 10)
  for (i in seq_len(n + 10)) { x <- (16807 * x) %% 2147483647; u[i] <- x / 2147483647 }
  u[-(1:10)]
}
normales <- function(graine, n) { u <- matrix(uniformes(graine, 2 * n), 2); sqrt(-2 * log(u[1, ])) * cos(2 * pi * u[2, ]) }

partie1 <- function() {
  x <- rbind(c(2, 4, 6), c(8, 10, 12)); y <- rbind(c(9, 10, 11), c(4, 6, 8)); u <- centrer(x); v <- centrer(y); b <- sum(u * v) / sum(u * u)
  dire("tout mélangé : ", f(sum((x - mean(x)) * (y - mean(y))) / sum((x - mean(x))^2), 3))
  dire("x centré : ", ligne(u[1, ], 0), " | ", ligne(u[2, ], 0), " ; y centré : ", ligne(v[1, ], 0), " | ", ligne(v[2, ], 0))
  dire("pente : ", f(sum(u * v), 0), " / ", f(sum(u * u), 0), " = ", f(b), " ; effets fixes ", ligne(rowMeans(y) - b * rowMeans(x), 1))
  dx <- c(3, 1); dy <- c(5, 3); dire("variations : sans effet d'année ", f(sum(dx * dy) / sum(dx^2), 1), ", avec ", f((dy[1] - dy[2]) / (dx[1] - dx[2]), 1))
}

# Trois chemins, une seule pente : centrer ; une constante par pays ; la moyenne du pays ajoutée à la régression (Mundlak).
partie2 <- function() {
  n <- nrow(X); dire("centrer : ", f(estimer(centrer(X), centrer(Y), n)[1], 4))
  A <- rbind(cbind(33 * diag(n), rowSums(X)), c(rowSums(X), sum(X * X))); s <- solve(A, c(rowSums(Y), sum(X * Y)))
  dire("une constante par pays : ", f(s[n + 1], 4))
  Z <- cbind(1, as.vector(X), rep(rowMeans(X), 33)); dire("avec la moyenne du pays : ", f(solve(crossprod(Z), crossprod(Z, as.vector(Y)))[2], 4))
  a <- s[1:n] - mean(s[1:n]); o <- order(a); g <- function(i) paste(NOM[i], f(a[i]), collapse = ", ")
  dire("effets fixes les plus bas : ", g(o[1:3])); dire("effets fixes les plus hauts : ", g(rev(o)[1:3]))
  dire("Algérie : ", f(a[ALG]), ", rang ", sum(a > a[ALG]) + 1, " sur ", n, " ; corrélation entre l'effet du pays et son PIB moyen : ", f(cor(a, rowMeans(X))))
}

partie3 <- function() {
  n <- nrow(X); b <- estimer(centrer2(X), centrer2(Y), n + 32)[1]; dire("pays seulement ", f(estimer(centrer(X), centrer(Y), n)[1], 3), " ; pays et années ", f(b, 3))
  a <- colMeans(centrer(Y) - b * centrer(X)); j <- c(10, 20, 30, 32); dire("effet de l'année, 1990 = 0 : ", paste(1990 + j, f(a[j + 1] - a[1], 3), collapse = ", "))
}

partie4 <- function() {
  L <- list("pays" = list(centrer, 162), "pays et années" = list(centrer2, 194))
  for (k in names(L)) { r <- estimer(L[[k]][[1]](X), L[[k]][[1]](Y), L[[k]][[2]]); dire(k, " : pente ", f(r[1], 3), " ; erreur type naïve ", f(r[2], 3), ", groupée par pays ", f(r[3], 3), " ; intervalle de ", f(r[1] - 1.96 * r[3]), " à ", f(r[1] + 1.96 * r[3])) }
}

# Un seul pays peut-il décider ? On retire chaque pays, l'un après l'autre. h = 0 : effets fixes ; h = 1 : variation d'une année à la suivante.
partie5 <- function() {
  for (h in 0:1) {
    t <- function(Z) if (h == 0) centrer2(Z) else variation(Z, h); tous <- estimer(t(X), t(Y), 0)[1]; q <- sapply(seq_along(CODE), function(i) estimer(t(X[-i, ]), t(Y[-i, ]), 0)[1])
    i <- which.max(abs(q - tous)); dire(c("effets fixes", "variation sur 1 an")[h + 1], " : avec tous ", f(tous, 3), " ; sans ", NOM[i], " ", f(q[i], 3), " ; sans un autre pays, de ", f(min(q[-i]), 3), " à ", f(max(q[-i]), 3))
  }
  dire("Koweït, 1990 à 1994 : PIB ", ligne(exp(X[KWT, 1:5]), 0), " ; CO2 ", ligne(exp(Y[KWT, 1:5]), 0))
}

partie6 <- function() {
  for (h in c(1, 2, 5, 10, 20, 32)) {
    r <- estimer(variation(X, h), variation(Y, h), 0); s <- estimer(variation(X[-KWT, ], h), variation(Y[-KWT, ], h), 0)
    dire("écart de ", h, if (h > 1) " ans : " else " an : ", f(r[1], 3), " (", f(r[3], 3), ") ; sans le Koweït ", f(s[1], 3), " (", f(s[3], 3), ")")
  }
  r <- estimer(centrer2(X[-KWT, ]), centrer2(Y[-KWT, ]), 0); dire("effets fixes, sans le Koweït : ", f(r[1], 3), " (", f(r[3], 3), ")")
}

# Simulation : le PIB est le vrai, le CO2 est fabriqué ; la vraie pente vaut 0.5. Quatre mondes, 50 tirages chacun.
partie7 <- function() {
  n <- nrow(X); K <- n * 67; U <- matrix(normales(820551, 50 * K), K); m <- rowMeans(X) - mean(X); u <- centrer(X); R <- matrix(0, 4, 2)
  for (r in 1:50) {
    z <- U[, r]; a <- z[1:n]; e <- 0.2 * matrix(z[n + 1:(33 * n)], n, byrow = TRUE); w <- matrix(z[34 * n + 1:(33 * n)], n, byrow = TRUE); base <- 0.5 * X + e
    M <- list(list(X, base + 0.5 * a), list(X, base + 0.5 * a + 0.8 * m), list(X, base + 0.5 * a + 0.8 * m + 0.3 * u), list(X + 0.2 * w, base + 0.5 * a + 0.8 * m))
    for (j in 1:4) { x <- M[[j]][[1]]; y <- M[[j]][[2]]; R[j, ] <- R[j, ] + c(estimer(x - mean(x), y - mean(y), 0)[1], estimer(centrer(x), centrer(y), 0)[1]) / 50 }
  }
  N <- c("rien de caché", "une cause cachée fixe", "une cause cachée qui change avec le PIB", "un PIB mal mesuré"); for (j in 1:4) dire(N[j], " : tout mélangé ", f(R[j, 1]), ", effets fixes ", f(R[j, 2]))
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
