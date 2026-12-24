# ============================================================================================
#  Module 8, séance 8.1 — Un tableau à deux entrées
#  Des pays en lignes, des années en colonnes : compare-t-on des pays, ou des années ?
#  Partie 1 : nombres inventés ; 2 à 7 : données RÉELLES (PIB et CO2 par habitant, 162 pays, 1990-2022, Our World in Data)
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m8s01.R        toutes les parties (quelques secondes) ;   Rscript tp_m8s01.R 3    une seule partie
# ============================================================================================
invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
f <- function(v, k = 2) sprintf(paste0("%.", k, "f"), ifelse(abs(v) < 0.5 * 10^-k, 0, v))
dire <- function(...) cat(..., "\n", sep = "")
ligne <- function(v, k = 2) paste(f(v, k), collapse = " ")

# Les données : un pays par ligne, une année par colonne. PIB (dollars de 2011, à pouvoir d'achat égal) et CO2 (tonnes), par habitant.
LU <- read.csv("panel_pays.csv", encoding = "UTF-8"); ANNEES <- 1990:2022
CODE <- LU$code[LU$annee == 1990]
PIB <- matrix(LU$pib, ncol = 33, byrow = TRUE); CO2 <- matrix(LU$co2, ncol = 33, byrow = TRUE)
X <- log(PIB); Y <- log(CO2); ALG <- which(CODE == "DZA")

# Le partage : chaque case = moyenne générale + écart du pays + écart de l'année + reste.
partage <- function(Z) {
  g <- mean(Z); pays <- rowMeans(Z) - g; annee <- colMeans(Z) - g
  list(g = g, pays = pays, annee = annee, reste = Z - g - outer(pays, annee, "+"))
}

# Les trois morceaux de la variation totale : entre pays, entre années, reste (sommes de carrés).
morceaux <- function(Z) { p <- partage(Z); c(ncol(Z) * sum(p$pays^2), nrow(Z) * sum(p$annee^2), sum(p$reste^2)) }

# Une pente : écarts de x fois écarts de y, divisé par les écarts de x au carré.
pente <- function(u, v) sum(u * v) / max(sum(u * u), 1e-300)

# Cinq pentes tirées du même tableau.
pentes <- function(X, Y) {
  a <- partage(X); b <- partage(Y)
  c("tout mélangé" = pente(X - a$g, Y - b$g), "entre pays" = pente(a$pays, b$pays), "dans les pays" = pente(X - a$g - a$pays, Y - b$g - b$pays),
    "entre années" = pente(a$annee, b$annee), "dans les pays, sans l'effet des années" = pente(a$reste, b$reste))
}

# Générateur de Park et Miller : x <- 16807 x mod (2^31 - 1) ; dix valeurs jetées.
uniformes <- function(graine, n) {
  x <- graine; u <- numeric(n + 10)
  for (i in seq_len(n + 10)) { x <- (16807 * x) %% 2147483647; u[i] <- x / 2147483647 }
  u[-(1:10)]
}

partie1 <- function() {
  Z <- rbind(c(1, 2, 3), c(4, 5, 9), c(7, 11, 12)); p <- partage(Z); m <- morceaux(Z)
  dire("moyenne générale ", f(p$g, 0), " ; écarts des pays ", ligne(p$pays, 0), " ; écarts des années ", ligne(p$annee, 0))
  dire("reste : ", paste(apply(p$reste, 1, ligne, k = 0), collapse = " | "))
  dire("entre pays ", f(m[1], 0), ", entre années ", f(m[2], 0), ", reste ", f(m[3], 0), ", total ", f(sum((Z - p$g)^2), 0), " ; parts ", ligne(100 * m / sum(m), 1), " %")
  U <- rbind(1:3, 5:7); V <- rbind(c(1.5, 2, 2.5), c(9.5, 10, 10.5)); q <- pentes(U, V); e <- morceaux(U); t <- e[1] / sum(e)
  dire("pentes : entre pays ", f(q["entre pays"]), ", dans les pays ", f(q["dans les pays"]), ", tout mélangé ", f(q["tout mélangé"], 3))
  dire("part de x entre pays ", f(t, 3), " ; ", f(t, 3), " x 2 + ", f(1 - t, 3), " x 0.5 = ", f(t * 2 + (1 - t) * 0.5, 3))
}

partie2 <- function() {
  dire(nrow(X), " pays, ", ncol(X), " années, ", length(X), " cases"); C <- c("Algérie" = "DZA", "France" = "FRA", "Chine" = "CHN", "Royaume-Uni" = "GBR")
  for (n in names(C)) { i <- which(CODE == C[n]); dire(n, " : PIB ", ligne(PIB[i, c(1, 33)], 0), " dollars ; CO2 ", ligne(CO2[i, c(1, 33)], 2), " tonnes") }
  dire("pays médian : PIB ", ligne(apply(PIB, 2, median)[c(1, 33)], 0), " ; CO2 ", ligne(apply(CO2, 2, median)[c(1, 33)], 2))
}

partie3 <- function() {
  L <- list("PIB par habitant (log)" = X, "CO2 par habitant (log)" = Y)
  for (n in names(L)) { m <- 100 * morceaux(L[[n]]) / sum(morceaux(L[[n]])); dire(n, " : entre pays ", f(m[1], 1), " %, entre années ", f(m[2], 1), " %, reste ", f(m[3], 1), " %") }
  for (k in 1:2) { p <- partage(L[[k]]); dire("Algérie en 2022, ", c("PIB", "CO2")[k], " : moyenne ", f(p$g), " + pays ", f(p$pays[ALG]), " + année ", f(p$annee[33]), " + reste ", f(p$reste[ALG, 33]), " = ", f(L[[k]][ALG, 33])) }
}

partie4 <- function() {
  q <- pentes(X, Y); e <- morceaux(X); t <- e[1] / sum(e); for (k in names(q)) dire(k, " : ", f(q[k], 3)); a <- q["entre pays"]; b <- q["dans les pays"]
  dire("vérification : ", f(t, 3), " x ", f(a, 3), " + ", f(1 - t, 3), " x ", f(b, 3), " = ", f(t * a + (1 - t) * b, 3))
}

partie5 <- function() {
  b <- sapply(seq_along(CODE), function(i) pente(X[i, ] - mean(X[i, ]), Y[i, ] - mean(Y[i, ])))
  dire("une pente par pays : ", sum(b < 0), " négatives sur ", length(b), " ; quartiles ", ligne(quantile(b, c(0.25, 0.5, 0.75))))
  C <- c("Algérie" = "DZA", "Maroc" = "MAR", "Tunisie" = "TUN", "Chine" = "CHN", "France" = "FRA", "Royaume-Uni" = "GBR"); for (n in names(C)) dire(n, " : ", f(b[CODE == C[n]]))
}

# L'épreuve : on estime les pentes sur 1990-2006, puis on prévoit pour chaque pays la variation du CO2 de 2006 à 2022, en connaissant celle du PIB.
partie6 <- function() {
  q <- pentes(X[, 1:17], Y[, 1:17]); dx <- X[, 33] - X[, 17]; dy <- Y[, 33] - Y[, 17]; dire("rien ne change : erreur ", f(mean(abs(dy)), 3)); pc <- function(v) f(100 * (exp(v) - 1), 0)
  for (k in c("tout mélangé", "entre pays", "dans les pays")) {
    e <- abs(q[k] * dx - dy); dire("pente « ", k, " » ", f(q[k], 3), " : erreur ", f(mean(e), 3), ", meilleure que « rien ne change » dans ", sum(e < abs(dy)), " pays ; Algérie prévue ", pc(q[k] * dx[ALG]), " %")
  }
  dire("Algérie, 2006 à 2022 : PIB ", pc(dx[ALG]), " %, CO2 ", pc(dy[ALG]), " %")
}

# La précision : on retire au hasard 162 pays, avec remise, et l'on recommence 1 000 fois. On tire des pays entiers, jamais des cases.
partie7 <- function() {
  n <- nrow(X); U <- matrix(floor(n * uniformes(810147, 1000 * n)) + 1, n); B <- apply(U, 2, function(i) pentes(X[i, ], Y[i, ])[2:3])
  L <- list("entre pays" = B[1, ], "dans les pays" = B[2, ], "différence" = B[1, ] - B[2, ]); for (k in names(L)) { b <- sort(L[[k]]); dire(k, " : de ", f(b[25]), " à ", f(b[976]), " (95 % des tirages)") }
  for (a in c(1990, 2000, 2010, 2022)) { x <- X[, a - 1989]; y <- Y[, a - 1989]; dire("une seule année, ", a, " : pente ", f(pente(x - mean(x), y - mean(y)), 3)) }
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
