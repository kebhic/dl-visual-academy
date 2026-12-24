# ============================================================================================
#  Module 7, séance 7.4 — Apprendre avec peu d'images
#  Réutiliser un réseau déjà entraîné sur d'autres articles : on garde ses étages, on ne réestime que la dernière couche
#  Partie 1 : nombres inventés ; 2 à 7 : images RÉELLES (Fashion-MNIST, Zalando, 2017) ; le déplacement des objets est SIMULÉ
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m7s04.R        toutes les parties (quelques minutes) ;   Rscript tp_m7s04.R 3    une seule partie
# ============================================================================================
invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
f <- function(v, k = 2) sprintf(paste0("%.", k, "f"), ifelse(abs(v) < 0.5 * 10^-k, 0, v))
dire <- function(...) cat(..., "\n", sep = "")

# Générateur de Park et Miller : x <- 16807 x mod (2^31 - 1) ; dix valeurs jetées. Uniformes, puis normales (Box et Muller).
uniformes <- function(graine, n) {
  x <- graine; u <- numeric(n + 10)
  for (i in seq_len(n + 10)) { x <- (16807 * x) %% 2147483647; u[i] <- x / 2147483647 }
  u[-(1:10)]
}
normales <- function(graine, n) { u <- matrix(uniformes(graine, 2 * n), 2); sqrt(-2 * log(u[1, ])) * cos(2 * pi * u[2, ]) }

# Les images, une par ligne : 12 000 articles de mode, 28 x 28 points, de 0 (noir) à 1 (blanc), rangés ligne après ligne. 6 000 pour apprendre, 2 000 pour régler, 4 000 pour tester.
CLASSES <- c("t-shirt", "pantalon", "pull", "robe", "manteau", "sandale", "chemise", "basket", "sac", "bottine")
fichier <- gzfile("articles.gz", "rb"); octets <- matrix(readBin(fichier, "integer", 12000 * 785, size = 1, signed = FALSE), 785); close(fichier)
ARTICLE <- octets[1, ]; POINTS <- t(octets[-1, ]) / 255; rm(octets)
APP <- 1:6000; REG <- 6001:8000; TEST <- 8001:12000

# Trois expériences. Dans chacune, le réseau source a appris certains articles ; les articles « cible » ne lui ont jamais été montrés.
CIBLES <- list(A = c(0, 5, 8, 9), B = c(2, 3, 4, 6, 9), C = c(1, 3, 4, 7, 8))

# Déplacer les objets : chaque image est poussée au hasard, de 0 à 5 points, dans les deux sens. Du noir entre par les bords.
pousser <- function(X, graine, m = 5) {
  n <- nrow(X); d <- matrix(floor((2 * m + 1) * uniformes(graine, 2 * n)), 2) - m; S <- matrix(0, n, 784); lig <- rep(0:27, each = 28); col <- rep(0:27, 28)
  for (a in -m:m) for (b in -m:m) {
    q <- which(d[1, ] == a & d[2, ] == b); ok <- which(lig - a >= 0 & lig - a < 28 & col - b >= 0 & col - b < 28)
    if (length(q)) S[q, ok] <- X[q, ok - 28 * a - b]
  }
  S
}

# Où lire dans l'image ? Image : c tableaux de n x n points, mis bout à bout. Une ligne par position du filtre (ou du carré 2 x 2), une colonne par point lu.
lire_conv <- function(n, c, k = 3) {
  p <- 0:(n - k); base <- rep(p, each = length(p)) * n + rep(p, length(p)) + 1; L <- NULL
  for (t in 0:(c - 1)) for (a in 0:(k - 1)) for (b in 0:(k - 1)) L <- cbind(L, base + t * n * n + a * n + b)
  L
}
lire_carres <- function(n, c) {
  p <- 2 * (0:(n %/% 2 - 1)); base <- rep(p, each = length(p)) * n + rep(p, length(p)) + 1; base <- as.vector(outer(base, (0:(c - 1)) * n * n, "+"))
  cbind(base, base + 1, base + n, base + n + 1, deparse.level = 0)
}

# Le réseau source : trois étages (16, 32, 64 filtres), puis le maximum de chacun des 64 derniers tableaux. Une image devient 64 traits.
PLAN <- list(c(28, 1, 16), c(13, 16, 32), c(5, 32, 64))  # taille des tableaux lus, leur nombre, nombre de filtres
SOURCES <- read.csv("sources.csv")
reseau_appris <- function(nom) lapply(1:3, function(j) { p <- PLAN[[j]]; e <- 9 * p[2]; v <- SOURCES$poids[SOURCES$reseau == nom & SOURCES$couche == j]; list(W = matrix(v[1:(e * p[3])], e), b = v[-(1:(e * p[3]))]) })
# Le témoin : le même réseau, jamais entraîné (poids au hasard).
reseau_hasard <- function(graine = 7400) { N <- normales(graine, 25000); i <- 0; lapply(PLAN, function(p) { e <- 9 * p[2]; W <- matrix(N[i + 1:(e * p[3])], e) * sqrt(2 / e); i <<- i + e * p[3]; list(W = W, b = rep(0, p[3])) }) }
LIRE <- lapply(PLAN, function(p) lire_conv(p[1], p[2])); CARRES <- lapply(PLAN[1:2], function(p) lire_carres(p[1] - 2, p[3]))
traits <- function(M, X) {
  do.call(rbind, lapply(split(seq_len(nrow(X)), (seq_len(nrow(X)) - 1) %/% 500), function(i) {
    Z <- X[i, , drop = FALSE]; n <- length(i)
    for (j in 1:3) {
      A <- Z[, LIRE[[j]]]; dim(A) <- c(n * nrow(LIRE[[j]]), ncol(LIRE[[j]])); A <- A %*% M[[j]]$W + rep(M[[j]]$b, each = nrow(A)); A <- A * (A > 0)
      if (j < 3) { dim(A) <- c(n, length(A) / n); C <- CARRES[[j]]; Z <- pmax(A[, C[, 1], drop = FALSE], A[, C[, 2], drop = FALSE], A[, C[, 3], drop = FALSE], A[, C[, 4], drop = FALSE]) }
      else { dim(A) <- c(n, 9, 64); Z <- A[, 1, ]; for (p in 2:9) Z <- pmax(Z, A[, p, ]); Z <- matrix(Z, n) }
    }
    Z
  }))
}

# La dernière couche : une régression pénalisée par classe (séance 7.2). La pénalité est choisie en laissant une image de côté, chacune à son tour.
derniere_couche <- function(Z, y, K, L = 10^(-6:1)) {
  n <- nrow(Z); m <- colMeans(Z); Y <- outer(y, 0:(K - 1), "==") + 0; q <- colMeans(Y); A <- Z - rep(m, each = n); e <- eigen(tcrossprod(A), symmetric = TRUE); v <- pmax(e$values, 0); U <- e$vectors
  r <- sapply(L * max(v), function(l) { H <- U %*% (t(U) * (v / (v + l))) + 1 / n; sum(((Y - H %*% Y) / (1 - diag(H)))^2) })  # H, la matrice « chapeau » : prévisions = H y
  l <- L[which.min(r)] * max(v); b <- crossprod(A, U %*% (crossprod(U, Y - rep(q, each = n)) / (v + l)))
  function(Q) max.col((Q - rep(m, each = nrow(Q))) %*% b + rep(q, each = nrow(Q)), "first") - 1
}

# Vingt tirages : k images étiquetées par classe, prises au hasard. Rend une liste de numéros d'images.
tirages <- function(cible, k, graine = 7410, fois = 20) {
  U <- matrix(uniformes(graine, 8000 * fois), 8000); lapply(seq_len(fois), function(t) { o <- order(U[, t]); unlist(lapply(cible, function(c) o[ARTICLE[o] == c][1:k])) })
}
# Le taux de réussite, pour chaque tirage, d'un modèle linéaire posé sur les variables Z.
essais <- function(Z, nom, k, fois = 20) {
  cible <- CIBLES[[nom]]; ou <- TEST[ARTICLE[TEST] %in% cible]; vrai <- match(ARTICLE[ou], cible) - 1; Q <- Z[ou, ]; y <- rep(seq_along(cible) - 1, each = k)
  sapply(tirages(cible, k, fois = fois), function(i) 100 * mean(derniere_couche(Z[i, ], y, length(cible))(Q) == vrai))
}
POUSSEES <- pousser(POINTS, 7405); deja <- new.env()
variables <- function(quoi, nom, X, cle) {  # ne calculer les traits qu'une fois
  if (quoi == "points") return(X)
  c <- paste(quoi, if (quoi == "appris") nom, cle); if (is.null(deja[[c]])) deja[[c]] <- traits(if (quoi == "appris") reseau_appris(nom) else reseau_hasard(), X); deja[[c]]
}
ligne <- function(v, k = 0) paste(f(v, k), collapse = " ")
ecart <- function(v) sqrt(mean((v - mean(v))^2))
# Un tableau : trois jeux de variables, cinq nombres d'étiquettes.
tableau <- function(X, cle, K = c(5, 10, 20, 50, 100)) {
  dire("étiquettes par classe : ", paste(K, collapse = " "))
  for (quoi in c("points", "hasard", "appris")) { r <- lapply(K, function(k) essais(variables(quoi, "A", X, cle), "A", k)); dire(quoi, " : moyenne ", ligne(sapply(r, mean), 1), " ; écart type ", ligne(sapply(r, ecart), 1)) }
}

partie1 <- function() {
  z <- c(1, 2, 4, 5); y <- c(0, 0, 1, 1); a <- z - mean(z)
  for (l in c(0, 5)) { p <- sum(a * (y - mean(y))) / (sum(a * a) + l); c <- mean(y) - p * mean(z); dire("pénalité ", l, " : pente ", f(p), ", constante ", f(c), ", prévision pour z = 3.5 : ", f(c + p * 3.5)) }
  e <- 0 - (-0.4 + 0.3 * 1); h <- 1 / 4 + 4 / 10; dire("image 1 laissée de côté : erreur ordinaire ", f(e), ", poids h ", f(h), ", erreur sans elle ", f(e / (1 - h), 3))
}

partie2 <- function() {
  n <- sapply(reseau_appris("A"), function(c) length(c$W) + length(c$b)); dire("poids gardés, par étage : ", ligne(n), " ; en tout ", sum(n), " ; traits par image : 64")
  dire("poids réestimés pour 4 classes : ", 4 * 65); for (n in names(CIBLES)) dire("expérience ", n, ", articles nouveaux : ", paste(CLASSES[CIBLES[[n]] + 1], collapse = ", "))
}

partie3 <- function() {
  tableau(POINTS, "centrées")
}

partie4 <- function() {
  tableau(POUSSEES, "poussées")
}

# Multiplier ses images : quatre copies poussées de chaque image étiquetée.
partie5 <- function() {
  M <- reseau_appris("A"); cible <- CIBLES$A; Z <- variables("appris", "A", POUSSEES, "poussées"); ou <- TEST[ARTICLE[TEST] %in% cible]; vrai <- match(ARTICLE[ou], cible) - 1
  for (k in c(5, 10, 20)) {
    I <- tirages(cible, k)
    r <- sapply(seq_along(I), function(t) { i <- I[[t]]; C <- traits(M, pousser(POUSSEES[rep(i, 4), ], 7420000 + 1000 * k + 37 * (t - 1), 3)); 100 * mean(derniere_couche(rbind(Z[i, ], C), rep(rep(0:3, each = k), 5), 4)(Z[ou, ]) == vrai) })
    dire(k, " étiquettes par classe, avec quatre copies poussées : moyenne ", f(mean(r), 1), ", écart type ", f(ecart(r), 1))
  }
}

partie6 <- function() {
  L <- list("centrées" = POINTS, "poussées" = POUSSEES)
  for (nom in names(CIBLES)) for (cle in names(L)) dire("expérience ", nom, ", images ", cle, ", 20 étiquettes : points, hasard, appris ", ligne(sapply(c("points", "hasard", "appris"), function(q) mean(essais(variables(q, nom, L[[cle]], cle), nom, 20))), 1))
}

partie7 <- function() {
  for (k in c(5, 20)) {
    a <- essais(POUSSEES, "A", k); b <- essais(variables("appris", "A", POUSSEES, "poussées"), "A", k)
    dire(k, " étiquettes, vingt tirages : points de ", f(min(a), 1), " à ", f(max(a), 1), ", appris de ", f(min(b), 1), " à ", f(max(b), 1), " ; appris gagne ", sum(b > a), " fois sur 20")
  }
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
