# ============================================================================================
#  Module 9, séance 9.1 — Résumer sans perdre
#  Quelques nombres pour une image de 196 points : composantes principales ou autoencodeur ? Et pour 36 années d'inflation ?
#  Partie 1 : nombres inventés ; 2 à 5 et 7 : images RÉELLES (Fashion-MNIST) ; 6 : données RÉELLES (Banque mondiale)
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m9s01.R        toutes les parties (trois minutes) ;   Rscript tp_m9s01.R 3    une seule partie
# ============================================================================================
invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
f <- function(v, k = 2) sprintf(paste0("%.", k, "f"), ifelse(abs(v) < 0.5 * 10^-k, 0, v))
dire <- function(...) cat(..., "\n", sep = "")
ligne <- function(v, k = 2) paste(f(v, k), collapse = " ")

# Générateur de Park et Miller, puis nombres « normaux » par Box et Muller (deux nombres par paire).
uniformes <- function(graine, n) {
  x <- graine; u <- numeric(n + 10)
  for (i in seq_len(n + 10)) { x <- (16807 * x) %% 2147483647; u[i] <- x / 2147483647 }
  u[-(1:10)]
}
normales <- function(u) { p <- matrix(u, 2); r <- sqrt(-2 * log(p[1, ])); a <- 2 * pi * p[2, ]; as.vector(rbind(r * cos(a), r * sin(a))) }

# Les images de la séance 7.1 : 12 000 articles de mode. On réduit 28 x 28 points à 14 x 14, en faisant la moyenne de quatre points voisins.
fichier <- gzfile("articles.gz", "rb"); octets <- matrix(readBin(fichier, "integer", 12000 * 785, size = 1, signed = FALSE), 785); close(fichier)
ARTICLE <- octets[1, ]; GRAND <- octets[-1, ] / 255; coin <- as.vector(outer(seq(1, 27, 2), 28 * seq(0, 26, 2), "+"))
IMAGES <- t(GRAND[coin, ] + GRAND[coin + 1, ] + GRAND[coin + 28, ] + GRAND[coin + 29, ]) / 4
APP <- IMAGES[1:6000, ]; TEST <- IMAGES[8001:12000, ]  # 6 000 images pour apprendre, 4 000 jamais vues
plus <- function(X, m) sweep(X, 2, m, "+"); moins <- function(X, m) sweep(X, 2, m, "-")

# La part gardée : 1 moins l'erreur de reconstruction, divisée par la dispersion autour de l'image moyenne.
part <- function(X, R, m) 1 - sum((X - R)^2) / sum(moins(X, m)^2)

# Les composantes principales : les d directions qui gardent le plus. Résumer : projeter ; reconstruire : revenir.
composantes <- function(A, d) { m <- colMeans(A); list(m = m, V = eigen(crossprod(moins(A, m)), symmetric = TRUE)$vectors[, 1:d, drop = FALSE]) }
projeter <- function(X, q) plus(moins(X, q$m) %*% q$V %*% t(q$V), q$m)

# L'autoencodeur : p nombres -> H neurones -> d nombres (le code) -> H neurones -> p nombres. Sans couche courbe si H = 0.
coder <- function(X, r) { W <- r$W; h <- moins(X, r$m); if (length(W) == 4) plus(h %*% W[[1]], W[[2]]) else plus(tanh(plus(h %*% W[[1]], W[[2]])) %*% W[[3]], W[[4]]) }
decoder <- function(z, r) { W <- r$W; plus(if (length(W) == 4) plus(z %*% W[[3]], W[[4]]) else plus(tanh(plus(z %*% W[[5]], W[[6]])) %*% W[[7]], W[[8]]), r$m) }

# Apprendre : montrer des images, comparer la copie à l'original, corriger les poids (Adam, pas décroissant).
autoencodeur <- function(A, d, graine, H = 64, tours = 4000, lot = 64, pas = 0.005, m = colMeans(A)) {
  n <- nrow(A); p <- ncol(A); tailles <- if (H == 0) list(c(p, d), c(d, p)) else list(c(p, H), c(H, d), c(d, H), c(H, p)); C <- length(tailles)
  g <- normales(uniformes(graine, sum(sapply(tailles, function(a) prod(a) + prod(a) %% 2)))); W <- list()
  for (a in tailles) { W <- c(W, list(matrix(g[1:prod(a)], a[1], a[2], byrow = TRUE) / sqrt(a[1]), numeric(a[2]))); g <- g[-(1:(prod(a) + prod(a) %% 2))] }
  U <- matrix(floor(n * uniformes(graine + 500000, lot * tours)) + 1, lot); M <- V <- lapply(W, function(w) 0 * w); un <- rep(1, lot)
  for (i in 1:tours) {
    couches <- list(A[U[, i], ] - outer(un, m))
    for (j in 1:C) { s <- couches[[j]] %*% W[[2 * j - 1]] + outer(un, W[[2 * j]]); couches[[j + 1]] <- if (H > 0 && j %in% c(1, 3)) tanh(s) else s }
    e <- 2 * (couches[[C + 1]] - couches[[1]]) / lot; G <- vector("list", 2 * C)
    for (j in C:1) {  # la rétropropagation, de la sortie vers l'entrée
      G[[2 * j - 1]] <- crossprod(couches[[j]], e); G[[2 * j]] <- colSums(e); e <- e %*% t(W[[2 * j - 1]])
      if (H > 0 && j %in% c(2, 4)) e <- e * (1 - couches[[j]]^2)
    }
    for (j in seq_along(W)) {
      M[[j]] <- 0.9 * M[[j]] + 0.1 * G[[j]]; V[[j]] <- 0.999 * V[[j]] + 0.001 * G[[j]]^2
      W[[j]] <- W[[j]] - pas * (1 - (i - 1) / tours) * (M[[j]] / (1 - 0.9^i)) / (sqrt(V[[j]] / (1 - 0.999^i)) + 1e-8)
    }
  }
  list(m = m, W = W)
}

# Un autoencodeur entraîné sur n images, gardé en mémoire pour les parties suivantes.
MEMOIRE <- new.env()
reseau <- function(d, n = 6000) { cle <- paste(d, n); if (is.null(MEMOIRE[[cle]])) MEMOIRE[[cle]] <- autoencodeur(APP[1:n, ], d, 910000 + 7919 * d + 13 * n); MEMOIRE[[cle]] }
copier <- function(X, r) decoder(coder(X, r), r)

partie1 <- function() {
  X <- rbind(c(2, 1), c(1, 2))
  for (v in list(c(0.8, 0.6), sqrt(c(0.5, 0.5)))) {
    z <- as.vector(X %*% v); R <- outer(z, v)
    dire("direction ", ligne(v), " : codes ", ligne(z), " ; copies ", ligne(R[1, ]), " et ", ligne(R[2, ]), " ; erreur ", f(sum((X - R)^2)), " ; part gardée ", f(100 * (1 - sum((X - R)^2) / sum(X^2)), 1), " %")
  }
  X <- rbind(c(-1, 1), c(0, 0), c(1, 1)); q <- composantes(X, 1)
  dire("trois points sur une courbe : droite ", f(100 * part(X, projeter(X, q), q$m), 1), " % ; code z = x, copie (z, z au carré) : ", f(100 * part(X, cbind(X[, 1], X[, 1]^2), q$m), 1), " %")
}

partie2 <- function() {
  dire("une image : ", ncol(APP), " nombres ; 6000 images pour apprendre, 4000 jamais vues")
  for (d in c(1, 2, 4, 8, 16, 32, 64)) { q <- composantes(APP, d); dire(d, " nombres : composantes principales, part gardée ", f(100 * part(TEST, projeter(TEST, q), q$m), 1), " %") }
}

# Un autoencodeur sans courbe : deux multiplications de matrices, apprises par l'erreur. Que trouve-t-il ?
partie3 <- function() {
  for (d in 1:2) {
    q <- composantes(APP, d); r <- autoencodeur(APP, d, 913000 + d, H = 0, pas = 0.01)
    Q <- qr.Q(qr(t(r$W[[3]])))  # les directions du réseau, rendues perpendiculaires
    dire(d, " nombres : composantes ", f(100 * part(TEST, projeter(TEST, q), q$m), 1), " %, autoencodeur droit ", f(100 * part(TEST, copier(TEST, r), q$m), 1), " % ; accord des directions ", f(sum(crossprod(q$V, Q)^2) / d, 3))
  }
}

partie4 <- function() {
  dire("autoencodeur courbe, 2 nombres : ", sum(lengths(reseau(2)$W)), " poids")
  for (d in c(1, 2, 4, 8)) {
    q <- composantes(APP, d); r <- reseau(d)
    dire(d, " nombres : composantes ", f(100 * part(TEST, projeter(TEST, q), q$m), 1), " %, autoencodeur ", f(100 * part(TEST, copier(TEST, r), q$m), 1), " % (images apprises : ", f(100 * part(APP, copier(APP, r), q$m), 1), " %)")
  }
}

# Le code dit-il quel est l'article ? On ne l'a jamais dit au réseau. On devine d'après les 15 images apprises au code le plus proche.
deviner <- function(Z, X) {
  tZ <- t(Z); juste <- 0
  for (i in seq_len(nrow(X))) { v <- ARTICLE[order(colSums((tZ - X[i, ])^2))[1:15]]; juste <- juste + (which.max(tabulate(v + 1, 10)) - 1 == ARTICLE[8000 + i]) }
  100 * juste / nrow(X)
}

partie5 <- function() {
  X <- TEST[1:1000, ]
  for (d in c(2, 8)) {
    q <- composantes(APP, d); r <- reseau(d)
    dire(d, " nombres, article deviné : composantes ", f(deviner(moins(APP, q$m) %*% q$V, moins(X, q$m) %*% q$V), 1), " %, autoencodeur ", f(deviner(coder(APP, r), coder(X, r)), 1), " %")
  }
  dire("196 nombres, article deviné : ", f(deviner(APP, X), 1), " %")
}

# L'inflation : chaque pays est une ligne de 36 années, réduite comme à la séance 8.5. On cache 20 pays, on apprend avec 69 ; dix fois.
partie6 <- function() {
  L <- read.csv("inflation_pays.csv", encoding = "UTF-8", na.strings = ""); M <- unname(as.matrix(L[apply(L[, -(1:2)], 1, max) < 40, -(1:2)]))
  M <- M - rowMeans(M); M <- M / sqrt(rowMeans(M^2)); zero <- numeric(36); U <- matrix(uniformes(916001, 890), 10, byrow = TRUE)
  for (d in c(1, 2, 4)) {
    s <- sapply(0:9, function(k) {
      o <- order(U[k + 1, ]); A <- M[o[1:69], ]; B <- M[o[70:89], ]; V <- eigen(crossprod(A), symmetric = TRUE)$vectors[, 1:d, drop = FALSE]
      r <- autoencodeur(A, d, 916100 + 1009 * k + 97 * d, H = 16, tours = 1500, lot = 32, pas = 0.005, m = zero)
      c(part(A, A %*% V %*% t(V), zero), part(B, B %*% V %*% t(V), zero), part(A, copier(A, r), zero), part(B, copier(B, r), zero))
    })
    g <- 100 * rowMeans(s)
    dire(d, " nombres : pays appris, composantes ", f(g[1], 1), " %, autoencodeur ", f(g[3], 1), " % ; pays jamais vus, ", f(g[2], 1), " % et ", f(g[4], 1), " % ; composantes meilleures ", sum(s[2, ] > s[4, ]), " fois sur 10")
  }
}

# Combien d'images faut-il à l'autoencodeur pour dépasser les composantes principales ?
partie7 <- function() {
  t <- colMeans(TEST)
  for (n in c(50, 200, 1000, 6000)) {
    q <- composantes(APP[1:n, ], 2); r <- reseau(2, n)
    dire(n, " images : composantes ", f(100 * part(TEST, projeter(TEST, q), t), 1), " %, autoencodeur ", f(100 * part(TEST, copier(TEST, r), t), 1), " % ; sur les images apprises ", f(100 * part(APP[1:n, ], copier(APP[1:n, ], r), q$m), 1), " %")
  }
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
