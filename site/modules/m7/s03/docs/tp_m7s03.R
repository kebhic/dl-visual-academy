# ============================================================================================
#  Module 7, séance 7.3 — Un réseau qui voit
#  Un réseau à convolutions écrit à la main : le calcul avant, la rétropropagation, l'apprentissage, puis la comparaison avec un logit et un réseau dense
#  Partie 1 : nombres inventés ; 2 : comptage ; 3 à 7 : images RÉELLES (Fashion-MNIST, Zalando, 2017)
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m7s03.R        toutes les parties (une dizaine de minutes) ;   Rscript tp_m7s03.R 3    une seule partie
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

# Une couche : son type, où elle lit, ses poids W (entrées x sorties) et ses constantes b. Poids de départ : normales x racine(2 / entrées).
construire <- function(plan, graine) {
  N <- normales(graine, 90000); i <- 0; M <- list()
  for (q in plan) {
    c <- list(nom = q[[1]]); e <- 0
    if (c$nom == "conv") { c$lire <- lire_conv(q[[2]], q[[3]]); e <- 9 * q[[3]]; s <- q[[4]] }
    if (c$nom == "max") c$lire <- lire_carres(q[[2]], q[[3]])
    if (c$nom == "dense") { e <- q[[2]]; s <- q[[3]] }
    if (e > 0) { c$W <- matrix(N[i + 1:(e * s)], e) * sqrt(2 / e); c$b <- rep(0, s); i <- i + e * s }
    M[[length(M) + 1]] <- c
  }
  M
}

# Le calcul avant. Chaque couche garde ce qu'il faudra pour revenir. Rend la sortie S et le réseau M.
avant <- function(M, X) {
  n <- nrow(X)
  for (j in seq_along(M)) {
    c <- M[[j]]
    if (c$nom == "conv") { c$P <- X[, c$lire]; dim(c$P) <- c(length(c$P) / ncol(c$lire), ncol(c$lire)); X <- c$P %*% c$W + rep(c$b, each = nrow(c$P)); dim(X) <- c(n, length(X) / n) }
    else if (c$nom == "relu") { c$actif <- X > 0; X <- X * c$actif }
    else if (c$nom == "max") {
      c$large <- ncol(X); Q <- X[, c$lire[, 1], drop = FALSE]; c$quel <- matrix(1, n, ncol(Q))
      for (k in 2:4) { A <- X[, c$lire[, k], drop = FALSE]; plus <- A > Q; Q[plus] <- A[plus]; c$quel[plus] <- k }
      X <- Q
    }
    else { c$P <- X; X <- X %*% c$W + rep(c$b, each = n) }
    M[[j]] <- c
  }
  list(S = X, M = M)
}

# Le retour : D est la dérivée de la perte par rapport à la sortie de la couche. On note les dérivées des poids, puis on remonte.
arriere <- function(M, D) {
  n <- nrow(D)
  for (j in rev(seq_along(M))) {
    c <- M[[j]]
    if (c$nom == "conv") {
      dim(D) <- c(nrow(c$P), ncol(c$W)); c$dW <- crossprod(c$P, D); c$db <- colSums(D)
      if (j > 1) {
        Q <- tcrossprod(D, c$W); D <- matrix(0, n, max(c$lire))
        for (k in seq_len(ncol(Q))) D[, c$lire[, k]] <- D[, c$lire[, k]] + Q[, k]
      }
    }
    else if (c$nom == "relu") D <- D * c$actif
    else if (c$nom == "max") { Q <- D; D <- matrix(0, n, c$large); for (k in 1:4) D[, c$lire[, k]] <- Q * (c$quel == k) }
    else { c$dW <- crossprod(c$P, D); c$db <- colSums(D); D <- tcrossprod(D, c$W) }
    M[[j]] <- c
  }
  M
}

# Dix scores -> dix probabilités (softmax) -> la perte : moins le logarithme de la probabilité de la bonne classe. Rend aussi la dérivée.
perte <- function(S, y) { E <- exp(S - do.call(pmax, as.data.frame(S))); p <- E / rowSums(E); list(l = -mean(log(p[cbind(seq_along(y), y + 1)])), D = (p - outer(y, 0:9, "==")) / length(y)) }
prevoir <- function(M, X) unlist(lapply(split(seq_len(nrow(X)), (seq_len(nrow(X)) - 1) %/% 1000), function(i) max.col(avant(M, X[i, , drop = FALSE])$S, "first") - 1), use.names = FALSE)
juste <- function(M, X, ou) 100 * mean(prevoir(M, X[ou, ]) == ARTICLE[ou])

# L'apprentissage : douze passages, paquets de 100 images, optimiseur Adam (séance 1.5), pas qui diminue. Rend le réseau et son histoire.
entrainer <- function(plan, X = POINTS, graine = 7300, passages = 12, pas = 0.01) {
  M <- construire(plan, graine); h <- NULL; t <- 0; U <- matrix(uniformes(graine + 730000, 6000 * passages), 6000); m <- v <- lapply(M, function(c) list(W = 0, b = 0))
  for (e in seq_len(passages)) {
    ordre <- order(U[, e]); L <- 0
    for (i in seq(1, 6000, 100)) {
      q <- ordre[i:(i + 99)]; t <- t + 1; s <- avant(M, X[q, ]); l <- perte(s$S, ARTICLE[q]); M <- arriere(s$M, l$D); L <- L + l$l / 60
      for (j in seq_along(M)) if (!is.null(M[[j]]$W)) for (a in c("W", "b")) {
        d <- M[[j]][[paste0("d", a)]]; m[[j]][[a]] <- 0.9 * m[[j]][[a]] + 0.1 * d; v[[j]][[a]] <- 0.999 * v[[j]][[a]] + 0.001 * d^2
        M[[j]][[a]] <- M[[j]][[a]] - pas * (1 - (e - 1) / passages) * (m[[j]][[a]] / (1 - 0.9^t)) / (sqrt(v[[j]][[a]] / (1 - 0.999^t)) + 1e-8)
      }
    }
    h <- rbind(h, c(L, juste(M, X, REG)))
  }
  list(M = M, h = h)
}

# Les trois réseaux : un logit (une couche), un réseau dense (une couche cachée de 100 neurones), un réseau à convolutions.
LOGIT <- list(list("dense", 784, 10)); DENSE <- list(list("dense", 784, 100), list("relu"), list("dense", 100, 10))
CONV <- list(list("conv", 28, 1, 8), list("relu"), list("max", 26, 8), list("conv", 13, 8, 16), list("relu"), list("max", 11, 16), list("dense", 400, 10))
MELANGE <- (0:783 * 295) %% 784 + 1  # les points, mélangés de la même façon dans toutes les images (séance 7.1)
deja <- new.env()
reseau <- function(nom, plan, X = POINTS) { if (is.null(deja[[nom]])) deja[[nom]] <- entrainer(plan, X); deja[[nom]] }  # n'entraîner chaque réseau qu'une fois
nombre_poids <- function(M) sum(sapply(M, function(c) length(c$W) + length(c$b)))
decaler <- function(X, d) { A <- array(X, c(nrow(X), 28, 28)); S <- array(0, dim(A)); S[, (d + 1):28, ] <- A[, 1:(28 - d), ]; matrix(S, nrow(X)) }
ligne <- function(v, k = 0) paste(f(v, k), collapse = " ")

partie1 <- function() {
  x <- c(0, 2, 1); w <- c(1, 0.5); v <- 2; y <- 4
  for (tour in c("départ", "après un pas")) {
    s <- c(sum(w * x[1:2]), sum(w * x[2:3])); k <- which.max(s); r <- v * s[k] - y
    dire(tour, " : réponses ", ligne(s, 2), ", maximum ", f(s[k]), ", sortie ", f(v * s[k]), ", perte ", f(r^2 / 2, 3))
    dw <- r * v * x[k:(k + 1)]; dv <- r * s[k]; dire("   dérivées : filtre ", ligne(dw, 2), ", dernier poids ", f(dv)); w <- w - 0.01 * dw; v <- v - 0.01 * dv
  }
}

partie2 <- function() {
  M <- construire(CONV, 7300); X <- POINTS[1, , drop = FALSE]; dire("entrée : 1 tableau de 28 x 28, 784 nombres")
  t <- c("8 tableaux de 26 x 26", "", "8 tableaux de 13 x 13", "16 tableaux de 11 x 11", "", "16 tableaux de 5 x 5", "10 scores")
  for (j in 1:7) { X <- avant(M[j], X)$S; if (t[j] != "") dire(M[[j]]$nom, " : ", t[j], ", ", ncol(X), " nombres, ", nombre_poids(M[j]), " poids") }
  dire("poids en tout : convolutions ", nombre_poids(M), ", logit ", nombre_poids(construire(LOGIT, 1)), ", dense ", nombre_poids(construire(DENSE, 1)))
}

# La rétropropagation est-elle juste ? On bouge un poids d'un cheveu, et l'on regarde la perte bouger. Un cheveu vraiment fin (un dix-millionième) : le maximum a des coins.
partie3 <- function() {
  M <- construire(CONV, 7300); X <- POINTS[1:20, ]; y <- ARTICLE[1:20]; s <- avant(M, X); G <- arriere(s$M, perte(s$S, y)$D); noms <- c("première convolution", "deuxième convolution", "couche dense")
  bouge <- function(j, i, h) { M[[j]]$W[i, 3] <- M[[j]]$W[i, 3] + h; perte(avant(M, X)$S, y)$l }
  for (n in 1:3) {
    j <- c(1, 4, 7)[n]; i <- c(2, 5, 8)
    dire(noms[n], " : rétropropagation ", ligne(G[[j]]$dW[i, 3], 5), " ; en bougeant le poids ", ligne(sapply(i, function(k) (bouge(j, k, 1e-7) - bouge(j, k, -1e-7)) / 2e-7), 5))
  }
}

partie4 <- function() {
  r <- reseau("conv", CONV); for (e in seq_len(nrow(r$h))) dire("passage ", e, " : perte ", f(r$h[e, 1], 3), ", justes au réglage ", f(r$h[e, 2], 1), " %")
  dire("justes : apprentissage ", f(juste(r$M, POINTS, APP), 1), " %, test ", f(juste(r$M, POINTS, TEST), 1), " %")
}

partie5 <- function() {
  L <- list(logit = LOGIT, dense = DENSE, conv = CONV)
  for (n in names(L)) {
    r <- reseau(n, L[[n]])
    dire(n, " : ", nombre_poids(r$M), " poids, justes : apprentissage ", f(juste(r$M, POINTS, APP), 1), " %, réglage ", f(r$h[12, 2], 1), " %, test ", f(juste(r$M, POINTS, TEST), 1), " %")
  }
  v <- prevoir(r$M, POINTS[TEST, ]) == ARTICLE[TEST]
  dire("conv, par classe : ", paste(CLASSES, f(100 * sapply(0:9, function(j) mean(v[ARTICLE[TEST] == j])), 0), collapse = ", "))
}

# Deux épreuves : pousser les images de test ; mélanger les points partout, puis tout réapprendre.
partie6 <- function() {
  L <- list(logit = LOGIT, dense = DENSE, conv = CONV)
  for (n in names(L)) { M <- reseau(n, L[[n]])$M; dire(n, ", décalage 0 1 2 3 4 : ", ligne(sapply(0:4, function(d) 100 * mean(prevoir(M, decaler(POINTS[TEST, ], d)) == ARTICLE[TEST])), 1)) }
  X <- POINTS[, MELANGE]
  for (n in c("dense", "conv")) dire(n, ", points mélangés : justes au test ", f(juste(reseau(paste(n, "mélangé"), L[[n]], X)$M, X, TEST), 1), " %")
}

# Regarder les huit premiers filtres : leurs neuf poids, puis ce que l'on perd si l'on éteint le filtre.
partie7 <- function() {
  M <- reseau("conv", CONV)$M; W <- M[[1]]$W; b <- M[[1]]$b; r <- juste(M, POINTS, TEST)
  for (j in 1:8) {
    M[[1]]$W <- W; M[[1]]$W[, j] <- 0; M[[1]]$b <- b; M[[1]]$b[j] <- 0
    dire("filtre ", j, " : ", paste(sapply(c(1, 4, 7), function(k) ligne(W[k:(k + 2), j], 2)), collapse = " | "), " ; éteint : ", f(juste(M, POINTS, TEST) - r, 1), " points")
  }
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
