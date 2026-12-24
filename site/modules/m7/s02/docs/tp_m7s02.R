# ============================================================================================
#  Module 7, séance 7.2 — La convolution
#  Un petit filtre qui glisse sur l'image : le calculer, compter ses poids, l'apprendre par régression, puis s'en servir pour classer
#  Partie 1 : nombres inventés ; 2, 4, 6, 7 : images RÉELLES (Fashion-MNIST, Zalando, 2017) ; 3 : comptage ; 5 : images réelles, bruit SIMULÉ
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m7s02.R        toutes les parties (deux minutes environ) ;   Rscript tp_m7s02.R 3    une seule partie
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

# Les images : 12 000 articles de mode, 28 x 28 points, de 0 (noir) à 1 (blanc). 6 000 pour apprendre, 2 000 pour régler, 4 000 pour tester.
CLASSES <- c("t-shirt", "pantalon", "pull", "robe", "manteau", "sandale", "chemise", "basket", "sac", "bottine")
fichier <- gzfile("articles.gz", "rb"); octets <- matrix(readBin(fichier, "integer", 12000 * 785, size = 1, signed = FALSE), 785); close(fichier)
ARTICLE <- octets[1, ]; IMAGES <- aperm(array(octets[-1, ] / 255, c(28, 28, 12000)), c(3, 2, 1)); rm(octets)  # images x lignes x colonnes
APP <- 1:6000; REG <- 6001:8000; TEST <- 8001:12000

# La convolution : on pose le filtre w sur chaque carré de l'image, on multiplie case par case, on additionne. X : images x lignes x colonnes.
convolution <- function(X, w) {
  h <- dim(X)[2] - nrow(w) + 1; c <- dim(X)[3] - ncol(w) + 1; S <- array(0, c(dim(X)[1], h, c))
  for (a in seq_len(nrow(w))) for (b in seq_len(ncol(w))) if (w[a, b] != 0) S <- S + w[a, b] * X[, a - 1 + seq_len(h), b - 1 + seq_len(c), drop = FALSE]
  S
}

# Quatre filtres de bord écrits à la main : vertical, horizontal, et les deux diagonales.
VERTICAL <- rbind(c(-1, 0, 1), c(-1, 0, 1), c(-1, 0, 1)); HORIZONTAL <- t(VERTICAL)
DIAGONALE <- rbind(c(0, 1, 1), c(-1, 0, 1), c(-1, -1, 0)); FILTRES <- list(VERTICAL, HORIZONTAL, DIAGONALE, DIAGONALE[, 3:1])

# Résumer : la moyenne (ou le maximum) de chaque carré k x k. Rend une ligne par image.
resumer <- function(S, k, maximum = FALSE) {
  h <- dim(S)[2] %/% k; c <- dim(S)[3] %/% k; r <- NULL
  for (a in seq_len(k)) for (b in seq_len(k)) {
    t <- S[, a + k * (seq_len(h) - 1), b + k * (seq_len(c) - 1), drop = FALSE]
    r <- if (is.null(r)) t else if (maximum) pmax(r, t) else r + t
  }
  matrix(if (maximum) r else r / k^2, dim(S)[1])
}

# Les traits d'une image : chaque filtre, sa partie positive et sa partie négative, puis le résumé.
traits <- function(X, filtres = FILTRES, k = 4, maximum = FALSE) {
  do.call(cbind, lapply(filtres, function(w) { S <- convolution(X, w); cbind(resumer(S * (S > 0), k, maximum), resumer(-S * (S < 0), k, maximum)) }))
}
pixels <- function(X) matrix(X, dim(X)[1])
carres <- function(X) resumer(X, 4)

# Un classement linéaire : dix régressions (« est-ce un sac : 0 ou 1 ? »), avec une pénalité ; on choisit la plus grande des dix réponses.
classer <- function(Z, y, penalite) {
  m <- colMeans(Z); Y <- outer(y, 0:9, "==") + 0; q <- colMeans(Y); A <- Z - rep(m, each = nrow(Z))
  b <- solve(crossprod(A) + diag(penalite * nrow(A), ncol(A)), crossprod(A, Y - rep(q, each = nrow(Y))), tol = 1e-30)
  function(Q) max.col((Q - rep(m, each = nrow(Q))) %*% b + rep(q, each = nrow(Q)), "first") - 1
}
# La pénalité est choisie sur les 2 000 images de réglage, jamais sur le test.
entrainer <- function(voir, X = IMAGES[APP, , ], y = ARTICLE[APP]) {
  Z <- voir(X); V <- voir(IMAGES[REG, , ]); L <- c(0.0001, 0.001, 0.01, 0.1)
  r <- sapply(L, function(a) mean(classer(Z, y, a)(V) == ARTICLE[REG])); a <- L[which.max(r)]; h <- classer(Z, y, a)
  list(h = function(X) h(voir(X)), p = ncol(Z), a = a)
}

# Pousser l'image de d colonnes vers la droite ; du noir entre à gauche.
decaler <- function(X, d) { n <- dim(X)[3]; S <- array(0, dim(X)); S[, , (d + 1):n] <- X[, , 1:(n - d)]; S }
juste <- function(h, X, y) 100 * mean(h(X) == y)
ligne <- function(v, k = 0) paste(f(v, k), collapse = " ")

partie1 <- function() {
  x <- array(rep(c(0, 0, 1, 1, 1), each = 5), c(1, 5, 5)); L <- list(vertical = VERTICAL, horizontal = HORIZONTAL)
  for (n in names(L)) dire("image 5 x 5, filtre ", n, " : ", paste(apply(convolution(x, L[[n]])[1, , ], 1, ligne), collapse = " | "))
  L <- list("ligne" = c(0, 0, 0, 1, 1, 0, 0, 0), "ligne décalée" = c(0, 0, 0, 0, 1, 1, 0, 0))
  for (n in names(L)) { s <- as.vector(convolution(array(L[[n]], c(1, 1, 8)), rbind(c(-1, 0, 1)))); dire(n, " : réponse ", ligne(s), " ; somme des positifs ", f(sum(pmax(s, 0)), 0), ", maximum ", f(max(s), 0)) }
}

# Quels bords dans quels articles ? Part des bords verticaux dans l'énergie (somme des carrés) des deux réponses.
partie2 <- function() {
  e <- lapply(list(VERTICAL, HORIZONTAL), function(w) rowSums(convolution(IMAGES[APP, , ], w)^2)); p <- e[[1]] / (e[[1]] + e[[2]])
  for (c in 0:9) { i <- ARTICLE[APP] == c; dire(CLASSES[c + 1], " : ", sum(i), " images, part des bords verticaux ", f(100 * mean(p[i]), 1), " %") }
}

partie3 <- function() {
  for (q in list(c(5, 3, 0, 1), c(28, 3, 0, 1), c(28, 3, 1, 1), c(28, 5, 2, 1), c(28, 3, 1, 2), c(28, 2, 0, 2)))
    dire("image ", q[1], ", filtre ", q[2], ", marge ", q[3], ", pas ", q[4], " : sortie ", (q[1] + 2 * q[3] - q[2]) %/% q[4] + 1)
  dire("de 28 x 28 à 26 x 26 : couche dense ", f(28 * 28 * 26 * 26 + 26 * 26, 0), " poids, un filtre 3 x 3 ", 3 * 3 + 1, " poids")
}

# Décaler l'image, ou décaler la réponse : c'est la même chose. Images posées sur un fond noir de 40 x 40, pour ne rien perdre.
partie4 <- function() {
  X <- array(0, c(4000, 40, 40)); X[, 7:34, 7:34] <- IMAGES[TEST, , ]; S <- convolution(X, VERTICAL); D <- convolution(decaler(X, 3), VERTICAL)
  dire("filtrer puis décaler, décaler puis filtrer : plus grand écart ", f(max(abs(decaler(S, 3) - D)), 6))
  dire("moyenne des réponses positives : plus grand écart ", f(max(abs(rowMeans(S * (S > 0)) - rowMeans(D * (D > 0)))), 6))
  A <- pixels(X); for (d in 1:4) { B <- pixels(decaler(X, d)); dire("image et image décalée de ", d, " : corrélation des points ", f(mean(sapply(1:4000, function(i) cor(A[i, ], B[i, ]))))) }
}

# Apprendre un filtre = une régression. Chaque carré 3 x 3 est une observation, ses neuf points sont les variables, la réponse est y.
partie5 <- function() for (n in c(1, 20)) {
  X <- IMAGES[1:n, , , drop = FALSE]; ordre <- function(S) as.vector(aperm(S, c(3, 2, 1)))
  Z <- do.call(cbind, lapply(1:9, function(j) { a <- (j - 1) %/% 3; b <- (j - 1) %% 3; ordre(X[, a + 1:26, b + 1:26, drop = FALSE]) }))
  y <- ordre(convolution(X, VERTICAL)) + 0.5 * normales(7250, 676 * n); V <- solve(crossprod(Z)); w <- as.vector(V %*% crossprod(Z, y))
  s <- sqrt(sum((y - Z %*% w)^2) / (length(y) - 9) * diag(V))
  dire(n, " image(s), ", length(y), " carrés : filtre ", paste(sapply(c(1, 4, 7), function(j) ligne(w[j:(j + 2)], 2)), collapse = " | "), " ; erreurs types de ", f(min(s), 3), " à ", f(max(s), 3))
}

partie6 <- function() {
  L <- list("points bruts" = pixels, "moyennes de carrés 4 x 4, sans filtre" = carres, "quatre filtres, puis moyennes 4 x 4" = traits)
  for (n in names(L)) {
    m <- entrainer(L[[n]]); r <- m$h(IMAGES[TEST, , ]) == ARTICLE[TEST]
    dire(n, " : ", m$p, " variables, pénalité ", f(m$a, 4), ", justes au test ", f(100 * mean(r), 1), " %")
    dire("   ", paste(CLASSES, f(100 * sapply(0:9, function(j) mean(r[ARTICLE[TEST] == j])), 0), collapse = ", "))
  }
}

# Les images de test sont poussées vers la droite. Les modèles, eux, ne changent pas.
partie7 <- function() {
  L <- list("points bruts" = pixels, "filtres, moyennes 4 x 4" = traits, "filtres, moyennes 13 x 13" = function(X) traits(X, k = 13))
  for (n in names(L)) { h <- entrainer(L[[n]])$h; dire(n, ", décalage 0 1 2 3 4 : ", ligne(sapply(0:4, function(d) juste(h, decaler(IMAGES[TEST, , ], d), ARTICLE[TEST])), 1)) }
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
