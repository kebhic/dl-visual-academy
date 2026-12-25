# ============================================================================================
#  Module 9, séance 9.2 — Ce qui ne ressemble à rien
#  Repérer un cas étrange : la distance à la moyenne, ou l'erreur d'une copie (composantes principales, autoencodeur)
#  Partie 1 : nombres inventés ; 2 à 4 : images RÉELLES (Fashion-MNIST) ; 5, 6 : crédits RÉELS ; 7 : données RÉELLES (Banque mondiale)
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m9s02.R        toutes les parties (deux à trois minutes) ;   Rscript tp_m9s02.R 3    une seule partie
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
NOMS <- c("t-shirt", "pantalon", "pull", "robe", "manteau", "sandale", "chemise", "basket", "sac", "bottine")
plus <- function(X, m) sweep(X, 2, m, "+"); moins <- function(X, m) sweep(X, 2, m, "-")

# Les composantes principales : les d directions qui gardent le plus. Résumer : projeter ; reconstruire : revenir.
composantes <- function(A, d) { m <- colMeans(A); list(m = m, V = eigen(crossprod(moins(A, m)), symmetric = TRUE)$vectors[, 1:d, drop = FALSE]) }
projeter <- function(X, q) plus(moins(X, q$m) %*% q$V %*% t(q$V), q$m)

# L'autoencodeur : p nombres -> H neurones -> d nombres (le code) -> H neurones -> p nombres. Sans couche courbe si H = 0.
coder <- function(X, r) { W <- r$W; h <- moins(X, r$m); if (length(W) == 4) plus(h %*% W[[1]], W[[2]]) else plus(tanh(plus(h %*% W[[1]], W[[2]])) %*% W[[3]], W[[4]]) }
decoder <- function(z, r) { W <- r$W; plus(if (length(W) == 4) plus(z %*% W[[3]], W[[4]]) else plus(tanh(plus(z %*% W[[5]], W[[6]])) %*% W[[7]], W[[8]]), r$m) }

# Apprendre : montrer des images, comparer la copie à l'original, corriger les poids (Adam, pas décroissant).
autoencodeur <- function(A, d, graine, H = 64, tours = 2000, lot = 64, pas = 0.005, m = colMeans(A)) {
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

# Trois scores d'étrangeté : la distance au carré à la moyenne ; l'erreur de la copie, par composantes principales ou par autoencodeur.
distance <- function(A, X) rowSums(moins(X, colMeans(A))^2)
erreur_composantes <- function(A, X, d) rowSums((X - projeter(X, composantes(A, d)))^2)
erreur_reseau <- function(A, X, d, graine, H = 64) { r <- autoencodeur(A, d, graine, H = H); rowSums((X - decoder(coder(X, r), r))^2) }

# L'aire sous la courbe : la chance qu'un cas étrange ait un score plus haut qu'un cas ordinaire (0,5 : pile ou face).
aire <- function(score, etrange) { r <- rank(score, ties.method = "first"); n <- sum(etrange); (sum(r[etrange]) - n * (n + 1) / 2) / (n * (length(score) - n)) }

# Apprendre sans l'article a (6 000 images, moins les siennes), puis noter 4 000 images jamais vues, où il est présent.
sans_article <- function(a) list(A = IMAGES[1:6000, ][ARTICLE[1:6000] != a, ], X = IMAGES[8001:12000, ], y = ARTICLE[8001:12000] == a)

# Les crédits de la séance 6.5 : quinze variables, réduites avec les 3 200 premiers dossiers ; 1 254 dossiers jamais vus.
credits <- function() {
  C <- read.csv("credit.csv"); nombre <- function(k) { v <- C[[k]]; s <- sort(v); ifelse(is.na(v), s[(length(s) - 1) %/% 2 + 1], v) }; oui <- function(k, w) as.numeric(C[[k]] == w)
  X <- cbind(nombre("seniority"), nombre("time"), nombre("age"), nombre("expenses"), nombre("income"), as.numeric(is.na(C$income)), log(1 + nombre("assets")), log(1 + nombre("debt")),
             nombre("amount"), nombre("amount") / nombre("price"), oui("records", "yes"), oui("job", "fixed"), oui("job", "partime"), oui("home", "owner"), oui("marital", "married")); X[is.na(X)] <- 0
  o <- order(uniformes(6500, nrow(C))); A <- X[o[1:3200], ]; B <- X[o[-(1:3200)], ]; y <- C$status[o] == "bad"; m <- colMeans(A); s <- sqrt(colMeans(moins(A, m)^2)); r <- function(D) sweep(moins(D, m), 2, s, "/")
  list(A = r(A), B = r(B), ya = y[1:3200], yb = y[-(1:3200)], brut = B)
}
VARIABLES <- c("ancienneté", "durée", "âge", "dépenses", "revenu", "revenu absent", "avoirs", "dettes", "montant", "montant / prix", "impayé connu", "emploi fixe", "temps partiel", "propriétaire", "marié")

partie1 <- function() {
  X <- rbind(c(3, 3), c(1, -1)); v <- c(1, 1) / sqrt(2); R <- outer(as.vector(X %*% v), v)
  for (i in 1:2) dire("point ", c("A", "B")[i], " ", ligne(X[i, ], 0), " : distance au carré ", f(sum(X[i, ]^2), 0), " ; copie ", ligne(R[i, ], 0), " ; erreur de la copie ", f(sum((X[i, ] - R[i, ])^2), 0))
  dire("aire, étranges 5 et 2, ordinaires 1, 3, 1.5 : ", f(aire(c(5, 2, 1, 3, 1.5), c(TRUE, TRUE, FALSE, FALSE, FALSE)), 3))
  dire("1000 cas, 10 étranges, 60 % repérés, 5 % de fausses alertes : ", f(10 * 0.6, 0), " vraies alertes, ", f(990 * 0.05, 1), " fausses ; part de vraies ", f(100 * 6 / (6 + 49.5), 1), " %")
}

# Un réseau qui n'a jamais vu de sac. L'alerte sonne au-dessus de l'erreur dépassée par 5 % des images ordinaires de réglage.
partie2 <- function() {
  s <- sans_article(8); y <- s$y; r <- autoencodeur(s$A, 8, 928008); err <- function(X) rowSums((X - decoder(coder(X, r), r))^2); e <- err(s$X)
  R <- sort(err(IMAGES[6001:8000, ][ARTICLE[6001:8000] != 8, ])); seuil <- R[floor(0.95 * length(R)) + 1]
  dire("appris sur ", nrow(s$A), " images, sans aucun sac ; erreur médiane : ordinaires ", f(median(e[!y])), ", sacs ", f(median(e[y])))
  dire("seuil ", f(seuil), " : sacs repérés ", f(100 * mean(e[y] > seuil), 1), " %, fausses alertes ", f(100 * mean(e[!y] > seuil), 1), " % ; aire ", f(aire(e, y), 3))
}

partie3 <- function() {
  S <- t(sapply(0:9, function(a) {
    s <- sans_article(a); v <- c(aire(distance(s$A, s$X), s$y), aire(erreur_composantes(s$A, s$X, 8), s$y), aire(erreur_reseau(s$A, s$X, 8, 920000 + 1001 * a), s$y))
    dire(NOMS[a + 1], " : distance ", f(v[1]), ", composantes ", f(v[2]), ", autoencodeur ", f(v[3])); v
  }))
  dire("moyenne : ", ligne(colMeans(S)), " ; meilleure méthode : ", paste(tabulate(apply(S, 1, which.max), 3), collapse = " "), " articles sur 10")
}

# La taille du code : trop petit, tout est mal copié ; trop grand, tout est bien copié, même l'étrange.
partie4 <- function() {
  L <- lapply(0:9, sans_article)
  for (d in c(1, 2, 8, 32, 100, 180)) { s <- sapply(L, function(q) aire(erreur_composantes(q$A, q$X, d), q$y)); dire(d, " composantes : aire moyenne ", f(mean(s)), " ; sac ", f(s[9]), ", sandale ", f(s[6]), ", chemise ", f(s[7])) }
}

# Un dossier étrange est-il un mauvais payeur ? Les trois scores n'ont jamais vu les remboursements ; le logit, si.
partie5 <- function() {
  D <- credits(); A <- D$A; B <- D$B; yb <- D$yb; G <- cbind(1, A); w <- numeric(16)
  for (i in 1:12) { p <- as.vector(1 / (1 + exp(-G %*% w))); w <- w + as.vector(solve(crossprod(G, G * (p * (1 - p))) + 1e-6 * diag(16), crossprod(G, D$ya - p))) }
  dire(nrow(B), " dossiers jamais vus, ", f(100 * mean(yb), 1), " % non remboursés")
  L <- list("distance" = distance(A, B), "composantes, 4 nombres" = erreur_composantes(A, B, 4), "autoencodeur, 4 nombres" = erreur_reseau(A, B, 4, 925004, H = 16), "logit, qui connaît les remboursements" = as.vector(cbind(1, B) %*% w))
  for (nom in names(L)) dire(nom, " : aire ", f(aire(L[[nom]], yb)), " ; parmi les 63 scores les plus hauts, ", f(100 * mean(yb[order(-L[[nom]])[1:63]]), 0), " % non remboursés")
}

# Pourquoi ce dossier est-il étrange ? On regarde quelle variable fait la distance.
partie6 <- function() {
  D <- credits(); c <- moins(D$B, colMeans(D$A))^2; s <- rowSums(c)
  for (i in order(-s)[1:5]) { k <- order(-c[i, ])[1:2]; dire("distance ", f(s[i], 0), " : ", paste0(VARIABLES[k], " ", f(D$brut[i, k], 1), " (", f(100 * c[i, k] / s[i], 0), " %)", collapse = ", "), if (D$yb[i]) " ; non remboursé" else " ; remboursé") }
}

# Les pays : une ligne de 36 années, réduite ; copie par quatre composantes, calculées sans le pays.
partie7 <- function() {
  L <- read.csv("inflation_pays.csv", encoding = "UTF-8", na.strings = ""); L <- L[apply(L[, -(1:2)], 1, max) < 40, ]; M <- unname(as.matrix(L[, -(1:2)])); M <- M - rowMeans(M); M <- M / sqrt(rowMeans(M^2))
  E <- t(sapply(1:89, function(i) { V <- eigen(crossprod(M[-i, ]), symmetric = TRUE)$vectors[, 1:4]; as.vector(M[i, ] - V %*% crossprod(V, M[i, ]))^2 })); o <- order(-rowMeans(E)); garde <- 100 * (1 - rowMeans(E))
  dire("les moins bien copiés : ", paste0(L$pays[o[1:6]], " ", f(garde[o[1:6]], 0), " %", collapse = ", "))
  dire("les mieux copiés : ", paste0(L$pays[rev(o)[1:4]], " ", f(garde[rev(o)[1:4]], 0), " %", collapse = ", "))
  a <- which(L$code == "DZA"); k <- order(-E[a, ])[1:4]
  dire("Algérie : ", f(garde[a], 0), " %, rang ", which(o == a), " sur 89 ; années les plus étranges : ", paste0(1989 + k, " (", f(100 * E[a, k] / sum(E[a, ]), 0), " %)", collapse = ", "))
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
