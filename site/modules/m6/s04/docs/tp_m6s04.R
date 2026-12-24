# ============================================================================================
#  Module 6, séance 6.4 — Ouvrir la boîte
#  Importance par permutation, effets partiels et valeurs de Shapley, écrits à la main, sur le boosting et le réseau des séances 6.2 et 6.3
#  Partie 1 : nombres inventés ; 2 à 6 : données RÉELLES (Current Population Survey, États-Unis, mars 1988) ; 7 : SIMULATION
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m6s04.R        toutes les parties (une à deux minutes) ;   Rscript tp_m6s04.R 3    une seule partie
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

# Les données de la séance 6.2, avec le même partage : 16 000 hommes pour apprendre, 4 000 hommes nouveaux pour expliquer. Le test ne sert pas.
D <- read.csv("cps1988.csv", stringsAsFactors = FALSE); y <- log(D$wage)
X <- cbind(D$education, D$experience, D$ethnicity == "afam", D$smsa == "yes", D$parttime == "yes", D$region == "midwest", D$region == "south", D$region == "west") + 0
HASARD <- order(uniformes(6200, length(y))); AJU <- HASARD[1:16000]; VAL <- HASARD[16001:20000]
rmse <- function(e) sqrt(mean(e^2))

# Un arbre : à chaque niveau, chaque groupe cherche la question « variable <= seuil ? » qui réduit le plus la somme des carrés.
# X : entiers ; w : poids ; prof : profondeur ; feuille : effectif minimal.
arbre <- function(X, t, w, prof, feuille) {
  bas <- apply(X, 2, min); Q <- X - rep(bas, each = nrow(X)); taille <- apply(Q, 2, max) + 1
  variable <- seuil <- valeur <- numeric(2^(prof + 1)); noeud <- rep(1, length(t)); wt <- w * t; som <- cbind(w, wt)
  for (d in 0:prof) {
    a <- 2^d; i <- which(noeud >= a); k <- noeud[i] - a + 1; N <- S <- numeric(a); r <- rowsum(som[i, , drop = FALSE], k); g <- as.integer(rownames(r)); N[g] <- r[, 1]; S[g] <- r[, 2]
    valeur[a:(2 * a - 1)] <- ifelse(N > 0, S / pmax(N, 1), 0); if (d == prof) break
    meilleur <- rep(1e-9, a); v <- c <- numeric(a)
    for (j in seq_len(ncol(X))) {
      if (taille[j] < 2) next
      cle <- (Q[i, j]) * a + k; r <- rowsum(som[i, , drop = FALSE], cle); g <- as.integer(rownames(r)); nl <- sl <- matrix(0, a, taille[j]); nl[g] <- r[, 1]; sl[g] <- r[, 2]
      for (b in seq_len(taille[j])[-1]) { nl[, b] <- nl[, b] + nl[, b - 1]; sl[, b] <- sl[, b] + sl[, b - 1] }
      nl <- nl[, -taille[j], drop = FALSE]; sl <- sl[, -taille[j], drop = FALSE]; nr <- N - nl; sr <- S - sl
      gain <- ifelse(nl >= feuille & nr >= feuille, sl^2 / pmax(nl, 1) + sr^2 / pmax(nr, 1) - S^2 / pmax(N, 1), -1)
      e <- gain[cbind(1:a, max.col(gain, "first"))]; q <- e > meilleur + 1e-9; pos <- max.col(gain >= e - 1e-9, "first")
      meilleur[q] <- e[q]; v[q] <- j; c[q] <- pos[q] - 1 + bas[j]
    }
    variable[a:(2 * a - 1)] <- v; seuil[a:(2 * a - 1)] <- c; coupe <- v[k] > 0; z <- i[coupe]; n <- noeud[z]
    noeud[i[!coupe]] <- 0; noeud[z] <- 2 * n + (X[cbind(z, variable[n])] > seuil[n])
  }
  list(variable = variable, seuil = seuil, valeur = valeur, prof = prof)
}
suivre <- function(A, X) {
  n <- rep(1, nrow(X))
  for (d in seq_len(A$prof)) { z <- which(A$variable[n] > 0 & n < 2^A$prof); n[z] <- 2 * n[z] + (X[cbind(z, A$variable[n[z]])] > A$seuil[n[z]]) }
  A$valeur[n]
}

# Le boosting de la séance 6.3 : cent arbres de profondeur 3, pas de 0,1. Il rend une fonction : la boîte.
boosting <- function(X, t, B = 100, prof = 3, pas = 0.1, feuille = 20) {
  F <- rep(mean(t), length(t)); un <- rep(1, length(t)); arbres <- list()
  for (b in seq_len(B)) { arbres[[b]] <- arbre(X, t - F, un, prof, feuille); F <- F + pas * suivre(arbres[[b]], X) }
  function(P) mean(t) + pas * Reduce(`+`, lapply(arbres, suivre, P))
}

# Le réseau de la séance 6.2 : une couche tanh, pénalité, Adam. Il rend une fonction : la boîte.
reseau <- function(X, t, h = 8, lambda = 10, graine = 6201, tours = 300, pas = 0.02) {
  n <- nrow(X); d <- ncol(X); m <- colMeans(X); e <- sqrt(colMeans((X - rep(m, each = n))^2)); mt <- mean(t); et <- sqrt(mean((t - mt)^2))
  reduire <- function(A) (A - rep(m, each = nrow(A))) / rep(e, each = nrow(A)); R <- reduire(X); s <- (t - mt) / et; z <- 0.3 * normales(graine, (d + 1) * h)
  p <- list(W = matrix(z[1:(d * h)], d), a = matrix(0, 1, h), v = matrix(z[d * h + 1:h], h), b = 0); u <- r <- lapply(p, function(w) 0 * w)
  for (k in seq_len(tours)) {
    H <- tanh(R %*% p$W + rep(p$a, each = n)); q <- 2 * (H %*% p$v + p$b - s) / n; g <- (1 - H^2) * (q %*% base::t(p$v))
    G <- list(W = crossprod(R, g), a = matrix(colSums(g), 1), v = crossprod(H, q), b = sum(q))
    for (w in names(p)) { c <- G[[w]] + 2 * lambda / n * p[[w]]; u[[w]] <- 0.9 * u[[w]] + 0.1 * c; r[[w]] <- 0.999 * r[[w]] + 0.001 * c^2; p[[w]] <- p[[w]] - pas * (u[[w]] / (1 - 0.9^k)) / (sqrt(r[[w]] / (1 - 0.999^k)) + 1e-8) }
  }
  function(P) mt + et * as.vector(tanh(reduire(P) %*% p$W + rep(p$a, each = nrow(P))) %*% p$v + p$b)
}
trois <- function(X, t) { r <- lapply(6201:6203, function(g) reseau(X, t, graine = g)); function(P) (r[[1]](P) + r[[2]](P) + r[[3]](P)) / 3 }

# Six « joueurs » : la région compte pour un seul, car ses trois colonnes vont ensemble.
JOUEURS <- list("études" = 1, "expérience" = 2, "noir" = 3, "ville" = 4, "temps partiel" = 5, "région" = 6:8)

# Importance par permutation : on mélange une variable entre les hommes, et l'on regarde combien l'erreur monte (moyenne de cinq mélanges).
importance <- function(boite, X, t, joueurs = JOUEURS, graine = 6400, K = 5) {
  base <- rmse(t - boite(X)); n <- length(t); u <- matrix(uniformes(graine, K * length(joueurs) * n), n)
  hausse <- sapply(seq_along(joueurs), function(j) mean(sapply(1:K, function(k) {
    c <- joueurs[[j]]; Z <- X; Z[, c] <- X[order(u[, K * (j - 1) + k]), c]; rmse(t - boite(Z))
  })) - base)
  list(base = base, hausse = setNames(hausse, names(joueurs)))
}

# Effet partiel : on donne la même valeur à tous les hommes, et l'on fait la moyenne des prévisions.
partiel <- function(boite, X, j, valeurs) sapply(valeurs, function(v) { Z <- X; Z[, j] <- v; boite(Z) })

# Valeurs de Shapley exactes. Une coalition = les variables connues de l'homme x ; les autres viennent des hommes de référence R.
shapley <- function(boite, x, R, joueurs = JOUEURS) {
  p <- length(joueurs); m <- nrow(R); s <- 0:(2^p - 1); dedans <- sapply(1:p, function(j) s %/% 2^(j - 1) %% 2 == 1); Z <- R[rep(1:m, 2^p), ]
  for (j in 1:p) { i <- rep(dedans[, j], each = m); for (c in joueurs[[j]]) Z[i, c] <- x[c] }
  v <- colMeans(matrix(boite(Z), m)); k <- rowSums(dedans)
  phi <- sapply(1:p, function(j) { i <- which(!dedans[, j]); sum(factorial(k[i]) * factorial(p - k[i] - 1) / factorial(p) * (v[i + 2^(j - 1)] - v[i])) })
  list(reference = v[1], phi = setNames(phi, names(joueurs)), prevision = v[2^p])
}

# Deux boîtes, apprises une seule fois. Trois hommes types : études, expérience, noir, ville, temps partiel, midwest, sud, ouest.
memoire <- new.env()
boites <- function() {
  if (is.null(memoire$b)) memoire$b <- list("boosting" = boosting(X[AJU, ], y[AJU]), "réseau" = trois(X[AJU, ], y[AJU]))
  memoire$b
}
HOMMES <- list("l'ingénieur" = c(18, 20, 0, 1, 0, 0, 0, 0), "le débutant" = c(12, 1, 0, 1, 1, 0, 1, 0), "l'ancien" = c(8, 40, 0, 0, 0, 0, 1, 0))
liste <- function(v, k = 1) paste(names(v), f(v, k), collapse = " ; ")

partie1 <- function() {
  t <- c(3, 4, 8, 9); e <- function(s) mean((t - ifelse(s <= 12, 3.5, 8.5))^2); a <- e(c(8, 8, 16, 16)); b <- e(c(16, 8, 16, 8))
  dire("permutation : erreur ", f(a), ", puis ", f(b), " après le mélange ; importance ", f(b - a))
  g <- function(s, x) 4 + 0.14 * s + 0.06 * x - 0.001 * s * x; d <- g(c(8, 16), 10) - g(c(8, 16), 0)
  dire("effet partiel, de 0 à 10 ans d'expérience : 8 ans d'études ", f(d[1]), " ; 16 ans ", f(d[2]), " ; moyenne ", f(mean(d)))
  a <- ((600 - 500) + (700 - 540)) / 2; b <- ((540 - 500) + (700 - 600)) / 2
  dire("Shapley : études ", f(a, 0), ", ville ", f(b, 0), ", somme ", f(a + b, 0), " = 700 - 500")
}

partie2 <- function() for (n in names(boites())) {
  r <- importance(boites()[[n]], X[VAL, ], y[VAL])
  dire(n, " : RMSE ", f(r$base, 4), " ; hausse (x 1000) : ", liste(1000 * r$hausse))
}

partie3 <- function() for (n in names(boites())) {
  b <- boites()[[n]]
  for (e in list(list(2, "expérience", c(0, 5, 10, 20, 30, 40)), list(1, "études", c(8, 10, 12, 14, 16, 18)))) dire(n, ", ", e[[2]], " ", paste(e[[3]], collapse = ", "), " : salaire ", paste(f(exp(colMeans(partiel(b, X[VAL, ], e[[1]], e[[3]]))), 0), collapse = ", "))
  d <- partiel(b, X[VAL, ], 1, c(12, 16)); d <- sort(100 * (d[, 2] - d[, 1]) / 4)
  dire(n, ", une année d'études de plus (12 à 16), homme par homme : moyenne ", f(mean(d), 1), " % ; un homme sur dix sous ", f(d[400], 1), ", un sur dix au-dessus de ", f(d[3600], 1))
}

partie4 <- function() for (h in names(HOMMES)) for (n in names(boites())) {
  r <- shapley(boites()[[n]], HOMMES[[h]], X[AJU[1:500], ])
  dire(h, ", ", n, " : référence ", f(exp(r$reference), 0), ", prévision ", f(exp(r$prevision), 0), " ; ", liste(100 * r$phi), " ; somme ", f(100 * sum(r$phi), 1))
}

partie5 <- function() {
  S <- lapply(boites(), function(b) t(sapply(VAL[1:100], function(i) shapley(b, X[i, ], X[AJU[1:100], ])$phi)))
  for (n in names(S)) dire(n, " : taille moyenne (x 100) : ", liste(100 * colMeans(abs(S[[n]]))))
  dire("accord des deux boîtes, homme par homme (corrélation) : ", liste(sapply(names(JOUEURS), function(j) cor(S[[1]][, j], S[[2]][, j])), 2))
}

# Un piège : ajouter l'âge, qui vaut exactement études + expérience + 6.
partie6 <- function() {
  A <- cbind(X, X[, 1] + X[, 2] + 6); b <- boosting(A[AJU, ], y[AJU]); r <- importance(b, A[VAL, ], y[VAL], c(JOUEURS, list("âge" = 9)))
  dire("avec l'âge : RMSE ", f(r$base, 4), " ; hausse (x 1000) : ", liste(1000 * r$hausse))
  dire("mélangés ensemble : ", liste(1000 * importance(b, A[VAL, ], y[VAL], list("études" = 1, "expérience et âge ensemble" = c(2, 9)))$hausse))
}

# Un autre piège, simulé : la famille agit sur les études et sur le salaire ; les études n'ont AUCUN effet.
partie7 <- function() {
  n <- 8000; F <- floor(10 * uniformes(6470, n)); V <- floor(2 * uniformes(6471, n)); s <- round(8 + 0.8 * F + 1.5 * normales(6472, n))
  t <- 5 + 0.08 * F + 0.1 * V + 0.4 * normales(6473, n); Z <- cbind(s, V, F); a <- 1:4000; c <- 4001:8000
  for (k in 2:3) {
    W <- Z[, 1:k]; b <- boosting(W[a, ], t[a]); r <- importance(b, W[c, ], t[c], setNames(as.list(1:k), c("études", "ville", "famille")[1:k]), 6480); d <- colMeans(partiel(b, W[c, ], 1, c(10, 14)))
    dire(c("sans la famille", "avec la famille")[k - 1], " : RMSE ", f(r$base, 3), " ; hausse (x 1000) : ", liste(1000 * r$hausse), " ; « une année d'études » : ", f(100 * (d[2] - d[1]) / 4, 1), " %")
  }
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
