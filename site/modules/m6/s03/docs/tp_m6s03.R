# ============================================================================================
#  Module 6, séance 6.3 — Arbres, forêts ou réseaux ?
#  Un arbre de régression, une forêt et un boosting écrits à la main, face à la régression et au réseau de la séance 6.2
#  Partie 1 : nombres inventés ; 2 à 5 et 7 : données RÉELLES (Current Population Survey, États-Unis, mars 1988) ; 6 : SIMULATION
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m6s03.R        toutes les parties (quelques minutes) ;   Rscript tp_m6s03.R 3    une seule partie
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

# Les données de la séance 6.2, avec le même partage : 16 000 hommes pour ajuster, 4 000 pour choisir, 8 155 pour le test.
D <- read.csv("cps1988.csv", stringsAsFactors = FALSE); y <- log(D$wage)
X <- cbind(D$education, D$experience, D$ethnicity == "afam", D$smsa == "yes", D$parttime == "yes", D$region == "midwest", D$region == "south", D$region == "west") + 0
NOMS <- c("études", "expérience", "noir", "ville", "temps partiel", "midwest", "sud", "ouest")
HASARD <- order(uniformes(6200, length(y))); APP <- HASARD[1:20000]; TEST <- HASARD[20001:28155]; AJU <- APP[1:16000]; VAL <- APP[16001:20000]
rmse <- function(e) sqrt(mean(e^2))

# Un arbre : à chaque niveau, chaque groupe cherche la question « variable <= seuil ? » qui réduit le plus la somme des carrés.
# X : entiers ; w : poids ; prof : profondeur ; feuille : effectif minimal ; u, m : variables permises, tirées au hasard (forêt).
arbre <- function(X, t, w, prof, feuille, u = NULL, m = NULL) {
  bas <- apply(X, 2, min); Q <- X - rep(bas, each = nrow(X)); taille <- apply(Q, 2, max) + 1
  variable <- seuil <- valeur <- numeric(2^(prof + 1)); noeud <- rep(1, length(t)); wt <- w * t; som <- cbind(w, wt)
  for (d in 0:prof) {
    a <- 2^d; i <- which(noeud >= a); k <- noeud[i] - a + 1; N <- S <- numeric(a); r <- rowsum(som[i, , drop = FALSE], k); g <- as.integer(rownames(r)); N[g] <- r[, 1]; S[g] <- r[, 2]
    valeur[a:(2 * a - 1)] <- ifelse(N > 0, S / pmax(N, 1), 0); if (d == prof) break
    meilleur <- rep(1e-9, a); v <- c <- numeric(a); permis <- matrix(TRUE, a, ncol(X))
    if (!is.null(u)) { z <- u[a:(2 * a - 1), , drop = FALSE]; o <- order(as.vector(row(z)), as.vector(z)); permis[o] <- rep(seq_len(ncol(X)), a) <= m }
    for (j in seq_len(ncol(X))) {
      if (taille[j] < 2) next
      cle <- (Q[i, j]) * a + k; r <- rowsum(som[i, , drop = FALSE], cle); g <- as.integer(rownames(r)); nl <- sl <- matrix(0, a, taille[j]); nl[g] <- r[, 1]; sl[g] <- r[, 2]
      for (b in seq_len(taille[j])[-1]) { nl[, b] <- nl[, b] + nl[, b - 1]; sl[, b] <- sl[, b] + sl[, b - 1] }
      nl <- nl[, -taille[j], drop = FALSE]; sl <- sl[, -taille[j], drop = FALSE]; nr <- N - nl; sr <- S - sl
      gain <- ifelse(nl >= feuille & nr >= feuille, sl^2 / pmax(nl, 1) + sr^2 / pmax(nr, 1) - S^2 / pmax(N, 1), -1)
      e <- gain[cbind(1:a, max.col(gain, "first"))]; q <- permis[, j] & e > meilleur + 1e-9; pos <- max.col(gain >= e - 1e-9, "first")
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

# La forêt : B arbres, chacun sur un tirage avec remise ; à chaque question, m variables tirées au hasard. On fait la moyenne.
# Un seul long tirage, coupé en B tranches : des graines voisines donneraient des arbres trop semblables.
tranches <- function(graine, B, k) matrix(uniformes(graine, B * k), k)
foret <- function(X, t, P, B = 100, prof = 10, feuille = 20, m = 3, graine = 6300, etapes = B) {
  n <- length(t); p <- ncol(X); s <- 0; sortie <- list(); U <- tranches(graine, B, n + 2^prof * p)
  for (b in seq_len(B)) {
    u <- U[, b]; w <- tabulate(floor(n * u[1:n]) + 1, n)
    s <- s + suivre(arbre(X, t, w, prof, feuille, matrix(u[-(1:n)], 2^prof, byrow = TRUE), m), P); if (b %in% etapes) sortie[[as.character(b)]] <- s / b
  }
  if (length(etapes) == 1) sortie[[1]] else sortie
}
# Le boosting : de petits arbres, l'un après l'autre ; chacun apprend ce qui reste d'erreur, et l'on n'en ajoute qu'une part.
boosting <- function(X, t, P, B, prof = 3, pas = 0.1, feuille = 20, etapes = B) {
  F <- rep(mean(t), length(t)); G <- rep(mean(t), nrow(P)); un <- rep(1, length(t)); sortie <- list()
  for (b in seq_len(B)) { A <- arbre(X, t - F, un, prof, feuille); F <- F + pas * suivre(A, X); G <- G + pas * suivre(A, P); if (b %in% etapes) sortie[[as.character(b)]] <- G }
  if (length(etapes) == 1) sortie[[1]] else sortie
}

# Le réseau de la séance 6.2 : une couche tanh, pénalité, Adam. La régression enrichie : 17 coefficients.
reseau <- function(X, t, P, h, lambda, graine, tours = 300, pas = 0.02) {
  n <- nrow(X); d <- ncol(X); m <- colMeans(X); e <- sqrt(colMeans((X - rep(m, each = n))^2)); mt <- mean(t); et <- sqrt(mean((t - mt)^2))
  reduire <- function(A) (A - rep(m, each = nrow(A))) / rep(e, each = nrow(A)); R <- reduire(X); s <- (t - mt) / et; z <- 0.3 * normales(graine, (d + 1) * h)
  p <- list(W = matrix(z[1:(d * h)], d), a = matrix(0, 1, h), v = matrix(z[d * h + 1:h], h), b = 0); u <- r <- lapply(p, function(w) 0 * w)
  for (k in seq_len(tours)) {
    H <- tanh(R %*% p$W + rep(p$a, each = n)); q <- 2 * (H %*% p$v + p$b - s) / n; g <- (1 - H^2) * (q %*% base::t(p$v))
    G <- list(W = crossprod(R, g), a = matrix(colSums(g), 1), v = crossprod(H, q), b = sum(q))
    for (w in names(p)) { c <- G[[w]] + 2 * lambda / n * p[[w]]; u[[w]] <- 0.9 * u[[w]] + 0.1 * c; r[[w]] <- 0.999 * r[[w]] + 0.001 * c^2; p[[w]] <- p[[w]] - pas * (u[[w]] / (1 - 0.9^k)) / (sqrt(r[[w]] / (1 - 0.999^k)) + 1e-8) }
  }
  mt + et * as.vector(tanh(reduire(P) %*% p$W + rep(p$a, each = nrow(P))) %*% p$v + p$b)
}
trois <- function(X, t, P) Reduce(`+`, lapply(6201:6203, function(g) reseau(X, t, P, 8, 10, g))) / 3
colonnes <- function(X) { s <- X[, 1]; x <- X[, 2] / 40; p <- X[, 5]; cbind(1, s, x, x^2, x^3, x^4, X[, 3:8], s^2, s * x, p * s, p * x, p * x^2) }
regression <- function(X, t, P, c = colonnes) { A <- c(X); as.vector(c(P) %*% solve(crossprod(A), crossprod(A, t))) }

# Les cinq modèles, avec des réglages fixés avant d'ouvrir le test (validation, et usages : 3 variables). Ce test a déjà servi à la séance 6.2.
modeles <- function(i, P) list(regression = regression(X[i, ], y[i], P), reseau = trois(X[i, ], y[i], P), arbre = suivre(arbre(X[i, ], y[i], rep(1, length(i)), 10, 50), P), foret = foret(X[i, ], y[i], P), boosting = boosting(X[i, ], y[i], P, 100))

# Simulation : deux mondes, l'un lisse, l'autre fait de paliers ; avec ou sans vingt variables inutiles. 1 000 observations ; cinq essais.
MONDES <- list(lisse = function(x) 2 * x[, 1] + sin(2 * pi * x[, 2]) + 2 * x[, 1] * x[, 3], paliers = function(x) (x[, 1] > 0.37) + 2 * (x[, 2] > 0.62 & x[, 3] > 0.5) - (x[, 2] < 0.2))
essai <- function(monde, inutiles, graine) {
  d <- 3 + inutiles; K <- matrix(floor(64 * uniformes(graine, 4000 * d)), 4000, byrow = TRUE); v <- monde(K / 64); t <- v + 0.5 * normales(graine + 500, 4000); i <- 1:1000; c <- 1001:2000; e <- 2001:4000
  choisir <- function(L) L[[which.min(sapply(L, function(p) rmse(p[1:1000] - t[c])))]][1001:3000]; P <- K[c(c, e), ]
  c(regression = rmse(regression(K[i, ], t[i], K[e, ], function(A) cbind(1, A)) - v[e]), reseau = rmse(choisir(lapply(c(1, 10), function(l) reseau(K[i, ], t[i], P, 16, l, graine + 900, 600))) - v[e]),
    foret = rmse(foret(K[i, ], t[i], K[e, ], 50, 8, 5, max(1, d %/% 3), graine + 700) - v[e]), boosting = rmse(choisir(boosting(K[i, ], t[i], P, 200, feuille = 10, etapes = c(25, 50, 100, 200))) - v[e]))
}
partie1 <- function() {
  s <- c(8, 10, 12, 12, 16, 16); t <- c(3, 4, 5, 4, 8, 9); sc <- function(v) sum((v - mean(v))^2)
  dire("six personnes, moyenne ", f(mean(t)), ", somme des carrés ", f(sc(t))); for (c in c(8, 10, 12)) dire("études <= ", c, " : moyennes ", f(mean(t[s <= c])), " et ", f(mean(t[s > c])), " ; somme des carrés ", f(sc(t[s <= c]) + sc(t[s > c])))
  dire("boosting, pas 0.5 : la prévision pour 16 ans passe de ", f(mean(t)), " à ", f(mean(t) + 0.5 * (mean(t[s > 12]) - mean(t)))); v <- function(r, B) r * 4 + (1 - r) * 4 / B
  dire("moyenne de 100 arbres de variance 4 : corrélation 0.6 -> ", f(v(0.6, 100)), " ; corrélation 0.2 -> ", f(v(0.2, 100)), " ; corrélation 0 -> ", f(v(0, 100)))
}

partie2 <- function() {
  A <- arbre(X[AJU, ], y[AJU], rep(1, 16000), 2, 50)
  for (n in 1:3) dire(c("question 1", "   si oui", "   si non")[n], " : ", NOMS[A$variable[n]], " <= ", A$seuil[n], " ?"); dire("quatre groupes, salaire typique : ", paste(f(exp(A$valeur[4:7]), 0), collapse = ", "))
  for (p in c(2, 4, 6, 8, 10, 12)) dire("profondeur ", p, " : RMSE d'ajustement ", paste(f(sapply(c(5, 50), function(k) rmse(y[AJU] - suivre(arbre(X[AJU, ], y[AJU], rep(1, 16000), p, k), X[AJU, ]))), 4), collapse = " et "), " ; de validation ", paste(f(sapply(c(5, 50), function(k) rmse(y[VAL] - suivre(arbre(X[AJU, ], y[AJU], rep(1, 16000), p, k), X[VAL, ]))), 4), collapse = " et "), " (5, puis 50 hommes par feuille)")
}

partie3 <- function() for (m in c(8, 3)) {
  r <- foret(X[AJU, ], y[AJU], X[VAL, ], m = m, etapes = c(1, 10, 30, 100))
  dire(m, " variables par question : ", paste0(names(r), " arbre", ifelse(names(r) == "1", "", "s"), " ", f(sapply(r, function(p) rmse(y[VAL] - p)), 4), collapse = " ; "))
}

partie4 <- function() for (p in c(1, 3, 5)) {
  r <- boosting(X[AJU, ], y[AJU], X[VAL, ], 400, prof = p, etapes = c(25, 50, 100, 200, 400))
  dire("arbres de profondeur ", p, " : ", paste0(names(r), " arbres ", f(sapply(r, function(p) rmse(y[VAL] - p)), 4), collapse = " ; "))
}

partie5 <- function() {
  M <- modeles(APP, X[TEST, ]); M$moyenne <- (M$regression + M$reseau + M$boosting) / 3; e <- lapply(M, function(p) y[TEST] - p)
  for (n in names(e)) { d <- e[[n]]^2 - e$regression^2; dire(n, " : RMSE ", f(rmse(e[[n]]), 4), if (n != "regression") paste0(" ; contre la régression, z = ", f(mean(d) / sqrt(mean((d - mean(d))^2) / length(d))))) }
  dire("corrélation des erreurs : réseau et boosting ", f(cor(e$reseau, e$boosting), 3), " ; régression et forêt ", f(cor(e$regression, e$foret), 3))
}

partie6 <- function() for (n in names(MONDES)) for (k in c(0, 20)) {
  r <- rowMeans(sapply(1:5, function(g) essai(MONDES[[n]], k, 6400 + g)))
  dire("monde ", n, ", ", k, " variables inutiles : ", paste(names(r), f(r), collapse = " ; "))
}

# Hors des données : on n'apprend que sur les hommes de 30 ans d'expérience au plus, et l'on prévoit les autres.
partie7 <- function() {
  i <- AJU[X[AJU, 2] <= 30]; j <- VAL[X[VAL, 2] > 30]; r <- modeles(i, X[j, ]); dire(length(i), " hommes pour apprendre (expérience <= 30), ", length(j), " à prévoir (> 30)")
  for (n in names(r)) dire(n, " : RMSE ", f(rmse(y[j] - r[[n]]), 4), " ; erreur moyenne ", f(mean(y[j] - r[[n]]), 3)); r <- modeles(AJU, X[j, ]); dire("les mêmes hommes, prévus par des modèles qui ont vu tous les âges : ", paste(names(r), f(sapply(r, function(p) rmse(y[j] - p)), 4), collapse = " ; "))
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
