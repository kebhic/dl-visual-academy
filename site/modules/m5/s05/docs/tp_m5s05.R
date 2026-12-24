# ============================================================================================
#  Module 5, séance 5.5 — Un réseau qui lit
#  L'attention, les positions, un petit Transformer écrit à la main : lit-il l'ordre des mots ?
#  Parties 1 et 2 : nombres inventés ; 3 et 4 : phrases SIMULÉES ; 5 à 7 : phrases RÉELLES codées (Banque d'Algérie), étiquettes d'une IA, sans contrôle humain
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m5s05.R        toutes les parties (une dizaine de minutes) ;   Rscript tp_m5s05.R 3    une seule partie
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

# Un lot de phrases : tous les mots bout à bout, avec leur position et le numéro de leur phrase.
lot <- function(S) {
  n <- lengths(S); fin <- cumsum(n)
  list(mot = unlist(S), pos = sequence(n), phr = rep(seq_along(S), n), n = n, lignes = lapply(seq_along(S), function(i) (fin[i] - n[i] + 1):fin[i]))
}

# Les paramètres du réseau : V mots, L positions, vecteurs de taille d, trois classes. Au départ : petits nombres au hasard.
reseau <- function(V, L, d, graine) {
  t <- list(E = c(V, d), P = c(L, d), Wq = c(d, d), Wk = c(d, d), Wv = c(d, d), W1 = c(d, 2 * d), W2 = c(2 * d, d))
  n <- sapply(t, prod); z <- 0.1 * normales(graine, sum(n)); fin <- cumsum(n)
  p <- lapply(seq_along(t), function(k) matrix(z[(fin[k] - n[k] + 1):fin[k]], t[[k]][1], byrow = TRUE)); names(p) <- names(t)
  c(p, list(b1 = matrix(0, 1, 2 * d), Wh = matrix(0, d, 3), bh = matrix(0, 1, 3)))
}

# De la phrase aux probabilités : vecteur du mot + position ; attention ; petite couche ReLU ; moyenne ; softmax.
plus <- function(M, b) M + rep(b, each = nrow(M))
softmax <- function(s) { s <- exp(s - apply(s, 1, max)); s / rowSums(s) }
avant <- function(p, X) {
  Z <- p$E[X$mot, ] + p$P[X$pos, ]; Q <- Z %*% p$Wq; K <- Z %*% p$Wk; U <- Z %*% p$Wv; H <- Z; A <- list()
  for (k in seq_along(X$lignes)) {
    i <- X$lignes[[k]]
    A[[k]] <- softmax(tcrossprod(Q[i, , drop = FALSE], K[i, , drop = FALSE]) / sqrt(ncol(Z)))
    H[i, ] <- Z[i, , drop = FALSE] + A[[k]] %*% U[i, , drop = FALSE]
  }
  R <- pmax(plus(H %*% p$W1, p$b1), 0)
  G <- rowsum(H + R %*% p$W2, X$phr) / X$n
  list(Z = Z, Q = Q, K = K, U = U, A = A, H = H, R = R, G = G, prob = softmax(plus(G %*% p$Wh, p$bh)))
}

# La rétropropagation : les mêmes étapes, de la fin vers le début. Perte : entropie croisée + lambda / (2n) x somme des carrés.
gradient <- function(p, X, Y, lambda) {
  a <- avant(p, X); n <- length(X$n); r <- sqrt(ncol(a$Z)); g <- list()
  e <- (a$prob - Y) / n; g$Wh <- crossprod(a$G, e); g$bh <- matrix(colSums(e), 1)
  D <- (tcrossprod(e, p$Wh) / X$n)[X$phr, ]; g$W2 <- crossprod(a$R, D)
  T <- tcrossprod(D, p$W2) * (a$R > 0); g$W1 <- crossprod(a$H, T); g$b1 <- matrix(colSums(T), 1)
  D <- D + tcrossprod(T, p$W1); dQ <- dK <- dU <- 0 * D
  for (k in seq_along(a$A)) {
    i <- X$lignes[[k]]; A <- a$A[[k]]; d <- D[i, , drop = FALSE]; dU[i, ] <- crossprod(A, d)
    dA <- tcrossprod(d, a$U[i, , drop = FALSE]); s <- A * (dA - rowSums(A * dA)) / r
    dQ[i, ] <- s %*% a$K[i, , drop = FALSE]; dK[i, ] <- crossprod(s, a$Q[i, , drop = FALSE])
  }
  g$Wq <- crossprod(a$Z, dQ); g$Wk <- crossprod(a$Z, dK); g$Wv <- crossprod(a$Z, dU)
  D <- D + tcrossprod(dQ, p$Wq) + tcrossprod(dK, p$Wk) + tcrossprod(dU, p$Wv)
  g$E <- 0 * p$E; s <- rowsum(D, X$mot); g$E[as.integer(rownames(s)), ] <- s
  g$P <- 0 * p$P; s <- rowsum(D, X$pos); g$P[as.integer(rownames(s)), ] <- s
  sapply(names(p), function(w) g[[w]] + lambda / n * p[[w]], simplify = FALSE)
}

# L'algorithme Adam, avec toutes les phrases à chaque tour.
adam <- function(p, X, Y, lambda, tours, pas) {
  m <- v <- lapply(p, function(w) 0 * w)
  for (t in seq_len(tours)) {
    g <- gradient(p, X, Y, lambda)
    for (w in names(p)) {
      m[[w]] <- 0.9 * m[[w]] + 0.1 * g[[w]]; v[[w]] <- 0.999 * v[[w]] + 0.001 * g[[w]]^2
      p[[w]] <- p[[w]] - pas * (m[[w]] / (1 - 0.9^t)) / (sqrt(v[[w]] / (1 - 0.999^t)) + 1e-8)
    }
  }
  p
}
classe <- function(prob) max.col(prob, ties.method = "first")
un <- function(y) outer(y, 1:3, "==") + 0

# Phrases simulées : [M1] lien [M2]. « puis » : c'est M2 qui compte ; « après » : c'est M1. Entre eux, zéro à deux mots neutres.
MS <- c("hausse", "baisse", "puis", "après", "le", "prix", "on", "note", "une", "de", "cette", "année")
simuler <- function(graine, n) {
  u <- uniformes(graine, 60 * n); k <- 0; tirer <- function(m) { k <<- k + 1; floor(m * u[k]) }
  neutres <- function() { r <- tirer(3); vapply(seq_len(r), function(i) 5 + tirer(8), 0) }
  S <- list(); y <- numeric(n)
  for (i in seq_len(n)) {
    a <- tirer(2); l <- tirer(2)
    s <- neutres(); s <- c(s, 1 + a, neutres()); s <- c(s, 3 + l, neutres()); S[[i]] <- c(s, 2 - a, neutres())
    y[i] <- if (l == 0) 2 - a else 1 + a
  }
  list(X = lot(S), y = y, S = S)
}
MEMO <- new.env()
lecteur <- function(n, graine) {
  w <- paste0("sim", n, "_", graine)
  if (is.null(MEMO[[w]])) { s <- simuler(5598, n); MEMO[[w]] <- adam(reseau(12, 14, 16, graine), s$X, un(s$y), 0.1, 300, 0.02) }
  MEMO[[w]]
}

# Les phrases réelles, codées : « _ » mot masqué, « # » nombre ; premier jeton : sens de deux pourcentages comparés (+, -, =).
CL <- c("hausse", "baisse", "autre")
P <- read.csv("phrases_codees.csv", encoding = "UTF-8", stringsAsFactors = FALSE)
J <- strsplit(P$suite, " "); VOC <- sort(unique(unlist(J)), method = "radix"); S <- lapply(J, match, VOC)
TEST <- match(1:100, P$numero); APP <- match(101:300, P$numero); LIBRES <- which(P$numero == 0)
Y <- match(P$etiquette, CL); M <- match(P$maitre, CL); GRAINES <- 5501:5503; PART <- (0:199) %% 5

# Trois réseaux par recette. « seul » : 200 étiquettes. « maître » : les réponses du dictionnaire sur 1 316 phrases. « affiné » : le maître, puis les étiquettes.
appris <- function(recette, g, i = APP) {
  w <- paste(c(recette, g, i), collapse = " ")
  if (is.null(MEMO[[w]])) MEMO[[w]] <- switch(recette,
    seul = adam(reseau(length(VOC), 46, 32, g), lot(S[i]), un(Y[i]), 0.5, 120, 0.01),
    maitre = adam(reseau(length(VOC), 46, 32, g), lot(S[LIBRES]), un(M[LIBRES]), 0.5, 40, 0.01),
    affine = adam(appris("maitre", g, LIBRES), lot(S[i]), un(Y[i]), 0.5, 40, 0.003))
  MEMO[[w]]
}
# Mélanger les mots d'une phrase, sauf le premier jeton : si les réponses ne changent pas, l'ordre ne sert pas.
melanger <- function(S, graine) { u <- uniformes(graine, 46 * length(S)); lapply(seq_along(S), function(k) { s <- S[[k]]; r <- s[-1]; c(s[1], r[order(u[(k - 1) * 46 + seq_along(r)])]) }) }
croisee <- function(recette, g, melange = FALSE) {
  z <- matrix(0, 200, 3)
  for (j in 0:4) { v <- PART == j; s <- S[APP[v]]; z[v, ] <- avant(appris(recette, g, APP[!v]), lot(if (melange) melanger(s, 5520 + j) else s))$prob }
  z
}
# Réponses de la moyenne des trois réseaux ; intervalle de Wilson à 95 %.
reponses <- function(recette, X) classe(Reduce(`+`, lapply(GRAINES, function(g) avant(appris(recette, g, if (recette == "maitre") LIBRES else APP), X)$prob)))
wilson <- function(k, n, z = 1.959964) { p <- k / n; (p + z^2 / (2 * n) + c(-1, 1) * z * sqrt(p * (1 - p) / n + z^2 / (4 * n^2))) / (1 + z^2 / n) }

partie1 <- function() {
  X <- rbind(c(2, 0), c(1, 1), c(0, 2)); mots <- c("hausse", "après", "baisse"); A <- softmax(tcrossprod(X) / sqrt(2))
  dire("scores de « hausse » : ", paste(f((X %*% X[1, ])[, 1] / sqrt(2), 3), collapse = ", "))
  for (i in 1:3) dire("attention de « ", mots[i], " » : ", paste(mots, f(A[i, ], 3), collapse = ", "), " ; nouveau vecteur (", paste(f((A %*% X)[i, ], 3), collapse = " ; "), ")")
  dire("sans positions, moyenne de la phrase : (", paste(f(colMeans(A %*% X), 3), collapse = " ; "), ") ; dans l'ordre inverse : (", paste(f(colMeans(softmax(tcrossprod(X[3:1, ]) / sqrt(2)) %*% X[3:1, ]), 3), collapse = " ; "), ")")
  PO <- rbind(c(0, 0), c(0, 1), c(0, 2)); for (o in list(1:3, 3:1)) { Z <- X[o, ] + PO; dire("avec positions, « ", paste(mots[o], collapse = " "), " » : (", paste(f(colMeans(softmax(tcrossprod(Z) / sqrt(2)) %*% Z), 3), collapse = " ; "), ")") }
}

# Contrôle du gradient : on bouge chaque paramètre d'un tout petit nombre, et l'on regarde la perte.
partie2 <- function() {
  X <- lot(list(c(1, 2, 3), c(4, 2, 1, 5), c(3, 3))); Y3 <- diag(3); p <- reseau(5, 4, 4, 5500); p$Wh <- matrix(normales(5505, 12), 4, byrow = TRUE)
  perte <- function(p) -sum(Y3 * log(avant(p, X)$prob)) / 3 + 0.3 / 6 * sum(sapply(p, function(w) sum(w^2)))
  g <- gradient(p, X, Y3, 0.3); e <- 0
  for (w in names(p)) for (i in seq_along(p[[w]])) { a <- b <- p; a[[w]][i] <- a[[w]][i] + 1e-5; b[[w]][i] <- b[[w]][i] - 1e-5; e <- max(e, abs((perte(a) - perte(b)) / 2e-5 - g[[w]][i])) }
  dire("gradient : ", sum(lengths(p)), " paramètres ; écart maximal avec le calcul numérique inférieur à un millionième : ", if (e < 1e-6) "oui" else "non")
  q <- p; q$P <- 0 * q$P; for (z in list(list("sans positions", q), list("avec positions", p))) dire(z[[1]], " : probabilité de « hausse », ordre 4-2-1-5 : ", f(avant(z[[2]], lot(list(c(4, 2, 1, 5))))$prob[1], 4), " ; ordre 5-1-2-4 : ", f(avant(z[[2]], lot(list(c(5, 1, 2, 4))))$prob[1], 4))
  dire("réseau des phrases simulées : ", sum(lengths(reseau(12, 14, 16, 1))), " paramètres ; réseau des phrases réelles : ", sum(lengths(reseau(length(VOC), 46, 32, 1))))
}

partie3 <- function() {
  t <- simuler(5599, 500); s <- simuler(5598, 400); for (k in 1:3) dire("phrase simulée : ", paste(MS[s$S[[k]]], collapse = " "), " -> ", CL[s$y[k]])
  dire("test : ", sum(t$y == 1), " hausses, ", sum(t$y == 2), " baisses")
  for (n in c(100, 200, 800)) {
    s <- simuler(5598, n); r <- sapply(5511:5513, function(g) { p <- lecteur(n, g); c(mean(classe(avant(p, s$X)$prob) == s$y), mean(classe(avant(p, t$X)$prob) == t$y)) })
    dire(n, " phrases : apprentissage ", paste(f(100 * r[1, ], 0), collapse = ", "), " % ; test ", paste(f(100 * r[2, ], 0), collapse = ", "), " %")
  }
  u <- uniformes(5598, 40000); m <- lapply(seq_along(t$S), function(k) t$S[[k]][order(u[(k - 1) * 14 + seq_along(t$S[[k]])])]); dire("800 phrases, mots du test mélangés : ", paste(f(100 * sapply(5511:5513, function(g) mean(classe(avant(lecteur(800, g), lot(m))$prob) == t$y)), 0), collapse = ", "), " %")
}

partie4 <- function() {
  p <- lecteur(800, 5512)
  for (s in list(c(9, 1, 3, 9, 2), c(9, 1, 4, 9, 2), c(9, 2, 3, 9, 1), c(9, 2, 4, 9, 1), c(1, 3, 2))) {
    a <- avant(p, lot(list(s))); dire("« ", paste(MS[s], collapse = " "), " » : hausse ", f(a$prob[1], 3), ", baisse ", f(a$prob[2], 3))
    for (i in which(s < 5)) dire("   ", MS[s[i]], " regarde : ", paste(MS[s], f(a$A[[1]][i, ]), collapse = ", "))
  }
}

partie5 <- function() {
  dire(length(S), " phrases ; ", length(VOC), " jetons différents ; mots masqués : ", f(100 * mean(unlist(J) == "_"), 1), " % ; maître et étiquettes d'accord : ", f(100 * mean(M[APP] == Y[APP]), 1), " %")
  y <- Y[APP]; b <- function(z) f(100 * mean(classe(z) == y), 1)
  a <- lapply(GRAINES, function(g) avant(appris("maitre", g, LIBRES), lot(S[APP]))$prob); dire("maître seulement : ", paste(sapply(a, b), collapse = ", "), " ; moyenne des trois réseaux : ", b(Reduce(`+`, a)))
  for (r in list(list("seul", FALSE, "200 étiquettes seulement"), list("affine", FALSE, "maître, puis étiquettes"), list("affine", TRUE, "le même, mots mélangés"))) {
    a <- lapply(GRAINES, function(g) croisee(r[[1]], g, r[[2]])); dire(r[[3]], " : ", paste(sapply(a, b), collapse = ", "), " ; moyenne des trois réseaux : ", b(Reduce(`+`, a)))
  }
}

# Le test : les 100 phrases de la séance 5.4, avec la recette choisie par validation croisée.
partie6 <- function() {
  y <- Y[TEST]; X <- lot(S[TEST]); a <- match(read.csv("predictions_5_4.csv", stringsAsFactors = FALSE)$prediction, CL)
  R <- list("dictionnaire et chiffres (le maître)" = M[TEST], "réseau, 200 étiquettes seulement" = reponses("seul", X), "réseau, maître seulement" = reponses("maitre", X), "réseau, maître puis étiquettes" = reponses("affine", X), "le même, mots mélangés" = reponses("affine", lot(melanger(S[TEST], 5530))), "logit de la séance 5.4" = a)
  for (n in names(R)) { k <- sum(R[[n]] == y); w <- 100 * wilson(k, 100); dire(n, " : ", k, " sur 100 [", f(w[1], 0), " ; ", f(w[2], 0), "] ; retrouvées : ", paste(CL, sapply(1:3, function(c) sum(R[[n]] == c & y == c)), "sur", tabulate(y, 3), collapse = ", ")) }
  e <- R[[4]]; for (n in names(R)[c(2, 6)]) { u <- sum(e == y & R[[n]] != y); v <- sum(e != y & R[[n]] == y); dire("réseau choisi contre ", n, " : seul bon ", u, " fois contre ", v, " ; p = ", f(binom.test(u, u + v)$p.value, 3)) }
}

# L'élève et le maître : quand le réseau choisi contredit le dictionnaire, qui a raison ?
partie7 <- function() {
  z <- classe(Reduce(`+`, lapply(GRAINES, function(g) croisee("affine", g)))); m <- M[APP]; y <- Y[APP]; d <- z != m
  dire("validation croisée, 200 phrases : ", sum(d), " désaccords ; l'élève a raison ", sum(d & z == y), " fois, le maître ", sum(d & m == y), " fois, aucun ", sum(d & z != y & m != y), " fois")
  z <- reponses("affine", lot(S[TEST])); m <- M[TEST]; y <- Y[TEST]; d <- z != m
  dire("test, 100 phrases : ", sum(d), " désaccords ; l'élève a raison ", sum(d & z == y), " fois, le maître ", sum(d & m == y), " fois, aucun ", sum(d & z != y & m != y), " fois")
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
