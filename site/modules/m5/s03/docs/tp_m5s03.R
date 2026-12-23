# ============================================================================================
#  Module 5, séance 5.3 — Les mots et leurs voisins
#  Mesurer le sens d'un mot par les mots qui l'entourent : cooccurrences, information mutuelle, valeurs singulières, word2vec
#  Partie 1 : nombres inventés ; 2 à 7 : voisinages RÉELS dans les 23 rapports annuels de la Banque d'Algérie (2002 à 2024)
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m5s03.R        toutes les parties ;   Rscript tp_m5s03.R 4    une seule partie   (word2vec : environ une minute)
# ============================================================================================
invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
f <- function(v, k = 2) sprintf(paste0("%.", k, "f"), ifelse(abs(v) < 0.5 * 10^-k, 0, v))
dire <- function(...) cat(..., "\n", sep = "")

# Générateur de Park et Miller : x <- 16807 x mod (2^31 - 1) ; dix valeurs jetées. Uniformes, puis lois par inversion.
uniformes <- function(graine, n) {
  x <- graine; u <- numeric(n + 10)
  for (i in seq_len(n + 10)) { x <- (16807 * x) %% 2147483647; u[i] <- x / 2147483647 }
  u[-(1:10)]
}

# Information mutuelle ponctuelle (PMI) : ln du nombre de voisinages observés sur le nombre attendu au hasard. PPMI : ses valeurs positives.
pmi <- function(X) log(X * sum(X) / outer(rowSums(X), colSums(X)))
ppmi <- function(X) pmax(pmi(X), 0)

# Cosinus entre les lignes d'une matrice ; les k mots les plus proches d'un mot (à égalité, ordre alphabétique).
cosinus <- function(M) { M <- M / sqrt(rowSums(M^2)); M %*% t(M) }
proches <- function(S, w, k = 6) { s <- round(S[match(w, VOC), ], 9); s[match(w, VOC)] <- -9; order(-s, seq_along(s))[1:k] }
montre <- function(S, w, k = 6) { j <- proches(S, w, k); dire(w, " : ", paste0(VOC[j], " (", f(S[match(w, VOC), j]), ")", collapse = ", ")) }

# Les données réelles : X[i, j] = nombre de fois où les mots i et j sont à cinq positions ou moins ; matrice symétrique, diagonale nulle.
VOC <- read.csv("vocabulaire.csv", encoding = "UTF-8", stringsAsFactors = FALSE)$mot; P <- read.csv("cooccurrences.csv", encoding = "UTF-8", stringsAsFactors = FALSE)
n <- length(VOC); X <- matrix(0, n, n); X[cbind(match(P$mot1, VOC), match(P$mot2, VOC))] <- P$n; X <- X + t(X)

# Vecteurs courts par valeurs singulières : PPMI = U S V' ; on garde d colonnes de U, pondérées par la racine de S.
SVD <- svd(ppmi(X), nv = 0); vecteurs_svd <- function(d) SVD$u[, 1:d] * rep(sqrt(SVD$d[1:d]), each = n)

# word2vec (skip-gram, k exemples négatifs) : on maximise la somme de X ln s(M) + A ln s(-M), avec M = U C' et s(x) = 1 / (1 + e^-x).
#   A : voisinages attendus au hasard, k fois. Descente de gradient complète, pas adaptatif (Adam) décroissant : même résultat à chaque lancement.
sigmoide <- function(x) 1 / (1 + exp(-x))
word2vec <- function(d = 50, k = 5, T = 400) {
  A <- k * outer(rowSums(X), rowSums(X) / sum(X)); diag(A) <- 0; z <- 0.1 * qnorm(uniformes(5301, 2 * n * d)); W <- list(matrix(z[1:(n * d)], n, byrow = TRUE), matrix(z[n * d + 1:(n * d)], n, byrow = TRUE)); m <- v <- list(0, 0); L <- numeric(T)
  for (t in 1:T) {
    M <- W[[1]] %*% t(W[[2]]); G <- ((X + A) * sigmoide(M) - X) * n / sum(X); g <- list(G %*% W[[2]], t(G) %*% W[[1]]); if (t %in% c(1, 100, 200, T)) L[t] <- -sum(X * log(sigmoide(M)) + A * log(sigmoide(-M))) / sum(X)
    for (i in 1:2) { m[[i]] <- 0.9 * m[[i]] + 0.1 * g[[i]]; v[[i]] <- 0.999 * v[[i]] + 0.001 * g[[i]]^2; W[[i]] <- W[[i]] - 0.05 * (1 - t / (T + 1)) * m[[i]] / (1 - 0.9^t) / (sqrt(v[[i]] / (1 - 0.999^t)) + 1e-8) }
  }
  list(U = W[[1]], M = W[[1]] %*% t(W[[2]]), L = L, k = k)
}
MEMO <- new.env(); w2v <- function() { if (is.null(MEMO$w)) MEMO$w <- word2vec(); MEMO$w }

# Rang du mot b parmi les voisins du mot a (1 = le plus proche).
rang <- function(S, a, b) { s <- round(S[a, ], 9); s[a] <- -9; sum(s > s[b]) + 1 }

partie1 <- function() {
  A <- rbind(hausse = c(4, 2, 0), baisse = c(3, 3, 0), "crédit" = c(1, 1, 6)); B <- ppmi(A); dire("contextes : prix, forte, banque ; ", sum(A), " voisinages")
  for (i in 1:3) dire(rownames(A)[i], " : comptages ", paste(A[i, ], collapse = " "), " ; PMI ", paste(ifelse(A[i, ] > 0, f(pmi(A)[i, ], 3), "-infini"), collapse = " "), " ; PPMI ", paste(f(B[i, ], 3), collapse = " "))
  S <- cosinus(B); dire("cosinus : hausse et baisse ", f(S[1, 2], 3), " ; hausse et crédit ", f(S[1, 3], 3)); u <- c(1, 0); v <- c(0.5, 1); s <- sigmoide(sum(u * v)); w <- u + (1 - s) * v
  dire("word2vec, un pas : u.v = ", f(sum(u * v)), ", s = ", f(s, 3), " ; u devient (", f(w[1], 3), " ; ", f(w[2], 3), ") ; u.v = ", f(sum(w * v), 3), ", s = ", f(sigmoide(sum(w * v)), 3))
}

# Compter ou mesurer ? Les voisins les plus fréquents d'« inflation », puis ceux de plus forte information mutuelle.
partie2 <- function() {
  i <- match("inflation", VOC); I <- pmi(X); dire(n, " mots, ", nrow(P), " paires voisines, ", sum(X), " voisinages ; cases nulles : ", f(100 * mean(X == 0), 1), " %")
  j <- order(-X[i, ], seq_len(n))[1:8]; dire("inflation, plus fréquents : ", paste0(VOC[j], " (", X[i, j], ")", collapse = ", ")); s <- ifelse(X[i, ] >= 20, I[i, ], -9); j <- order(-s, seq_len(n))[1:8]; dire("inflation, PMI la plus forte (vus 20 fois) : ", paste0(VOC[j], " (", f(s[j]), ")", collapse = ", "))
  p <- I[cbind(match(P$mot1, VOC), match(P$mot2, VOC))]; p[P$n < 20] <- -9; o <- order(-round(p, 9), P$mot1, P$mot2, method = "radix")[1:6]; dire("paires les plus liées : ", paste0(P$mot1[o], "-", P$mot2[o], " (", f(p[o]), ")", collapse = ", "))
}

partie3 <- function() {
  S <- cosinus(ppmi(X)); for (w in c("inflation", "dinar", "pétrole", "chômage", "etat", "hausse")) montre(S, w)
}

partie4 <- function() {
  s2 <- SVD$d^2; for (d in c(20, 50, 100, 200)) dire(d, " dimensions : ", f(100 * sum(s2[1:d]) / sum(s2), 1), " % de la somme des carrés"); S <- cosinus(vecteurs_svd(50)); for (w in c("inflation", "dinar", "hausse")) montre(S, w)
}

partie5 <- function() {
  w <- w2v(); for (t in c(1, 100, 200, 400)) dire("étape ", t, " : perte ", f(w$L[t], 3)); q <- X >= 20; a <- w$M[q]; b <- pmi(X)[q] - log(w$k)
  dire("produit u.c et PMI - ln 5, sur ", sum(q) / 2, " paires vues 20 fois : corrélation ", f(cor(a, b), 3), ", écart absolu moyen ", f(mean(abs(a - b)))); S <- cosinus(w$U); for (m in c("inflation", "dinar", "hausse")) montre(S, m)
}

# Un test sans jugement humain : le pluriel est-il parmi les dix plus proches voisins du singulier, et inversement ?
partie6 <- function() {
  i <- which(paste0(VOC, "s") %in% VOC); j <- match(paste0(VOC[i], "s"), VOC); dire(length(i), " couples singulier-pluriel ; au hasard : ", f(1000 / (n - 1), 1), " %")
  L <- list("comptages bruts" = X, "PPMI, 706 colonnes" = ppmi(X), "SVD, 20 dimensions" = vecteurs_svd(20), "SVD, 50 dimensions" = vecteurs_svd(50), "SVD, 100 dimensions" = vecteurs_svd(100), "word2vec, 50 dimensions" = w2v()$U)
  for (nom in names(L)) { S <- cosinus(L[[nom]]); r <- c(mapply(function(a, b) rang(S, a, b), i, j), mapply(function(a, b) rang(S, b, a), i, j)); dire(nom, " : ", f(100 * mean(r <= 10), 1), " % ; rang médian ", f(median(r), 1)) }
}

# Les contraires : dix couples de mots opposés (trois avaient été remarqués en explorant les données, sept ont été écrits sans les regarder).
partie7 <- function() {
  C <- list(c("hausse", "baisse"), c("augmentation", "diminution"), c("appréciation", "dépréciation"), c("importations", "exportations"), c("recettes", "dépenses"), c("excédent", "déficit"), c("inflation", "déflation"), c("crédits", "dépôts"), c("offre", "demande"), c("interne", "externe"))
  A <- cosinus(ppmi(X)); B <- cosinus(w2v()$U); R <- sapply(C, function(p) { i <- match(p, VOC); c(rang(A, i[1], i[2]), rang(A, i[2], i[1]), rang(B, i[1], i[2]), rang(B, i[2], i[1])) })
  for (k in seq_along(C)) dire(C[[k]][1], " et ", C[[k]][2], " : rangs PPMI ", R[1, k], " et ", R[2, k], " ; word2vec ", R[3, k], " et ", R[4, k]); dire("contraire parmi les dix plus proches : PPMI ", sum(R[1:2, ] <= 10), " fois sur 20 ; word2vec ", sum(R[3:4, ] <= 10), " fois sur 20")
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
