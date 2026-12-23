# Module 0, séance 0.1 — Vecteurs et matrices. TP en R (R de base).
#
#   Rscript tp_m0s01.R        exécute les six parties
#   Rscript tp_m0s01.R 5      exécute seulement la partie 5
#
# Données des parties 5 et 6 : menages_fictifs.csv, 600 ménages FICTIFS (simulés par
# simuler_donnees.py). Aucune valeur ne décrit une économie réelle.

f <- function(v, k = 2) sprintf(paste0("%.", k, "f"), v)

# Affiche "nom : v1 v2 ..." avec k décimales.
montrer <- function(nom, v, k = 2) {
  v <- as.vector(v)
  v[abs(v) < 1e-12] <- 0
  cat(nom, ":", paste(f(v, k), collapse = " "), "\n")
}

# Affiche une matrice ligne par ligne, avec sa dimension.
montrer_matrice <- function(nom, A, k = 0) {
  A <- as.matrix(A)
  cat(nom, " (", nrow(A), " x ", ncol(A), ")\n", sep = "")
  for (i in seq_len(nrow(A))) cat(" ", paste(f(A[i, ], k), collapse = " "), "\n")
}

# "oui" si le produit A B existe : colonnes de A = lignes de B.
produit_possible <- function(A, B) {
  if (ncol(as.matrix(A)) == nrow(as.matrix(B))) "oui" else "non"
}

# Lit les ménages : R, T, A, C et le jeu de chaque ménage.
lire <- function(fichier = "menages_fictifs.csv") {
  read.csv(fichier)
}

partie1 <- function() {
  a <- c(3, 4)
  b <- c(1, 2)
  montrer("a + b", a + b, 0)
  montrer("2 a", 2 * a, 0)
  montrer("norme de a", sqrt(sum(a * a)))
  q1 <- c(2, 3); q2 <- c(1, 1)
  montrer("panier commun q1 + q2", q1 + q2, 0)
}

partie2 <- function() {
  p <- c(5, 10)
  q1 <- c(2, 3); q2 <- c(1, 1)
  montrer("dépenses p'q1, p'q2, p'(q1 + q2)", c(p %*% q1, p %*% q2, p %*% (q1 + q2)), 0)
  x <- c(1, 2); w <- c(0.5, -1); b <- 1
  montrer("somme pondérée w'x + b", w %*% x + b)
  u <- c(1, 2); v <- c(3, 4)
  montrer("terme à terme u * v", u * v, 0)
  montrer("produit scalaire u'v", u %*% v, 0)
}

partie3 <- function() {
  Q <- matrix(c(2, 1, 4, 3, 1, 0), ncol = 2)
  montrer_matrice("Q", Q)
  montrer_matrice("transposée de Q", t(Q))
  cat("(Q')' égale Q :", if (all(t(t(Q)) == Q)) "oui" else "non", "\n")
  montrer("Q[3, 1] : ménage 3, bien 1", Q[3, 1], 0)
}

partie4 <- function() {
  Q <- matrix(c(2, 1, 4, 3, 1, 0), ncol = 2)
  p <- c(5, 10)
  montrer("Q p", Q %*% p, 0)
  X <- cbind(1, c(2, 4, 6))
  beta <- c(1, 0.5)
  montrer("X beta", X %*% beta)
  montrer_matrice("X'X", t(X) %*% X)
  A <- matrix(c(1, 3, 2, 4), ncol = 2); B <- matrix(c(0, 1, 1, 0), ncol = 2)
  montrer_matrice("A B", A %*% B)
  montrer_matrice("B A", B %*% A)
  cat("Q Q possible :", produit_possible(Q, Q), "| Q' Q possible :", produit_possible(t(Q), Q), "\n")
}

partie5 <- function() {
  d <- lire()
  X <- cbind(1, d$R, d$T, d$A)
  cat("dimension de X :", nrow(X), "x", ncol(X), "\n")
  montrer_matrice("trois premières lignes de X", X[1:3, ], 2)
  e <- d$jeu == "entrainement"
  G <- t(X[e, ]) %*% X[e, ]
  montrer_matrice("X'X sur les ménages d'estimation", G, 1)
}

partie6 <- function() {
  d <- lire()
  X <- cbind(1, d$R, d$T, d$A)
  e <- d$jeu == "entrainement"
  beta <- solve(t(X[e, ]) %*% X[e, ], t(X[e, ]) %*% d$C[e])
  montrer("coefficients (séance 0.5)", beta, 4)
  prevu <- X[1:3, ] %*% beta
  montrer("prévu, ménages 1 à 3", prevu)
  montrer("observé", d$C[1:3])
  montrer("écart", d$C[1:3] - prevu)
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6)
args <- commandArgs(trailingOnly = TRUE)
choix <- if (length(args)) as.integer(args) else seq_along(PARTIES)
for (k in choix) {
  cat("--- partie", k, "\n")
  PARTIES[[k]]()
}
