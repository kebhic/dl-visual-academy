# Module 0, séance 0.5 — Les moindres carrés. TP en R (R de base).
#
#   Rscript tp_m0s05.R        exécute les six parties
#   Rscript tp_m0s05.R 4      exécute seulement la partie 4
#
# Données des parties 4 et 5 : menages_fictifs.csv, 600 ménages FICTIFS (simulés par
# simuler_donnees.py). Aucune valeur ne décrit une économie réelle.

f <- function(v, k = 4) sprintf(paste0("%.", k, "f"), v)

# Affiche "nom : v1 v2 ..." avec k décimales.
montrer <- function(nom, v, k = 4) {
  v[abs(v) < 1e-12] <- 0
  cat(nom, ":", paste(f(v, k), collapse = " "), "\n")
}

# Quantile de la loi de Student à 2 degrés de liberté (formule exacte ; égal à qt(p, 2)).
t_critique_2ddl <- function(p = 0.975) {
  u <- 2 * p - 1
  u * sqrt(2 / (1 - u^2))
}

# Moindres carrés : X contient déjà la colonne de 1. Résout X'X b = X'y.
mco <- function(X, y) {
  XtX <- t(X) %*% X
  b <- as.vector(solve(XtX, t(X) %*% y))
  e <- as.vector(y - X %*% b)
  s2 <- sum(e^2) / (nrow(X) - ncol(X))
  se <- sqrt(diag(s2 * solve(XtX)))
  r2 <- 1 - sum(e^2) / sum((y - mean(y))^2)
  list(b = b, se = se, r2 = r2, e = e)
}

# Lit les ménages : R, T, A, C et le jeu de chaque ménage.
lire <- function(fichier = "menages_fictifs.csv") {
  read.csv(fichier)
}

# Racine de la moyenne des erreurs au carré.
rmse <- function(y, yh) {
  sqrt(mean((y - yh)^2))
}

x <- c(1, 2, 3, 4)
y <- c(2, 4, 5, 7)

partie1 <- function() {
  xb <- mean(x); yb <- mean(y)
  sxy <- sum((x - xb) * (y - yb))
  sxx <- sum((x - xb)^2)
  b1 <- sxy / sxx
  b0 <- yb - b1 * xb
  e <- y - (b0 + b1 * x)
  montrer("moyennes x, y", c(xb, yb), 2)
  montrer("Sxy, Sxx", c(sxy, sxx), 2)
  montrer("b0, b1", c(b0, b1))
  montrer("résidus", e)
  montrer("somme e, somme x*e", c(sum(e), sum(x * e)))
  montrer("SCR", sum(e^2))
}

partie2 <- function() {
  X <- cbind(1, x)
  XtX <- t(X) %*% X
  montrer("X'X, ligne 1", XtX[1, ], 0)
  montrer("X'X, ligne 2", XtX[2, ], 0)
  montrer("X'y", t(X) %*% y, 0)
  montrer("déterminant de X'X", det(XtX), 2)
  montrer("b par la formule", solve(XtX, t(X) %*% y))
  m <- lm(y ~ x)
  montrer("b par lm()", coef(m))
}

partie3 <- function() {
  r <- mco(cbind(1, x), y)
  sct <- sum((y - mean(y))^2)
  scr <- sum(r$e^2)
  montrer("SCT, SCE, SCR", c(sct, sct - scr, scr))
  montrer("R2", r$r2)
  montrer("erreurs types", r$se)
  montrer("t", r$b / r$se)
  tc <- t_critique_2ddl()
  montrer("t critique (2 ddl, 5 %)", tc)
  montrer("IC 95 % de b1", c(r$b[2] - tc * r$se[2], r$b[2] + tc * r$se[2]))
}

partie4 <- function() {
  d <- lire()
  e <- d$jeu == "entrainement"
  cat("ménages :", nrow(d), "| estimation :", sum(e), "| test :", sum(d$jeu == "test"), "\n")
  X <- cbind(1, d$R[e], d$T[e], d$A[e])
  r <- mco(X, d$C[e])
  montrer("coefficients", r$b)
  montrer("erreurs types", r$se)
  montrer("t", r$b / r$se, 2)
  montrer("R2", r$r2)
}

partie5 <- function() {
  d <- lire()
  e <- d$jeu == "entrainement"; te <- d$jeu == "test"
  Z1 <- cbind(1, d$R, d$T, d$A)
  Z2 <- cbind(1, sqrt(d$R), d$T, (d$A - 50)^2)
  r1 <- mco(Z1[e, ], d$C[e])
  Re <- d$R[e]
  tranches <- list(Re < 50, Re >= 50 & Re < 120, Re >= 120)
  montrer("résidus moyens par tranche", sapply(tranches, function(k) mean(r1$e[k])), 2)
  montrer("effectifs", sapply(tranches, sum), 0)
  r2 <- mco(Z2[e, ], d$C[e])
  montrer("bien spécifié : coefficients", r2$b)
  montrer("bien spécifié : t", r2$b / r2$se, 2)
  vraie <- with(d[te, ], 5 + 9 * sqrt(R) + 2.5 * T - 0.008 * (A - 50)^2)
  montrer("RMSE test : linéaire, bien spécifié, vraie",
          c(rmse(d$C[te], Z1[te, ] %*% r1$b), rmse(d$C[te], Z2[te, ] %*% r2$b), rmse(d$C[te], vraie)), 3)
}

partie6 <- function() {
  b <- 0; suite <- numeric(30)
  for (k in 1:30) {
    b <- b - 0.05 * (10 * b - 16)
    suite[k] <- b
  }
  montrer("cinq premiers pas", suite[1:5])
  montrer("écart à 1,6 après 5, 10, 30 pas", c(1.6 - suite[5], 1.6 - suite[10], 1.6 - suite[30]), 6)
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6)
args <- commandArgs(trailingOnly = TRUE)
choix <- if (length(args)) as.integer(args) else seq_along(PARTIES)
for (k in choix) {
  cat("--- partie", k, "\n")
  PARTIES[[k]]()
}
