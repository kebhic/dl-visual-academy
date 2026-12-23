# Module 0, séance 0.3 — Dérivées, gradient et règle de chaîne.
# TP en R (R de base). Aucune donnée : la séance travaille sur des fonctions.
#
#   Rscript tp_m0s03.R        exécute les six parties
#   Rscript tp_m0s03.R 3      exécute seulement la partie 3

f <- function(v, k = 4) sprintf(paste0("%.", k, "f"), v)

# Affiche "nom : v1 v2 ..." avec k décimales.
montrer <- function(nom, v, k = 4) {
  v <- as.vector(v)
  v[abs(v) < 0.5 * 10^-k] <- 0  # évite l affichage -0.0000
  cat(nom, ":", paste(f(v, k), collapse = " "), "\n")
}

# Dérivée numérique par différence centrée.
derivee <- function(fn, x, h = 1e-5) {
  (fn(x + h) - fn(x - h)) / (2 * h)
}

# Gradient numérique : une différence centrée par coordonnée.
gradient <- function(fn, x, h = 1e-5) {
  g <- numeric(length(x))
  for (j in seq_along(x)) {
    e <- numeric(length(x))
    e[j] <- h
    g[j] <- (fn(x + e) - fn(x - e)) / (2 * h)
  }
  g
}

# Fonction logistique (sigmoïde).
sigma <- function(z) {
  1 / (1 + exp(-z))
}

partie1 <- function() {
  perte <- function(w) (w - 1)^2
  h <- c(1, 0.1, 0.01, 0.001)
  montrer("pentes des sécantes en 4, h = 1 0,1 0,01 0,001", (perte(4 + h) - perte(4)) / h)
  montrer("dérivée exacte 2(w - 1) en 4", 2 * (4 - 1))
  montrer("différence centrée en 4", derivee(perte, 4))
}

partie2 <- function() {
  montrer("(3x^2 + 2x)' en 1 : exacte, numérique", c(6 * 1 + 2, derivee(function(x) 3 * x^2 + 2 * x, 1)))
  montrer("(e^x)' en 0 : exacte, numérique", c(exp(0), derivee(exp, 0)))
  montrer("(ln x)' en 2 : exacte, numérique", c(1 / 2, derivee(log, 2)))
  z <- c(0, 2, 4)
  montrer("sigma'(z) = sigma(1 - sigma), z = 0 2 4", sigma(z) * (1 - sigma(z)))
  montrer("sigma'(z) numérique, z = 0 2 4", sapply(z, function(a) derivee(sigma, a)))
}

partie3 <- function() {
  x <- 2; y <- 3; w <- 1
  perte <- function(w) 0.5 * (w * x - y)^2
  u <- w * x - y
  montrer("u = wx - y ; dl/du = u ; du/dw = x", c(u, u, x))
  montrer("dl/dw par la chaîne, puis numérique", c(u * x, derivee(perte, w)))
  montrer("(e^(-2x))' en 0 : chaîne, numérique", c(-2 * exp(0), derivee(function(x) exp(-2 * x), 0)))
}

partie4 <- function() {
  fab <- function(p) p[1]^2 * p[2]
  montrer("gradient de a^2 b en (1 ; 2) : exact", c(2 * 1 * 2, 1^2))
  montrer("gradient de a^2 b en (1 ; 2) : numérique", gradient(fab, c(1, 2)))
  g <- function(p) p[1]^2 + 3 * p[2]^2
  p <- c(2, 1)
  p1 <- p - 0.1 * c(2 * p[1], 6 * p[2])
  montrer("un pas sur a^2 + 3b^2 depuis (2 ; 1)", p1)
  montrer("g avant, g après", c(g(p), g(p1)))
}

partie5 <- function() {
  x <- c(1, 2, 3, 4)
  y <- c(2, 4, 5, 7)
  X <- cbind(1, x)
  scr <- function(b) sum((y - X %*% b)^2)
  grad <- function(b) as.vector(-2 * t(X) %*% (y - X %*% b))
  for (b in list(c(0, 0), c(0.5, 1.6))) {
    montrer(paste0("en (", f(b[1], 1), " ; ", f(b[2], 1), ") : gradient exact, numérique, SCR"), c(grad(b), gradient(scr, b), scr(b)))
  }
  b <- c(0, 0)
  b <- b - 0.01 * grad(b)
  montrer("un pas, eta = 0,01 : beta, puis SCR", c(b, scr(b)))
  for (k in 1:999) b <- b - 0.01 * grad(b)
  montrer("après 1000 pas : beta", b)
}

partie6 <- function() {
  w <- 1
  u <- 2 * w; v <- w^2
  chemin_u <- v * 2; chemin_v <- u * 2 * w
  montrer("chemin par u, chemin par v, somme", c(chemin_u, chemin_v, chemin_u + chemin_v))
  montrer("dérivée de 2w^3 en 1 : numérique", derivee(function(w) 2 * w^3, 1))
  montrer("e^x en 0, différence avant h = 0,001", (exp(0.001) - 1) / 0.001, 7)
  montrer("e^x en 0, différence centrée h = 0,001", (exp(0.001) - exp(-0.001)) / 0.002, 7)
  montrer("e^x en 0, différence avant h = 1e-12", (exp(1e-12) - 1) / 1e-12, 7)
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6)
args <- commandArgs(trailingOnly = TRUE)
choix <- if (length(args)) as.integer(args) else seq_along(PARTIES)
for (k in choix) {
  cat("--- partie", k, "\n")
  PARTIES[[k]]()
}
