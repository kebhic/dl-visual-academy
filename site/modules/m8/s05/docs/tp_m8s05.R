# ============================================================================================
#  Module 8, séance 8.5 — Le monde ou l'Algérie ?
#  Un facteur commun à l'inflation de 89 pays : ce qui vient du monde, ce qui vient du pays, et le prix du pétrole
#  Partie 1 : nombres inventés ; 2, 4, 5, 6 : données RÉELLES (Banque mondiale ; EIA) ; 3 : hasard ; 7 : SIMULATION
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m8s05.R        toutes les parties (une demi-minute) ;   Rscript tp_m8s05.R 3    une seule partie
# ============================================================================================
invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
f <- function(v, k = 2) sprintf(paste0("%.", k, "f"), ifelse(abs(v) < 0.5 * 10^-k, 0, v))
dire <- function(...) cat(..., "\n", sep = "")
ligne <- function(v, k = 2) paste(f(v, k), collapse = " ")

# Les données : inflation annuelle (89 pays qui n'ont jamais dépassé 40 %, 1990 à 2025) et prix moyen du Brent (dollars, 1989 à 2025).
LU <- read.csv("inflation_pays.csv", encoding = "UTF-8", na.strings = ""); LU <- LU[apply(LU[, -(1:2)], 1, max) < 40, ]
CODE <- LU$code; M <- unname(as.matrix(LU[, -(1:2)])); BRENT <- read.csv("brent.csv")$brent; ALG <- which(CODE == "DZA")
# Trois regards : le niveau depuis 1990, le niveau depuis 2000, la variation d'une année à la suivante (depuis 1991).
REGARDS <- list("niveau, 1990-2025" = M, "niveau, 2000-2025" = M[, 11:36], "variation, 1991-2025" = M[, -1] - M[, -36])

# Réduire : chaque pays a une moyenne de 0 et un écart type de 1. Sinon, les pays agités commanderaient.
reduire <- function(Z) { Z <- Z - rowMeans(Z); Z / sqrt(rowMeans(Z * Z)) }

# Le facteur commun : une moyenne pondérée des pays. Le poids d'un pays est son lien avec le facteur ; on recommence jusqu'à ce que rien ne bouge.
facteur <- function(Z, tours = 300) {
  p <- rep(1, nrow(Z)); for (k in 1:tours) { F <- as.vector(p %*% Z); F <- F / sqrt(mean(F * F)); p <- as.vector(Z %*% F) / length(F) }
  list(F = F, p = p)
}

# La part du facteur : la moyenne des R2 (le carré du lien de chaque pays avec le facteur).
part <- function(Z) mean(facteur(Z)$p^2)
lien <- function(u, v) { u <- u - mean(u); v <- v - mean(v); sum(u * v) / sqrt(sum(u * u) * sum(v * v)) }

# Le lien d'un pays avec le monde, le monde étant calculé SANS ce pays.
lien_monde <- function(D, i) lien(D[i, ], facteur(reduire(D[-i, ]))$F)

# Générateur de Park et Miller, puis nombres « normaux » par la méthode de Box et Muller.
uniformes <- function(graine, n) {
  x <- graine; u <- numeric(n + 10)
  for (i in seq_len(n + 10)) { x <- (16807 * x) %% 2147483647; u[i] <- x / 2147483647 }
  u[-(1:10)]
}
normales <- function(graine, n) { u <- matrix(uniformes(graine, 2 * n), 2); sqrt(-2 * log(u[1, ])) * cos(2 * pi * u[2, ]) }

partie1 <- function() {
  Z <- rbind(c(1, -1, 1, -1), c(1, -1, 1, -1), c(1, 1, -1, -1)); m <- colMeans(Z); R <- Z %*% t(Z) / 4; p <- rep(1, 3)
  dire("moyenne simple : ", ligne(m), " ; R2 des trois pays : ", ligne(apply(Z, 1, lien, v = m)^2, 1))
  for (k in 1:3) { p <- as.vector(R %*% p); dire("tour ", k, " : poids ", ligne(p, 0)) }
  g <- facteur(Z); dire("facteur : ", ligne(g$F, 0), " ; R2 : ", ligne(g$p^2, 1), " ; part ", f(100 * mean(g$p^2), 1), " %")
}

partie2 <- function() {
  dire(nrow(M), " pays, ", ncol(M), " années"); g <- facteur(reduire(M)); a <- c(1990, 1999, 2008, 2009, 2015, 2020, 2022, 2025)
  dire("part du facteur : ", f(100 * mean(g$p^2), 1), " % ; lien avec la moyenne simple des pays réduits : ", f(lien(g$F, colMeans(reduire(M))), 3))
  dire("le facteur, années fortes et faibles : ", paste(a, f(g$F[a - 1989], 1), collapse = ", "))
}

# Le hasard fait-il aussi bien ? On décale chaque pays d'un nombre d'années au hasard (en cercle) : son histoire reste, le lien avec les autres disparaît.
partie3 <- function() {
  n <- nrow(M); U <- array(uniformes(850521, 600 * n), c(n, 200, 3))
  for (k in 1:3) {
    Z <- reduire(REGARDS[[k]]); T <- ncol(Z)
    h <- apply(U[, , k], 2, function(u) { j <- outer(floor(T * u), 0:(T - 1), "+") %% T + 1; part(matrix(Z[cbind(rep(1:n, T), as.vector(j))], n)) })
    dire(names(REGARDS)[k], " : part du facteur ", f(100 * part(Z), 1), " % ; hasard : ", f(100 * mean(h), 1), " % en moyenne, ", f(100 * max(h), 1), " % au plus")
  }
}

partie4 <- function() {
  dire("R2 du monde (calculé sans le pays) : ", paste(names(REGARDS), collapse = " | ")); r <- sapply(REGARDS, function(D) sapply(seq_along(CODE), function(i) lien_monde(D, i)^2))
  C <- c("Italie" = "ITA", "France" = "FRA", "Japon" = "JPN", "Maroc" = "MAR", "Tunisie" = "TUN", "Algérie" = "DZA", "Égypte" = "EGY", "Inde" = "IND")
  for (q in names(C)) dire(q, " : ", ligne(100 * r[CODE == C[q], ], 0), " %")
  dire("pays médian : ", ligne(100 * apply(r, 2, median), 0), " %"); dire("rang de l'Algérie, en variation : ", sum(r[, 3] > r[ALG, 3]) + 1, " sur ", nrow(M))
}

# Une année en Algérie = moyenne du pays + part du monde + part propre (niveau depuis 2000, monde calculé sans l'Algérie).
partie5 <- function() {
  D <- REGARDS[["niveau, 2000-2025"]]; F <- facteur(reduire(D[-ALG, ]))$F; x <- D[ALG, ]; m <- mean(x); b <- mean((x - m) * F)
  dire("Algérie depuis 2000 : moyenne ", f(m), " ; quand le facteur monte de 1, l'inflation monte de ", f(b), " point")
  for (a in c(2000, 2008, 2012, 2015, 2022, 2025)) { t <- a - 1999; dire(a, " : ", f(x[t]), " = ", f(m), " + monde ", f(b * F[t]), " + propre ", f(x[t] - m - b * F[t])) }
}

# Le pétrole : variation du Brent (en logarithme) et variation de l'inflation.
partie6 <- function() {
  D <- REGARDS[["variation, 1991-2025"]]; d <- diff(log(BRENT)); L <- list("facteur commun" = facteur(reduire(D))$F, "inflation médiane" = diff(apply(M, 2, median)), "France" = D[CODE == "FRA", ], "Maroc" = D[CODE == "MAR", ], "Algérie" = D[ALG, ])
  for (q in names(L)) {
    y <- L[[q]]; r <- lien(y, d[-1]); x <- d[-1] - mean(d[-1]); z <- atanh(r); e <- 1.96 / sqrt(length(y) - 3)
    dire(q, " : lien avec le Brent de l'année ", f(r), " (de ", f(tanh(z - e)), " à ", f(tanh(z + e)), "), de l'année d'avant ", f(lien(y, d[-36])), if (q != "facteur commun") paste0(" ; Brent +10 % : ", f(sum(x * y) / sum(x * x) * log(1.1)), " point"))
  }
}

# Simulation : 89 pays SANS aucun lien. Chacun a sa propre baisse lente de l'inflation, et son propre hasard.
partie7 <- function() {
  n <- 89; T <- 36; z <- normales(857713, n * (T + 1)); D <- -abs(z[1:n]) %o% ((1:T) - 18.5) / 10 + matrix(z[-(1:n)], n, byrow = TRUE)
  dire("pays sans lien, niveau : part du facteur ", f(100 * part(reduire(D)), 1), " %"); dire("pays sans lien, variation : part du facteur ", f(100 * part(reduire(D[, -1] - D[, -T])), 1), " %")
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
