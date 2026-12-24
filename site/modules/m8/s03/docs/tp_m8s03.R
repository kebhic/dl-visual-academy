# ============================================================================================
#  Module 8, séance 8.3 — Apprendre des autres
#  Prévoir l'inflation de l'an prochain : un modèle par pays, un seul modèle pour tous, ou un mélange des deux
#  Partie 1 : nombres inventés ; 2 à 7 : données RÉELLES (Banque mondiale, inflation annuelle, 1990-2025)
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m8s03.R        toutes les parties (quelques secondes) ;   Rscript tp_m8s03.R 3    une seule partie
# ============================================================================================
invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
f <- function(v, k = 2) sprintf(paste0("%.", k, "f"), ifelse(abs(v) < 0.5 * 10^-k, 0, v))
dire <- function(...) cat(..., "\n", sep = "")
ligne <- function(v, k = 2) paste(f(v, k), collapse = " ")

# Les données : une ligne par pays, une colonne par année (inflation en %). On garde les pays qui n'ont jamais dépassé 40 %.
LU <- read.csv("inflation_pays.csv", encoding = "UTF-8", na.strings = "")
TOUS <- unname(as.matrix(LU[, -(1:2)])); garde <- apply(TOUS, 1, max) < 40
CODE <- LU$code[garde]; NOM <- LU$pays[garde]; M <- TOUS[garde, ]
ANNEES <- 1990:2025; ALG <- which(CODE == "DZA")

# Cinq sommes suffisent pour une droite : n, somme de x, de y, de x2, de xy. Ici x = une année, y = la suivante ; h dernières paires avant l'année t.
sommes <- function(M, t, h = 99) {
  i <- max(1, t - 1 - h):(t - 2); X <- M[, i, drop = FALSE]; Y <- M[, i + 1, drop = FALSE]
  rbind(rep(length(i), nrow(M)), rowSums(X), rowSums(Y), rowSums(X * X), rowSums(X * Y))
}

# La droite y = a + b x tirée de ces sommes.
droite <- function(s) {
  s <- as.matrix(s); b <- (s[1, ] * s[5, ] - s[2, ] * s[3, ]) / (s[1, ] * s[4, ] - s[2, ]^2)
  list(a = (s[3, ] - b * s[2, ]) / s[1, ], b = b)
}

# Le mélange : aux années du pays, on ajoute k années fictives, tirées du modèle commun. k = 0 : le pays seul ; k infini : le modèle commun.
melange <- function(propre, commun, k) {
  m <- commun / commun[1]; d <- droite(commun)  # m : une année moyenne de l'ensemble
  droite(as.matrix(propre) + k * c(1, m[2], d$a + d$b * m[2], m[4], d$a * m[2] + d$b * m[4]))
}

# Prévoir l'année t (numéro de colonne) pour tous les pays, avec les seules années d'avant.
prevoir <- function(M, t, k, h = 99) {
  s <- rowSums(sommes(M, t)); d <- if (is.infinite(k)) droite(s) else melange(sommes(M, t, h), s, k)
  d$a + d$b * M[, t - 1]
}

# Les erreurs absolues : une ligne par année prévue, une colonne par pays. k est choisi chaque année d'après les années déjà passées.
KS <- c(1, 3, 10, 30, 100, 300); DEBUT <- 1998 - 1989; PREMIERE <- 2006 - 1989
erreurs <- function(M, h = 99, fin = 36) {
  P <- lapply(KS, function(k) t(sapply(DEBUT:fin, function(t) abs(prevoir(M, t, k, h) - M[, t])))); A <- PREMIERE:fin
  rang <- sapply(A, function(t) which.min(sapply(P, function(p) mean(p[1:(t - DEBUT), ]))))
  E <- list(t(sapply(A, function(t) abs(M[, t - 1] - M[, t]))), t(sapply(A, function(t) abs(rowMeans(M[, 1:(t - 1)]) - M[, t]))),
            t(sapply(A, function(t) abs(prevoir(M, t, 0, h) - M[, t]))), t(sapply(A, function(t) abs(prevoir(M, t, Inf) - M[, t]))),
            t(sapply(seq_along(A), function(i) P[[rang[i]]][A[i] - DEBUT + 1, ])))
  names(E) <- c("répéter l'an dernier", "moyenne du pays", "un modèle par pays", "un modèle pour tous", "le mélange")
  list(E = E, choix = KS[rang])
}

# Générateur de Park et Miller : x <- 16807 x mod (2^31 - 1) ; dix valeurs jetées.
uniformes <- function(graine, n) {
  x <- graine; u <- numeric(n + 10)
  for (i in seq_len(n + 10)) { x <- (16807 * x) %% 2147483647; u[i] <- x / 2147483647 }
  u[-(1:10)]
}

partie1 <- function() {
  n <- 4; m <- 8; m0 <- 4
  for (k in c(0, 4, 12)) dire("moyenne du pays ", f(m, 1), " sur ", n, " ans, moyenne des autres ", f(m0, 1), ", k = ", k, " : poids du pays ", f(n / (n + k)), ", mélange ", f((n * m + k * m0) / (n + k), 1))
  dire("k = variance d'une année / variance entre pays = 16 / 4 = ", f(16 / 4, 0))
  x <- c(2, 4, 6); y <- c(4, 4, 7); d <- droite(c(3, sum(x), sum(y), sum(x * x), sum(x * y)))
  dire("droite du pays : constante ", f(d$a), ", pente ", f(d$b), ", prévision après 6 % : ", f(d$a + 6 * d$b))
  dire("droite commune : constante 2.00, pente 0.50, prévision après 6 % : ", f(2 + 6 * 0.5))
}

partie2 <- function() {
  dire(nrow(TOUS), " pays complets, ", nrow(M), " gardés, ", ncol(M), " années, ", length(M), " observations"); m <- rowMeans(M); v <- apply(M, 1, var)
  dire("Algérie : moyenne ", f(m[ALG]), ", écart type ", f(sqrt(v[ALG])), ", maximum ", f(max(M[ALG, ])), " en ", ANNEES[which.max(M[ALG, ])], ", 2025 : ", f(M[ALG, 36]))
  dire("tous : moyenne ", f(mean(m)), ", variance dans le temps ", f(mean(v)), ", variance des moyennes entre pays ", f(var(m))); entre <- var(m) - mean(v) / 36
  dire("variance entre pays, sans le hasard des années : ", f(entre), " ; k = ", f(mean(v) / entre, 1))
  for (a in c(1992, 2008, 2020, 2022, 2025)) dire(a, " : médiane des pays ", f(median(M[, a - 1989])), ", Algérie ", f(M[ALG, a - 1989]))
}

partie3 <- function() {
  z <- M[ALG, 35]; c <- rowSums(sommes(M, 36)); dire("prévoir 2025 pour l'Algérie ; 2024 : ", f(z), " ; vrai 2025 : ", f(M[ALG, 36]))
  for (h in c(99, 5)) {
    s <- sommes(M, 36, h)[, ALG]; D <- list("seule" = droite(s), "k = 10" = melange(s, c, 10), "commun" = droite(c))
    for (q in names(D)) dire(s[1], " paires, ", q, " : constante ", f(D[[q]]$a), ", pente ", f(D[[q]]$b, 3), ", prévision ", f(D[[q]]$a + D[[q]]$b * z))
  }
}

partie4 <- function() {
  R <- erreurs(M); for (q in names(R$E)) dire(q, " : ", nrow(M), " pays ", f(mean(R$E[[q]]), 3), ", Algérie ", f(mean(R$E[[q]][, ALG])))
  dire("k choisi, de 2006 à 2025 : ", paste(R$choix, collapse = " "))
}

partie5 <- function() {
  dire("années d'histoire du pays : 5 8 12 toutes"); R <- lapply(c(5, 8, 12, 99), function(h) erreurs(M, h)$E)
  for (q in names(R[[1]])) dire(q, " : ", ligne(sapply(R, function(r) mean(r[[q]]))), " ; Algérie ", ligne(sapply(R, function(r) mean(r[[q]][, ALG]))))
}

partie6 <- function() {
  for (h in c(5, 99)) { E <- erreurs(M, h)$E
    for (q in c("un modèle par pays", "répéter l'an dernier")) {
      d <- E[[q]] - E[["le mélange"]]; a <- rowMeans(d); p <- colMeans(d)
      dire("histoire ", if (h < 99) h else "entière", ", gain du mélange sur « ", q, " » : ", f(mean(d), 3), " (erreur type ", f(sd(a) / sqrt(length(a)), 3), "), ", sum(a > 0), " années sur ", length(a), ", ", sum(p > 0), " pays sur ", length(p))
    }
  }
  e <- rowMeans(erreurs(M)$E[["le mélange"]]); A <- c(2008, 2009, 2015, 2021, 2022, 2023, 2025); dire("erreur du mélange : ", paste(A, f(e[A - 2005], 1), collapse = ", "))
}

# Combien d'autres pays faut-il ? Pour chaque pays, J autres pris au hasard (dix tirages) ; le pays lui-même n'y est jamais.
partie7 <- function() {
  n <- nrow(M); U <- array(uniformes(830417, 10 * n^2), c(n, n, 10)); for (i in 1:n) U[i, i, ] <- 2  # jamais lui-même
  rang <- lapply(1:10, function(d) apply(U[, , d], 2, order)); A <- PREMIERE:36; S <- lapply(A, function(t) sommes(M, t))
  for (J in c(1, 2, 5, 10, 30, n - 1)) {
    E <- do.call(rbind, lapply(seq_len(if (J < n - 1) 10 else 1), function(d) t(sapply(seq_along(A), function(j) {
      i <- as.vector(rang[[d]][1:J, ]); s <- S[[j]][, i, drop = FALSE]; dim(s) <- c(5, J, n); q <- droite(apply(s, c(1, 3), sum)); abs(q$a + q$b * M[, A[j] - 1] - M[, A[j]])
    }))))
    dire("autres pays : ", J, " ; erreur ", f(mean(E)), " ; Algérie ", f(mean(E[, ALG])))
  }
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
