# ============================================================================================
#  Module 10, séance 10.2 — Combien d'essais avant celui-ci ?
#  Choisir le meilleur de beaucoup d'essais, c'est aussi choisir le plus chanceux : mesurer cette chance, et la corriger
#  Partie 1 : nombres inventés ; 2 et 3 : tirages au HASARD ; 3 à 7 : prix RÉELS d'Alger, 2002-2026 ; 4 : dollar, euro et monnaie RÉELS
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m10s02.R        toutes les parties (quelques secondes) ;   Rscript tp_m10s02.R 3    une seule partie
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
en_lignes <- function(v, n, p) matrix(v, n, p, byrow = TRUE)

# L'inflation mensuelle d'Alger, en % ; MOIS donne le mois de l'année ; le premier est février 2002.
INF <- 100 * diff(log(read.csv("ipc_alger_2002_2026.csv")$indice)); MOIS <- seq_along(INF) %% 12

# La règle simple : la moyenne passée du même mois. ECART : ce que cette règle n'a pas prévu, à partir de février 2004.
saison <- function(t) { a <- 1:(t - 1); mean(INF[a][MOIS[a] == MOIS[t]]) }
DATES <- 25:length(INF); ECART <- INF[DATES] - sapply(DATES, saison)
lien <- function(X, y) { A <- X - rowMeans(X); b <- y - mean(y); as.vector(A %*% b) / sqrt(rowSums(A^2) * sum(b^2)) }

# La chance qu'un lien aussi fort apparaisse par hasard, pour UN essai (loi normale).
chance_seule <- function(r, n) 2 * pnorm(-abs(r) * sqrt((n - 2) / (1 - r^2)))

# Les 72 indicateurs : hausse du dollar, de l'euro ou de M2 en 1, 3, 6 ou 12 mois, vue avec 1 à 12 mois de retard.
indicateurs <- function() {
  L <- read.csv("monnaie_change_2001_2026.csv"); noms <- NULL; C <- NULL
  for (k in c("usd", "eur", "m2")) for (g in c(1, 3, 6, 12)) for (r in c(1, 2, 3, 6, 9, 12)) {
    j <- 13 + DATES - r; s <- log(L[[k]]); C <- rbind(C, 100 * (s[j] - s[j - g]))  # le fichier commence en janvier 2001
    noms <- c(noms, paste0(c(usd = "dollar", eur = "euro", m2 = "monnaie")[k], ", hausse sur ", g, " mois, ", r, " mois avant"))
  }
  bon <- !is.na(colSums(C)); list(noms = noms, C = C[, bon], y = ECART[bon])
}

# Les 144 modèles : retards x saison x moyenne des douze derniers mois x mois appris x prudence.
MODELES <- as.matrix(expand.grid(c = c(0.001, 20), w = c(60, 120, 999), a = 0:1, s = 0:1, p = c(0, 1, 2, 3, 6, 12))[, 5:1]); DEBUT <- 120

# Les erreurs de chaque modèle, mois par mois, à partir de février 2012, en n'apprenant que le passé.
erreurs <- function() {
  n <- length(INF); i <- 13:n; y <- INF[i]
  t(apply(MODELES, 1, function(m) {
    X <- matrix(1, length(i), 1); for (k in seq_len(m["p"])) X <- cbind(X, INF[i - k])
    if (m["a"] == 1) X <- cbind(X, sapply(i, function(j) mean(INF[(j - 12):(j - 1)]))); if (m["s"] == 1) X <- cbind(X, outer(MOIS[i], 0:10, "==") * 1)
    K <- diag(c(1e-6, rep(m["c"], ncol(X) - 1)), ncol(X))
    sapply((DEBUT - 11):(n - 12), function(t) { a <- max(1, t - m["w"]):(t - 1); A <- X[a, , drop = FALSE]; y[t] - sum(X[t, ] * solve(crossprod(A) + K, crossprod(A, y[a]))) })
  }))
}
MEMOIRE <- new.env()
tableau <- function() { if (is.null(MEMOIRE$E)) { t <- (DEBUT + 1):length(INF); MEMOIRE$E <- list(E = unname(erreurs()), s = INF[t] - sapply(t, saison), m = INF[t] - sapply(t, function(k) mean(INF[1:(k - 1)]))) }; MEMOIRE$E }
nommer <- function(m) paste0(m["p"], " retard(s), ", if (m["s"]) "avec" else "sans", " saison, ", if (m["a"]) "avec" else "sans", " moyenne annuelle, ", if (m["w"] == 999) "tout le passé" else paste(m["w"], "mois"), ", prudence ", if (m["c"] == 20) "forte" else "nulle")

partie1 <- function() {
  dire("le plus grand de deux dés : ", f(mean(outer(1:6, 1:6, pmax))), " en moyenne, au lieu de 3.50"); p <- sum(choose(10, 8:10)) / 2^10
  for (m in c(1, 20, 100)) dire(m, " personne(s) devinent 10 pièces : au moins une en réussit 8 ou plus : ", f(100 * (1 - (1 - p)^m), 1), " %")
}

# Des devins au hasard : 60 mois pour choisir le meilleur, puis 60 mois nouveaux.
partie2 <- function() {
  for (m in c(1, 10, 100, 1000)) {
    v <- sapply(0:49, function(i) { u <- en_lignes(uniformes(980000 + 1013 * i + m, 120 * m), m, 120) < 0.5; s <- rowMeans(u[, 1:60, drop = FALSE]); k <- which.max(s); c(s[k], mean(u[k, 61:120])) })
    dire("le meilleur de ", m, " devin(s) : ", f(100 * mean(v[1, ]), 0), " % sur 60 mois, puis ", f(100 * mean(v[2, ]), 0), " % sur les 60 suivants")
  }
}

# Des indicateurs tirés au sort, pour prévoir ECART : on garde le plus lié dans la première moitié, puis on l'essaie dans la seconde.
partie3 <- function() {
  n <- length(ECART); h <- n %/% 2; y1 <- ECART[1:h]; y2 <- ECART[-(1:h)]
  for (m in c(1, 10, 50, 200)) {
    v <- rowMeans(sapply(0:19, function(i) {
      X <- en_lignes(normales(uniformes(981000 + 1013 * i + m, m * n + (m * n) %% 2))[1:(m * n)], m, n); r <- lien(X[, 1:h, drop = FALSE], y1); k <- which.max(abs(r)); x1 <- X[k, 1:h]; x2 <- X[k, -(1:h)]
      b <- sum((x1 - mean(x1)) * (y1 - mean(y1))) / sum((x1 - mean(x1))^2); g <- function(e, u) 100 * (1 - sum((e - mean(y1) - b * (u - mean(x1)))^2) / sum((e - mean(y1))^2))
      c(g(y1, x1), g(y2, x2), 100 * (chance_seule(r[k], h) < 0.05))
    }))
    dire(m, " indicateur(s) au hasard : le meilleur explique ", f(v[1], 1), " %, puis ", f(v[2], 1), " % ; il semble significatif ", f(v[3], 0), " fois sur 100")
  }
}

# De vrais indicateurs. La correction : décaler ECART dans le temps casse le lien, mais garde les 72 essais et leur ressemblance.
partie4 <- function() {
  D <- indicateurs(); C <- D$C; y <- D$y; n <- length(y); r <- lien(C, y); p <- chance_seule(r, n); o <- order(p)
  dire(length(p), " essais, ", n, " mois ; ", sum(p < 0.05), " semblent significatifs à 5 % ; attendus par hasard : ", f(0.05 * length(p), 1))
  for (k in o[1:3]) dire("   ", D$noms[k], " : lien ", f(r[k]), ", chance d'un seul essai ", f(p[k], 4))
  M <- sapply(13:(n - 13), function(d) max(abs(lien(C, y[(seq_len(n) - 1 - d) %% n + 1]))))
  dire("le meilleur, corrigé : Bonferroni ", f(min(1, length(p) * p[o[1]])), " ; décalages ", f(mean(M >= max(abs(r)))))
  h <- 1:(n %/% 2); a <- lien(C[, h], y[h]); b <- lien(C[, -h], y[-h]); k <- which.max(abs(a)); dire("choisi sur la première moitié : ", D$noms[k], " ; lien ", f(a[k]), ", puis ", f(b[k]))
}

# Choisir un modèle parmi 144 sur une période, le juger sur la suivante.
partie5 <- function() {
  Q <- tableau(); A <- abs(Q$E); h <- 1:(ncol(A) %/% 2); v <- rowMeans(A[, h]); w <- rowMeans(A[, -h]); k <- which.min(v); s <- abs(Q$s); m <- abs(Q$m)
  dire(nrow(A), " modèles ; ", length(h), " mois pour choisir, ", ncol(A) - length(h), " mois pour juger"); dire("choisi : ", nommer(MODELES[k, ]))
  dire("erreur moyenne : ", f(v[k], 3), ", puis ", f(w[k], 3), " (", sum(w < w[k]) + 1, "e sur ", length(w), ")")
  dire("la règle simple : ", f(mean(s[h]), 3), ", puis ", f(mean(s[-h]), 3), " ; moyenne du passé, sans saison : ", f(mean(m[h]), 3), ", puis ", f(mean(m[-h]), 3))
  dire("modèle du milieu : ", f(median(v), 3), ", puis ", f(median(w), 3), " ; le pire : ", f(max(v), 3), ", puis ", f(max(w), 3))
}

# Le contrôle de White (2000) : retirer au sort des blocs de six mois, et regarder le meilleur gain qu'aurait donné la chance.
partie6 <- function() {
  Q <- tableau(); n <- ncol(Q$E); b <- ceiling(n / 6); D <- en_lignes(floor(n * uniformes(982001, 2000 * b)), 2000, b); R <- list("la moyenne du passé, sans saison" = Q$m, "la règle simple" = Q$s)
  for (nom in names(R)) {
    G <- rep(abs(R[[nom]]), each = nrow(Q$E)) - abs(Q$E); g <- rowMeans(G); k <- which.max(g)
    W <- apply(D, 1, function(d) { z <- rowMeans(G[, as.vector(outer(0:5, d, "+"))[1:n] %% n + 1]) - g; c(z[k], max(z)) })
    dire("contre ", nom, " : meilleur gain ", f(g[k], 3), " ; chance d'un seul essai ", f(mean(W[1, ] >= g[k]), 3), " ; avec les ", length(g), " essais ", f(mean(W[2, ] >= g[k]), 3))
  }
}

# Trois façons honnêtes de se servir de 144 modèles, mois après mois, avec deux ans pour commencer.
partie7 <- function() {
  Q <- tableau(); E <- Q$E; A <- abs(E); T <- 25:ncol(A); passe <- function(t) rowMeans(A[, 1:(t - 1)])
  dire("choisir chaque mois le meilleur du passé : ", f(mean(sapply(T, function(t) A[which.min(passe(t)), t])), 3)); dire("faire la moyenne des 144 prévisions : ", f(mean(abs(colMeans(E))[T]), 3))
  dire("faire la moyenne des dix meilleurs du passé : ", f(mean(sapply(T, function(t) abs(mean(E[order(passe(t))[1:10], t])))), 3))
  dire("la règle simple, sans rien choisir : ", f(mean(abs(Q$s)[T]), 3)); dire("le meilleur, connu après coup : ", f(min(rowMeans(A[, T])), 3))
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
