# ============================================================================================
#  Module 5, séance 5.6 — Le texte apprend-il quelque chose ?
#  Le ton des rapports de la Banque d'Algérie aide-t-il à prévoir l'inflation d'Alger, le jour où le rapport est disponible ?
#  Partie 1 : nombres inventés ; 2 à 6 : données RÉELLES (Banque d'Algérie, ONS ; ton appris sur des étiquettes d'une IA) ; 7 : SIMULATION
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m5s06.R        toutes les parties ;   Rscript tp_m5s06.R 4    une seule partie
# ============================================================================================
invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
f <- function(v, k = 2) sprintf(paste0("%.", k, "f"), ifelse(abs(v) < 0.5 * 10^-k, 0, v))
dire <- function(...) cat(..., "\n", sep = "")

# Générateur de Park et Miller : x <- 16807 x mod (2^31 - 1) ; dix valeurs jetées. Uniformes.
uniformes <- function(graine, n) {
  x <- graine; u <- numeric(n + 10)
  for (i in seq_len(n + 10)) { x <- (16807 * x) %% 2147483647; u[i] <- x / 2147483647 }
  u[-(1:10)]
}

# Les données : l'indice des prix d'Alger (mois 1 = janvier 2002) ; une ligne par rapport, avec sa date, son ton, son attention.
I <- read.csv("ipc_alger_2002_2026.csv")$indice
D <- read.csv("mesures.csv", stringsAsFactors = FALSE); AN <- D$annee
mois <- function(s) (as.integer(substr(s, 1, 4)) - 2002) * 12 + as.integer(substr(s, 6, 7))
date <- function(m) sprintf("%d-%02d", 2002L + as.integer((m - 1) %/% 12), as.integer((m - 1) %% 12 + 1))
annuelle <- function(m) 100 * (I[m] / I[m - 12] - 1)

# À la date T (couverture + délai) : x, l'inflation connue (mois T - 1) ; y, sa variation douze mois plus tard.
couples <- function(delai) {
  T <- mois(D$couverture) + delai; i <- which(T - 13 >= 1 & T + 11 <= length(I))
  data.frame(rapport = AN[i], T = T[i], x = annuelle(T[i] - 1), y = annuelle(T[i] + 11) - annuelle(T[i] - 1), ton = D$ton[i], attention = D$attention[i])
}

# Moindres carrés, et prévisions pas à pas : à chaque date, seulement les couples dont la cible est déjà connue (huit au moins).
mco <- function(A, y) as.vector(solve(crossprod(A), crossprod(A, y)))
pas_a_pas <- function(A, y, connu) {
  e <- rep(NA, length(y))
  for (k in seq_along(y)) { c <- connu(k); if (length(c) >= 8) e[k] <- y[k] - sum(A[k, ] * mco(A[c, , drop = FALSE], y[c])) }
  e[!is.na(e)]
}
rmse <- function(e) sqrt(mean(e^2))
erreurs <- function(d) {
  connu <- function(k) which(d$T + 11 <= d$T[k] - 1)
  garde <- sapply(seq_along(d$y), function(k) length(connu(k)) >= 8)
  list(rien = d$y[garde], retour = pas_a_pas(cbind(1, d$x), d$y, connu), ton = pas_a_pas(cbind(1, d$x, d$ton), d$y, connu), attention = pas_a_pas(cbind(1, d$x, d$attention), d$y, connu))
}

# Test par changement de signes : si deux modèles se valent, chaque différence pouvait aussi bien avoir l'autre signe. Tous les cas.
signes <- function(d) {
  n <- length(d); s <- 0; for (k in 1:n) s <- as.vector(outer(s, c(-d[k], d[k]), "+"))
  mean(abs(s) >= abs(sum(d)) - 1e-9)
}
# Corrélation, et corrélation partielle : on retire d'abord à chacune ce que x explique.
reste <- function(v, x) v - as.vector(cbind(1, x) %*% mco(cbind(1, x), v))
partielle <- function(a, y, x) cor(reste(a, x), reste(y, x))

# Permuter une série ; fréquences des mots ; corrélation de chaque mot avec y.
permuter <- function(v, u) v[order(u)]
FR <- read.csv("frequences.csv", encoding = "UTF-8", stringsAsFactors = FALSE)
centrer <- function(F) { F <- F - rowMeans(F); F / sqrt(rowSums(F^2)) }
correlations <- function(F, y) { y <- y - mean(y); as.vector(centrer(F) %*% (y / sqrt(sum(y^2)))) }

partie1 <- function() {
  y <- c(2, -1, 3, 0); a <- c(1, -2, 1, 1); b <- c(0, 1, 0, -2); ea <- y - a; eb <- y - b
  dire("erreurs A : ", paste(f(ea, 0), collapse = ", "), " ; RMSE ", f(rmse(ea), 3)); dire("erreurs B : ", paste(f(eb, 0), collapse = ", "), " ; RMSE ", f(rmse(eb), 3))
  d <- eb^2 - ea^2; dire("différences des carrés, B - A : ", paste(f(d, 0), collapse = ", "), " ; somme ", f(sum(d), 0), " ; p = ", f(signes(d), 3), " (", f(16 * signes(d), 0), " cas sur 16)")
}

partie2 <- function() {
  g <- D$fichier != "" & !is.na(D$fichier); dire("délai entre la couverture et le fichier : ", paste0(mois(D$fichier[g]) - mois(D$couverture[g]), " mois (rapport ", AN[g], ")", collapse = ", "))
  r <- mois(D$couverture) - (AN - 2002) * 12 - 12; dire("la couverture est datée de ", min(r), " à ", max(r), " mois après la fin de l'année du rapport ; médiane ", f(median(r), 0))
  d <- couples(3); for (k in seq_len(nrow(d))) dire("rapport ", d$rapport[k], " : disponible en ", date(d$T[k]), " ; inflation connue ", f(d$x[k], 1), " ; variation ensuite ", f(d$y[k], 1), " ; ton ", f(d$ton[k], 0))
}

# Le piège : « prévoir » la variation de l'inflation de l'année t avec le rapport sur l'année t, paru après.
partie3 <- function() {
  m <- colMeans(matrix(I[1:276], 12)); inf <- 100 * (m[-1] / m[-23] - 1); y <- diff(inf); x <- inf[-22]; t <- D$ton[3:23]; avant <- function(k) seq_len(k - 1)
  e <- list(rien = y[9:21], retour = pas_a_pas(cbind(1, x), y, avant), ton = pas_a_pas(cbind(1, x, t), y, avant))
  dire("dates ignorées, ", length(e$ton), " années : rien ne change ", f(rmse(e$rien)), " ; retour ", f(rmse(e$retour)), " ; retour et ton ", f(rmse(e$ton)), " ; rapport ", f(rmse(e$ton) / rmse(e$retour), 3), ", p = ", f(signes(e$ton^2 - e$retour^2), 3))
  dire("corrélation du ton avec la variation de la même année : ", f(cor(t, y)))
}

partie4 <- function() {
  for (delai in c(3, 0, 6)) {
    e <- erreurs(couples(delai)); dire("délai ", delai, " mois, ", length(e$ton), " prévisions : rien ne change ", f(rmse(e$rien)), " ; retour ", f(rmse(e$retour)), " ; retour et ton ", f(rmse(e$ton)), " ; retour et attention ", f(rmse(e$attention)))
    dire("   ton contre retour : rapport ", f(rmse(e$ton) / rmse(e$retour), 3), ", p = ", f(signes(e$ton^2 - e$retour^2), 3), " ; attention contre retour : rapport ", f(rmse(e$attention) / rmse(e$retour), 3), ", p = ", f(signes(e$attention^2 - e$retour^2), 3))
  }
  e <- erreurs(couples(3)); dire("retour contre rien ne change, délai 3 : p = ", f(signes(e$retour^2 - e$rien^2), 3)); dire("le ton améliore la prévision ", sum(abs(e$ton) < abs(e$retour)), " fois sur ", length(e$ton))
}

# Tous les rapports à la fois : le ton est-il lié à la suite, à inflation connue donnée ? Permutations du ton.
partie5 <- function(R = 4000) {
  d <- couples(3); n <- nrow(d); b <- mco(cbind(1, d$x), d$y); dire(n, " rapports ; y = ", f(b[1]), " + (", f(b[2]), ") x ; corrélation de x et y : ", f(cor(d$x, d$y)))
  u <- matrix(uniformes(5601, 2 * n * R), n); for (z in list(list("ton", d$ton, 0), list("attention", d$attention, R))) {
    r <- partielle(z[[2]], d$y, d$x); p <- sapply(1:R, function(k) partielle(permuter(z[[2]], u[, z[[3]] + k]), d$y, d$x)); h <- atanh(r) + c(-1, 1) * 1.959964 / sqrt(n - 4)
    dire(z[[1]], " : corrélation avec la suite ", f(cor(z[[2]], d$y)), " ; à inflation donnée ", f(r), " [", f(tanh(h[1])), " ; ", f(tanh(h[2])), "] ; p = ", f(mean(abs(p) >= abs(r) - 1e-9)))
  }
}

# La chasse aux mots : le mot le mieux corrélé, parmi des centaines ; puis la même chasse sur des cibles mélangées.
partie6 <- function(R = 2000) {
  d <- couples(3); F <- as.matrix(FR[, -1]); y <- d$y; r <- correlations(F, y); o <- order(-round(abs(r), 9), FR$mot, method = "radix")
  dire(nrow(F), " mots ; les mieux corrélés avec la suite : ", paste0(FR$mot[o[1:6]], " (", f(r[o[1:6]]), ")", collapse = ", "))
  u <- matrix(uniformes(5602, 23 * R), 23); C <- centrer(F); m <- sapply(1:R, function(k) { z <- permuter(y, u[, k]); z <- z - mean(z); max(abs(C %*% (z / sqrt(sum(z^2))))) }); m <- sort(m)
  dire("cibles mélangées : le meilleur mot a une corrélation de ", f(m[R / 2]), " en médiane, ", f(m[0.95 * R]), " au seuil de 5 % ; aussi forte que la vraie dans ", f(100 * mean(m >= max(abs(r)) - 1e-9), 0), " % des cas")
  a <- correlations(F[, 1:12], y[1:12]); b <- correlations(F[, 13:23], y[13:23]); o <- order(-round(abs(a), 9), FR$mot, method = "radix")[1:6]
  for (k in o) dire("choisi sur 2002-2013 : ", FR$mot[k], " ", f(a[k]), " ; sur 2014-2024 : ", f(b[k]))
}

# Et si le texte aidait vraiment ? Combien de fois le verrait-on, avec n rapports ? r : corrélation partielle vraie.
partie7 <- function(R = 2000) {
  for (r in c(0, 0.2, 0.4, 0.6)) dire("vraie corrélation ", f(r, 1), " : ", paste(sapply(c(23, 50, 100), function(n) {
    u <- matrix(uniformes(5603, 2 * n * R), 2); a <- sqrt(-2 * log(u[1, ])); z <- matrix(a * cos(2 * pi * u[2, ]), n); w <- r * z + sqrt(1 - r^2) * matrix(a * sin(2 * pi * u[2, ]), n)
    z <- z - rep(colMeans(z), each = n); w <- w - rep(colMeans(w), each = n); c <- colSums(z * w) / sqrt(colSums(z^2) * colSums(w^2))
    paste0("détectée ", f(100 * mean(abs(c) * sqrt((n - 2) / (1 - c^2)) > qt(0.975, n - 2)), 0), " % du temps avec ", n, " rapports")
  }), collapse = " ; "))
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
