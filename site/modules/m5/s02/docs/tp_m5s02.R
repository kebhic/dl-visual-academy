# ============================================================================================
#  Module 5, séance 5.2 — Compter pour mesurer
#  De quoi la Banque d'Algérie parle-t-elle, et quand ? Un indice d'attention à l'inflation, et sa comparaison prudente avec l'IPC
#  Partie 1 : textes inventés ; 2 à 7 : comptages RÉELS (rapports annuels et notes de la Banque d'Algérie), IPC d'Alger (ONS) ; tirages simulés en 3 et 6
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m5s02.R        toutes les parties ;   Rscript tp_m5s02.R 5    une seule partie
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

# Les comptages. B : un bloc de 500 mots par ligne, avec le nombre de mots de cinq thèmes. W : nombre de mots par rapport. taux : pour 1 000 mots.
THEMES <- c("inflation", "petrole", "change", "credit", "reserves"); AN <- 2002:2024
B <- read.csv("blocs_rapports.csv"); W <- as.vector(tapply(B$mots, B$document, sum))
taux <- sapply(THEMES, function(t) 1000 * as.vector(tapply(B[[t]], B$document, sum)) / W)

# L'inflation d'Alger : moyenne annuelle de l'IPC (base 2001 = 100, donc 2002 se compare à 100).
I <- read.csv("ipc_alger_2002_2026.csv")$indice; m <- colMeans(matrix(I[1:276], 12)); infl <- 100 * (m / c(100, m[-23]) - 1)

# Corrélation ; série sans sa tendance linéaire ; quantile par rang.
r_ <- function(a, b) sum((a - mean(a)) * (b - mean(b))) / sqrt(sum((a - mean(a))^2) * sum((b - mean(b))^2))
sans_tendance <- function(v) { t <- seq_along(v) - mean(seq_along(v)); v - mean(v) - t * sum(t * v) / sum(t^2) }
quantile_rang <- function(x, p) sort(x)[ceiling(p * length(x) - 1e-9)]

# tf-idf : part du mot dans le document, fois le logarithme de (nombre de documents / nombre de documents qui contiennent le mot).
tfidf <- function(n, total, df, D) n / total * log(D / df)

partie1 <- function() {
  D <- list(c("inflation", "monte", "inflation", "prix"), c("pétrole", "prix", "baisse", "prix"), c("crédit", "prix", "inflation", "monte"))
  for (w in c("inflation", "prix", "pétrole")) { n <- sapply(D, function(d) sum(d == w)); df <- sum(n > 0); dire(w, " : occurrences ", paste(n, collapse = " "), " ; idf = ln(3/", df, ") = ", f(log(3 / df), 3), " ; tf-idf ", paste(f(tfidf(n, 4, df, 3), 3), collapse = " ")) }
  x <- c(2, 3, 4); y <- c(4, 3, 8); dire("corrélation de (2, 3, 4) et (4, 3, 8) : ", f(r_(x, y), 3))
}

# L'indice d'attention : occurrences de « inflation » pour 1 000 mots.
partie2 <- function() {
  n <- as.vector(tapply(B$inflation, B$document, sum)); for (i in seq_along(AN)) dire(AN[i], " : ", W[i], " mots, ", n[i], " fois « inflation », ", f(taux[i, 1]), " pour 1 000 ; inflation ", f(infl[i], 1), " %")
  dire("en tout : ", sum(W), " mots, ", sum(n), " fois « inflation »")
}

# L'incertitude d'un comptage : Poisson suppose des mots indépendants ; le tirage de blocs entiers respecte leur regroupement.
partie3 <- function(R = 2000) {
  e <- tapply(B$mots, B$document, sum); u <- uniformes(5201, R * nrow(B)); k <- 0
  for (a in AN) {
    b <- B[B$document == a, ]; J <- matrix(floor(u[k + seq_len(R * nrow(b))] * nrow(b)) + 1, nrow(b)); k <- k + R * nrow(b)
    if (a %in% c(2003, 2012, 2020, 2022)) { t <- 1000 * colSums(matrix(b$inflation[J], nrow(b))) / colSums(matrix(b$mots[J], nrow(b))); n <- sum(b$inflation); w <- sum(b$mots); dire(a, " : taux ", f(1000 * n / w), " ; 95 % selon Poisson ", f(1000 * (n - 1.96 * sqrt(n)) / w), " à ", f(1000 * (n + 1.96 * sqrt(n)) / w), " ; par blocs ", f(quantile_rang(t, 0.025)), " à ", f(quantile_rang(t, 0.975)), " ; variance / moyenne par bloc ", f(sum((b$inflation - mean(b$inflation))^2) / (nrow(b) - 1) / mean(b$inflation), 1), " ; blocs sans le mot ", f(100 * mean(b$inflation == 0), 0), " %") }
  }
}

# Les mots propres à une année : les plus grands tf-idf parmi les mots vus au moins 20 fois dans le corpus.
partie4 <- function() {
  M <- read.csv("mots_rapports.csv", encoding = "UTF-8", stringsAsFactors = FALSE); df <- table(M$mot); M$s <- tfidf(M$n, W[M$annee - 2001], as.vector(df[M$mot]), 23)
  dire(length(df), " mots retenus, dont ", sum(df == 23), " présents dans les 23 rapports"); for (a in c(2004, 2009, 2014, 2017, 2020, 2021, 2022, 2024)) { x <- M[M$annee == a, ]; x <- x[order(-round(x$s, 9), x$mot, method = "radix")[1:7], ]; dire(a, " : ", paste0(x$mot, " (", x$n, ")", collapse = ", ")) }
  s <- tapply(M$n, M$mot, sum); s <- s[order(-s, names(s), method = "radix")[1:8]]; dire("les plus fréquents : ", paste0(names(s), " (", s, ")", collapse = ", "))
}

partie5 <- function() {
  t <- seq_along(AN); for (k in THEMES) { a <- mean(taux[1:7, k]); b <- mean(taux[17:23, k]); dire(sprintf("%-9s", k), " : 2002-2008 ", f(a), " ; 2018-2024 ", f(b), " ; rapport ", f(b / a), " ; corrélation avec le temps ", f(r_(taux[, k], t))) }
  dire("mots par rapport : 2002-2008 ", f(mean(W[1:7]), 0), " ; 2009-2014 ", f(mean(W[8:13]), 0), " ; 2015-2024 ", f(mean(W[14:23]), 0))
}

# Comparer deux séries courtes. Simulation : deux séries SANS lien, 23 points ; combien de fois |r| atteint-il la valeur observée ?
partie6 <- function(R = 4000) {
  x <- taux[, 1]; y <- infl; r <- r_(x, y); a <- c(r_(x[-1], x[-23]), r_(y[-1], y[-23]))
  dire("niveaux : r = ", f(r), " ; sans tendance : ", f(r_(sans_tendance(x), sans_tendance(y))), " ; variations annuelles : ", f(r_(diff(x), diff(y))))
  dire("attention de l'année t et inflation de t-1 : ", f(r_(x[-1], y[-23])), " ; de t+1 : ", f(r_(x[-23], y[-1])), " ; autocorrélations ", f(a[1]), " et ", f(a[2]))
  Z <- matrix(qnorm(uniformes(5202, 2 * 23 * R)), 23)
  for (p in list(c(0, 0), a, c(1, 1))) {
    S <- Z; for (j in 1:2) { q <- 1:R + (j - 1) * R; if (p[j] < 1) S[1, q] <- Z[1, q] / sqrt(1 - p[j]^2); for (t in 2:23) S[t, q] <- p[j] * S[t - 1, q] + Z[t, q] }
    X <- S[, 1:R]; Y <- S[, R + 1:R]; X <- sweep(X, 2, colMeans(X)); Y <- sweep(Y, 2, colMeans(Y)); s <- abs(colSums(X * Y) / sqrt(colSums(X^2) * colSums(Y^2)))
    dire("deux séries sans lien, autocorrélations ", f(p[1]), " et ", f(p[2]), " : |r| dépasse ", f(abs(r)), " dans ", f(100 * mean(s >= abs(r)), 1), " % des cas ; seuil à 5 % : ", f(quantile_rang(s, 0.95)))
  }
}

# Un second corpus : les notes de conjoncture, comparées à l'inflation sur 12 mois au dernier mois couvert.
partie7 <- function() {
  N <- read.csv("blocs_notes.csv", stringsAsFactors = FALSE); d <- sort(unique(N$document)); w <- as.vector(tapply(N$mots, N$document, sum)[d]); x <- 1000 * as.vector(tapply(N$inflation, N$document, sum)[d]) / w
  t <- 12 * (as.integer(substr(d, 1, 4)) - 2002) + as.integer(substr(d, 6, 7)); y <- 100 * (I[t] / I[t - 12] - 1); g <- order(-x)[1:3]
  dire(length(d), " périodes, ", sum(w), " mots ; r = ", f(r_(x, y)), " ; sans tendance (rang de la note) : ", f(r_(sans_tendance(x), sans_tendance(y)))); dire("les plus forts : ", paste0(d[g], " (", f(x[g], 1), " pour 1 000 ; inflation ", f(y[g], 1), " %)", collapse = ", "))
  k <- substr(d, 6, 7); for (q in c("03", "06", "09", "12")) dire("notes arrêtées en ", q, " : ", sum(k == q), " ; taux moyen ", f(mean(x[k == q])))
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
