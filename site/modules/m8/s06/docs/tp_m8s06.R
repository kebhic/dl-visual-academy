# ============================================================================================
#  Module 8, séance 8.6 — Prévoir l'Algérie (bilan du module)
#  Les autres pays aident-ils vraiment à prévoir l'inflation algérienne ? Huit méthodes, vingt années, et l'année 2026
#  Partie 1 : nombres inventés ; 2 à 6 : données RÉELLES (Banque mondiale ; EIA ; ONS et Banque d'Algérie) ; 7 : tirages à pile ou face
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m8s06.R        toutes les parties (quelques secondes) ;   Rscript tp_m8s06.R 3    une seule partie
# ============================================================================================
invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
f <- function(v, k = 2) sprintf(paste0("%.", k, "f"), ifelse(abs(v) < 0.5 * 10^-k, 0, v))
dire <- function(...) cat(..., "\n", sep = "")
ligne <- function(v, k = 2) paste(f(v, k), collapse = " ")

# Les données : inflation annuelle (89 pays, 1990 à 2025), prix moyen du Brent (1989 à 2025), indice des prix d'Alger (mensuel).
LU <- read.csv("inflation_pays.csv", encoding = "UTF-8", na.strings = ""); LU <- LU[apply(LU[, -(1:2)], 1, max) < 40, ]
CODE <- LU$code; M <- unname(as.matrix(LU[, -(1:2)])); BRENT <- read.csv("brent.csv")$brent
IPC <- read.csv("ipc_alger_2002_2026.csv"); IPC <- setNames(IPC$indice, IPC$date)
ALG <- which(CODE == "DZA"); N <- nrow(M); A <- 17:36  # années prévues : 2006 à 2025 (colonnes 17 à 36)
# Le monde : l'inflation médiane des 89 pays. Le pétrole : la variation du Brent, en logarithme (1990 à 2025).
MONDE <- apply(M, 2, median); PETROLE <- diff(log(BRENT))

# Les moindres carrés : résoudre X'X b = X'y.
regle <- function(X, y) as.vector(solve(crossprod(X), crossprod(X, y)))

# Prévoir l'année t avec les seules années d'avant. « plus » : une information ajoutée, une valeur par année (décalage 1 : on triche, on lit l'année t).
prevoir <- function(t, tous, plus = NULL, decalage = 0) {
  s <- 1:(t - 2); x <- M[, s]; y <- M[, s + 1]; k <- if (is.null(plus)) 1:2 else 1:3; z <- if (is.null(plus)) numeric(36) else plus
  e <- z[s + decalage]; nouveau <- cbind(1, M[, t - 1], z[t - 1 + decalage])[, k]
  if (tous) return(as.vector(nouveau %*% regle(cbind(1, as.vector(x), rep(e, each = N))[, k], as.vector(y))))
  sapply(1:N, function(i) sum(nouveau[i, ] * regle(cbind(1, x[i, ], e)[, k], y[i, ])))
}

# Les huit méthodes.
methodes <- function(t) {
  a <- M[, t - 1]; b <- prevoir(t, FALSE); c <- prevoir(t, TRUE)
  list("répéter l'an dernier" = a, "un modèle par pays" = b, "un modèle pour tous" = c, "moyenne des trois" = (a + b + c) / 3,
       "par pays, avec le monde" = prevoir(t, FALSE, MONDE), "par pays, avec le Brent" = prevoir(t, FALSE, PETROLE),
       "pour tous, avec le monde" = prevoir(t, TRUE, MONDE), "pour tous, avec le Brent" = prevoir(t, TRUE, PETROLE))
}

# Les erreurs absolues : une ligne par année prévue, une colonne par pays.
PREVU <- lapply(A, methodes); NOMS <- names(PREVU[[1]]); REF <- "un modèle par pays"; AUTRES <- setdiff(NOMS, REF)
E <- setNames(lapply(NOMS, function(q) t(sapply(seq_along(A), function(j) abs(PREVU[[j]][[q]] - M[, A[j]])))), NOMS)

# Comparer deux erreurs, année par année : gain moyen, erreur type, nombre d'années gagnées.
comparer <- function(a, b) { d <- a - b; c(mean(d), sd(d) / sqrt(length(d)), sum(d > 0)) }

# Générateur de Park et Miller : x <- 16807 x mod (2^31 - 1) ; dix valeurs jetées.
uniformes <- function(graine, n) {
  x <- graine; u <- numeric(n + 10)
  for (i in seq_len(n + 10)) { x <- (16807 * x) %% 2147483647; u[i] <- x / 2147483647 }
  u[-(1:10)]
}

partie1 <- function() {
  a <- c(2, 1, 3, 2, 2); b <- c(1, 2, 2, 1, 2); g <- comparer(a, b)
  dire("erreurs moyennes : ", f(mean(a), 1), " et ", f(mean(b), 1), " ; écarts : ", ligne(a - b, 0))
  dire("gain ", f(g[1], 1), " ; erreur type ", f(g[2], 1), " ; gain / erreur type ", f(g[1] / g[2], 1), " ; ", g[3], " années sur 5")
  dire("années nécessaires pour arriver à 2 : ", f(5 * (2 * g[2] / g[1])^2, 0))
}

partie2 <- function() {
  dire("erreur moyenne, 2006 à 2025 : 89 pays, Algérie")
  for (q in NOMS) dire(q, " : ", f(mean(E[[q]])), ", ", f(mean(E[[q]][, ALG])))
}

partie3 <- function() {
  dire("Algérie : gain sur « ", REF, " »")
  for (q in AUTRES) {
    g <- comparer(E[[REF]][, ALG], E[[q]][, ALG])
    dire(q, " : ", f(g[1]), " (erreur type ", f(g[2]), "), ", g[3], " années sur 20", if (g[1] > 0.05) paste0(" ; il faudrait ", f(20 * (2 * g[2] / g[1])^2, 0), " années"))
  }
}

# Et si l'on connaissait déjà le monde de l'année à prévoir ? C'est impossible en vrai : c'est une borne, pour savoir ce qu'il y aurait à gagner.
partie4 <- function() {
  S <- t(sapply(A, function(t) abs(prevoir(t, TRUE, MONDE, 1) - M[, t]))); T <- E[["un modèle pour tous"]]; g <- comparer(rowMeans(T), rowMeans(S))
  dire("89 pays : ", f(mean(T)), " sans le monde, ", f(mean(S)), " avec le monde connu d'avance ; gain ", f(g[1]), " (erreur type ", f(g[2]), "), ", sum(colMeans(T) > colMeans(S)), " pays sur ", N)
  C <- c("Italie" = "ITA", "France" = "FRA", "Maroc" = "MAR", "Tunisie" = "TUN", "Algérie" = "DZA")
  for (q in names(C)) { i <- which(CODE == C[[q]]); dire(q, " : ", f(mean(T[, i])), " sans, ", f(mean(S[, i])), " avec") }
}

# Pourquoi « par pays, avec le monde » échoue-t-il en Algérie ? On regarde les coefficients appris, année après année.
partie5 <- function() {
  for (a in c(2006, 2009, 2015, 2025)) {
    t <- a - 1989; s <- 1:(t - 2); n <- c(1, M[ALG, t - 1], MONDE[t - 1])
    b <- regle(cbind(1, M[ALG, s], MONDE[s]), M[ALG, s + 1]); c <- regle(cbind(1, as.vector(M[, s]), rep(MONDE[s], each = N)), as.vector(M[, s + 1]))
    dire(a, " : Algérie seule, monde ", f(b[3]), ", prévu ", f(sum(b * n)), " ; pour tous, monde ", f(c[3]), ", prévu ", f(sum(c * n)), " ; vrai ", f(M[ALG, t]))
  }
  e <- E[["par pays, avec le monde"]][, ALG]; k <- order(-e)[1:4]; dire("plus grandes erreurs : ", paste(2005 + k, f(e[k], 1), collapse = ", "))
}

# L'année 2026 : les prévisions faites avec les données de 1990 à 2025, puis dix mois d'indice.
partie6 <- function() {
  moy <- function(a, m) mean(IPC[sprintf("%d-%02d", a, m)]); P <- methodes(37); m <- 1:12
  dire("indice d'Alger, moyenne annuelle : 2024 ", f(100 * (moy(2024, m) / moy(2023, m) - 1)), ", 2025 ", f(100 * (moy(2025, m) / moy(2024, m) - 1)), " ; Banque mondiale : ", ligne(M[ALG, 35:36]))
  for (q in NOMS) dire("2026, ", q, " : ", f(P[[q]][ALG]))
  vu <- 100 * (moy(2026, 1:10) / moy(2025, 1:10) - 1); e <- sort(E[["un modèle pour tous"]][, ALG])
  dire("dix premiers mois de 2026, sur les mêmes mois de 2025 : ", f(vu), " ; erreur du modèle pour tous : ", f(vu - P[["un modèle pour tous"]][ALG]))
  dire("erreurs passées du modèle pour tous, Algérie : médiane ", f(median(e)), ", les quatre plus grandes ", ligne(e[17:20]))
}

# Et si les deux méthodes se valaient ? Le signe de chaque écart serait tiré à pile ou face. On garde, à chaque tirage, la meilleure des sept.
partie7 <- function() {
  U <- matrix(ifelse(uniformes(860731, 20 * 5000) < 0.5, -1, 1), 5000, byrow = TRUE); C <- list("Algérie" = function(e) e[, ALG], "89 pays" = rowMeans)
  for (nom in names(C)) {
    D <- sapply(AUTRES, function(q) C[[nom]](E[[REF]]) - C[[nom]](E[[q]])); g <- colMeans(D); h <- U %*% D / 20; k <- which.max(g)
    dire(nom, ", meilleure méthode : ", AUTRES[k], ", gain ", f(g[k], 3), " ; le hasard fait aussi bien, pour elle seule ", f(100 * mean(h[, k] >= g[k]), 0), " % des tirages, pour la meilleure des sept ", f(100 * mean(apply(h, 1, max) >= g[k]), 0), " %")
  }
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
