# ============================================================================================
#  Module 10, séance 10.6 — Un mémoire que l'on peut refaire
#  Une moyenne qui oublie des lignes, l'empreinte d'un fichier, vingt graines, la fiche d'un modèle, un texte contrôlé, la prévision gelée de 2027
#  Partie 1 : nombres inventés ; 2 à 6 : prix d'Alger et crédits RÉELS (crédits : pays et date non documentés) ; 7 : prévision figée le 23 décembre 2026
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m10s06.R        toutes les parties (une dizaine de secondes) ;   Rscript tp_m10s06.R 5    une seule partie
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

# Les crédits de la séance 6.5, dans un ordre tiré au sort : quinze variables, le défaut de paiement, la situation familiale.
credits <- function(graine = 6500) {
  C <- read.csv("credit.csv"); nombre <- function(k) { v <- C[[k]]; s <- sort(v); ifelse(is.na(v), s[(length(s) - 1) %/% 2 + 1], v) }; oui <- function(k, w) as.numeric(C[[k]] == w)
  X <- cbind(nombre("seniority"), nombre("time"), nombre("age"), nombre("expenses"), nombre("income"), as.numeric(is.na(C$income)), log(1 + nombre("assets")), log(1 + nombre("debt")),
             nombre("amount"), nombre("amount") / nombre("price"), oui("records", "yes"), oui("job", "fixed"), oui("job", "partime"), oui("home", "owner"), oui("marital", "married")); X[is.na(X)] <- 0
  o <- order(uniformes(graine, nrow(C))); famille <- ifelse(C$marital %in% "single", "célibataire", ifelse(C$marital %in% "married", "marié", "autre"))
  list(X = X[o, ], y = (C$status == "bad")[o], g = famille[o])
}

# Réduire : moyenne 0 et écart type 1, mesurés sur A.
reduire <- function(A, B) { m <- colMeans(A); s <- sqrt(colMeans(sweep(A, 2, m)^2)); sweep(sweep(B, 2, m), 2, s, "/") }

# Le logit ; « prudence » : une pénalité qui empêche les coefficients de grandir (séance 2.4). Presque nulle par défaut.
logit <- function(X, y, prudence = 0.01) {
  G <- cbind(1, X); w <- numeric(ncol(G)); K <- diag(c(1e-6, rep(prudence, ncol(X))))
  for (i in 1:40) { p <- as.vector(1 / (1 + exp(-G %*% w))); w <- w + as.vector(solve(crossprod(G * (p * (1 - p)), G) + K, crossprod(G, y - p) - K %*% w)) }
  w
}
chance <- function(w, X) as.vector(1 / (1 + exp(-(w[1] + X %*% w[-1]))))

# L'aire (séance 9.2) : un mauvais payeur a-t-il un score plus haut qu'un bon ?
aire <- function(s, y) { b <- sort(s[!y]); mean(findInterval(s[y], b, left.open = TRUE) + findInterval(s[y], b)) / (2 * length(b)) }

D <- credits(); X <- D$X; MAUVAIS <- D$y; FAMILLE <- D$g
APP <- 1:3200; EXA <- 3201:nrow(X)  # 3 200 dossiers pour apprendre, 1 254 pour l'examen
SEUIL <- 0.3  # on refuse au-dessus (séance 10.3)

# L'empreinte d'un fichier : tous ses octets, lus dans l'ordre, réduits à un seul nombre. Et l'empreinte MD5, que tous les ordinateurs savent calculer.
empreinte <- function(octets) { h <- 0; for (b in as.integer(octets)) h <- (h * 256 + b) %% 2147483647; h }
lire <- function(fichier) readBin(fichier, "raw", file.size(fichier))
md5 <- function(fichier) unname(tools::md5sum(fichier))

# Un petit réseau : 15 variables, 4 neurones, une chance de défaut. La graine choisit les poids de départ, et rien d'autre.
reseau <- function(A, y, B, graine, tours = 300, pas = 0.5) {
  n <- nrow(A); d <- ncol(A); W <- 0.5 * normales(uniformes(graine, 4 * d + 4 + 4)); U <- en_lignes(W[1:(4 * d)], d, 4); v <- W[4 * d + 1:4]; b <- numeric(4); c <- 0
  plus <- function(M, b) sweep(M, 2, b, "+")
  for (i in 1:tours) {
    Z <- tanh(plus(A %*% U, b)); r <- (as.vector(1 / (1 + exp(-(Z %*% v + c)))) - y) / n; G <- outer(r, v) * (1 - Z^2)
    U <- U - pas * crossprod(A, G); b <- b - pas * colSums(G); v <- v - pas * as.vector(crossprod(Z, r)); c <- c - pas * sum(r)
  }
  as.vector(1 / (1 + exp(-(tanh(plus(B %*% U, b)) %*% v + c))))
}

# Tous les résultats du petit mémoire, calculés une seule fois, dans un seul endroit.
resultats <- function() {
  y <- MAUVAIS[EXA]; g <- FAMILLE[EXA]; p <- chance(logit(reduire(X[APP, ], X[APP, ]), MAUVAIS[APP] * 1), reduire(X[APP, ], X[EXA, ])); r <- p > SEUIL
  bon <- function(n) 100 * mean(r[g == n & !y])
  list(dossiers = c(nrow(X), 0), examen = c(length(y), 0), aire = c(aire(p, y), 3), refus = c(100 * mean(r), 1), bons_celib = c(bon("célibataire"), 1), bons_maries = c(bon("marié"), 1))
}
ecrit <- function(t) f(t[1], t[2])

# À la main : une moyenne qui oublie trois lignes, puis une petite empreinte.
partie1 <- function() {
  c <- c(-2, 1, -3, 2, 0, 5, 4, 3); dire("croissance de 8 pays : ", ligne(c, 0), " ; moyenne des 5 premières lignes ", f(mean(c[1:5])), " ; moyenne des 8 lignes ", f(mean(c)))
  for (v in list(c(12, 7, 30, 5), c(7, 12, 30, 5), c(12, 7, 80, 5))) dire("fichier ", ligne(v, 0), " : empreinte ", sum(1:4 * v) %% 97)
}

# Deux vrais fichiers, puis une faute de frappe : 310.60 devient 301.60.
partie2 <- function() {
  for (n in c("ipc_alger_2002_2026.csv", "credit.csv")) { o <- lire(n); dire(n, " : ", length(o), " octets, empreinte ", f(empreinte(o), 0), ", MD5 ", md5(n)) }
  o <- rawToChar(lire("ipc_alger_2002_2026.csv")); T <- list("vrai fichier" = o, "avec la faute" = sub("310.60", "301.60", o, fixed = TRUE))
  for (n in names(T)) { v <- read.csv(text = T[[n]])$indice; k <- length(v); dire(n, " : empreinte ", f(empreinte(charToRaw(T[[n]])), 0), " ; hausse des prix sur douze mois, octobre 2026 : ", f(100 * (v[k] / v[k - 12] - 1)), " %") }
}

# Le même programme, les mêmes données, vingt graines.
partie3 <- function() {
  A <- reduire(X[APP, ], X[APP, ]); B <- reduire(X[APP, ], X[EXA, ]); y <- MAUVAIS[EXA]; un <- function(g) aire(reseau(A, MAUVAIS[APP] * 1, B, g), y); a <- sapply(1060 + 97 * (0:19), un); l <- resultats()$aire
  dire("aire de vingt réseaux : moyenne ", f(mean(a), 3), ", écart type ", f(sqrt(mean((a - mean(a))^2)), 3), ", de ", f(min(a), 3), " à ", f(max(a), 3))
  dire("la même graine, deux fois : ", f(un(1060), 6), " et ", f(un(1060), 6))
  dire("le logit, qui n'a pas de graine : ", ecrit(l), " ; réseaux au-dessus : ", sum(a > l[1]), " sur 20")
}

# Pour un ordinateur, l'ordre des additions compte un peu.
partie4 <- function() {
  a <- (0.1 + 0.2) + 0.3; b <- 0.1 + (0.2 + 0.3); on <- function(x) if (x) "oui" else "non"
  dire("(0.1 + 0.2) + 0.3 = ", f(a, 17)); dire("0.1 + (0.2 + 0.3) = ", f(b, 17))
  dire("égaux exactement : ", on(a == b), " ; égaux à un milliardième près : ", on(abs(a - b) < 1e-9))
}

# La fiche d'identité du modèle, écrite par le programme : aucun nombre n'est recopié.
partie5 <- function() {
  r <- lapply(resultats(), ecrit)
  dire("NOM            score de crédit, logit à 15 variables, séance 6.5")
  dire("USAGE          exercice de cours ; aider une personne à lire un dossier")
  dire("INTERDIT       décider seul ; servir en Algérie ; servir pour un autre type de crédit")
  dire("DONNÉES        credit.csv, ", r$dossiers, " dossiers accordés ; pays, date et banque inconnus ; empreinte ", f(empreinte(lire("credit.csv")), 0))
  dire("EXAMEN         ", r$examen, " dossiers jamais appris, mais déjà regardés dans d'autres séances ; aire ", r$aire)
  dire("DÉCISION       refus au-dessus de ", f(100 * SEUIL, 0), " % ; ", r$refus, " % de refus ; coûts supposés 3 et 7")
  dire("PAR GROUPE     bons payeurs refusés : célibataires ", r$bons_celib, " %, mariés ", r$bons_maries, " %")
  dire("SURVEILLANCE   alarme de Page sur les défauts constatés, marge 0.5, seuil 4")
  dire("LIMITES        dossiers refusés absents ; coûts inventés ; aucune garantie après la date des données")
}

# Un texte à trous, rempli par le programme ; puis un texte recopié à la main, contrôlé par le programme.
MODELE <- "Nous étudions {dossiers} crédits. Sur {examen} dossiers jamais appris, l'aire est de {aire}. La banque refuserait {refus} % des dossiers, dont {bons_celib} % des bons payeurs célibataires et {bons_maries} % des bons payeurs mariés."
RECOPIE <- "Nous étudions 4454 crédits. Sur 1254 dossiers jamais appris, l'aire est de 0.854. La banque refuserait 36.7 % des dossiers, dont 35.8 % des bons payeurs célibataires et 19.8 % des bons payeurs mariés."
partie6 <- function() {
  r <- lapply(resultats(), ecrit); t <- MODELE; for (k in names(r)) t <- sub(paste0("{", k, "}"), r[[k]], t, fixed = TRUE); dire(t)
  lus <- regmatches(RECOPIE, gregexpr("[0-9]+(\\.[0-9]+)?", RECOPIE))[[1]]
  for (i in seq_along(r)) dire(names(r)[i], " : écrit ", lus[i], ", calculé ", r[[i]], " : ", if (lus[i] == r[[i]]) "juste" else "FAUX")
}

# La prévision de 2027, figée : le sceau, puis la règle pour la juger.
partie7 <- function() {
  n <- "previsions_figees_2027.csv"; dire("empreinte MD5 du fichier figé : ", md5(n), " ; empreinte ", f(empreinte(lire(n)), 0))
  L <- read.csv(n, colClasses = "character", encoding = "UTF-8"); L <- L[L$modele == "mélange", ]
  for (i in 1:4) dire(L$mesure[i], " : ", L$q500[i], " %, de ", L$q100[i], " à ", L$q900[i], " avec 80 chances sur 100")
  n <- nrow(L) - 2; dire(n, " mois à juger ; on attend ", f(0.8 * n, 1), " mois dans l'intervalle")
  for (k in 7:9) dire(k, " mois ou moins : ", f(100 * pbinom(k, n, 0.8), 1), " % de chances si la promesse est vraie ; ", f(100 * pbinom(k, n, 0.5), 1), " % si l'intervalle ne couvre que la moitié des mois")
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
