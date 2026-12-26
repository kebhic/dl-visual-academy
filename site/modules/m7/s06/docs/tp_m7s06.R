# ============================================================================================
#  Module 7, séance 7.6 — La lumière mesure-t-elle l'activité ?
#  La lumière de la nuit, comparée au PIB, à l'électricité, au gaz brûlé et aux habitants
#  Partie 1 : nombres inventés ; 2 à 7 : données RÉELLES (NASA et data-dz, Banque mondiale, Ember, Global Carbon Budget, WorldPop, recensement de 2008)
#  Hicham Kebieche — Université de Béjaïa          R de base, aucune bibliothèque
#  Rscript tp_m7s06.R        toutes les parties (une seconde) ;   Rscript tp_m7s06.R 5    une seule partie
# ============================================================================================
invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
f <- function(v, k = 2) sprintf(paste0("%.", k, "f"), ifelse(abs(v) < 0.5 * 10^-k, 0, v))
dire <- function(...) cat(..., "\n", sep = "")
ligne <- function(v, k = 2) paste(f(v, k), collapse = " ")

# Les données : HAB et VIDE (lumière des 69 wilayas, zones habitées et zones sans habitants), P (le pays, par année), W (les habitants).
D <- read.csv("lumieres_wilayas.csv"); P <- read.csv("pays.csv"); W <- read.csv("habitants.csv"); NOM <- W$wilaya
HAB <- matrix(D$habitee, 69); VIDE <- matrix(D$vide, 69); LUM <- colSums(HAB) / 1000

# La croissance annuelle, en % (différence des logarithmes) ; et l'intervalle à 95 % d'une corrélation (formule de Fisher).
croit <- function(x) 100 * diff(log(x))
intervalle <- function(r, n) tanh(atanh(r) + c(-1.96, 1.96) / sqrt(n - 3))
corr <- function(nom, x, y) { r <- cor(x, y); dire(nom, " : corrélation ", f(r), " ; intervalle ", paste(f(intervalle(r, length(x))), collapse = " à "), " (", length(x), " points)") }

# Une droite : constante, pente, erreur type robuste de la pente, R2.
droite <- function(x, y) {
  d <- x - mean(x); b <- sum(d * y) / sum(d^2); a <- mean(y) - b * mean(x); n <- length(x)
  c(a, b, sqrt(sum(d^2 * (y - a - b * x)^2) * n / (n - 2)) / sum(d^2), cor(x, y)^2)
}

# À la main : une corrélation de trois points ; puis deux mesures bruitées de la même croissance, et leur meilleure moyenne.
partie1 <- function() {
  g <- c(1, 2, 3); l <- c(2, 3, 7); dire("PIB 1 2 3, lumière 2 3 7 : somme des produits ", f(sum((g - 2) * (l - 4)), 0), ", corrélation ", f(cor(g, l), 3), ", pente ", f(droite(g, l)[2], 1))
  v <- c(1, 4); w <- (1 / v) / sum(1 / v); dire("deux mesures, 3 et 5, de variances 1 et 4 : poids ", ligne(w, 1), " ; moyenne ", f(sum(w * c(3, 5)), 1), " ; variance ", f(sum(w^2 * v), 1))
}

# Les niveaux : tout ce qui monte se ressemble.
partie2 <- function() {
  l <- log(LUM); g <- log(P$pib); e <- log(P$electricite); k <- !is.na(e)
  dire("lumière et PIB : ", f(cor(l, g), 3), " ; lumière et électricité : ", f(cor(l[k], e[k]), 3), " ; lumière et numéro de l'année : ", f(cor(l, P$annee), 3))
  dire("2012 à 2025 : lumière ", f(100 * (LUM[14] / LUM[1] - 1), 1), " %, PIB ", f(100 * (P$pib[14] / P$pib[1] - 1), 1), " % ; rapport des croissances ", f((l[14] - l[1]) / (g[14] - g[1])))
}

# Les croissances : les bonnes années de l'une sont-elles les bonnes années de l'autre ?
partie3 <- function() {
  l <- croit(LUM); g <- croit(P$pib); e <- croit(P$electricite); k <- !is.na(e); s <- P$annee[-1] != 2020
  dire("lumière : ", ligne(l, 1)); dire("PIB : ", ligne(g, 1)); dire("électricité, jusqu'en 2024 : ", ligne(e[k], 1))
  corr("lumière et PIB", l, g); corr("lumière et PIB, sans 2020", l[s], g[s]); corr("lumière et électricité", l[k], e[k]); corr("électricité et PIB", e[k], g[k])
  b <- droite(g, l); dire("un point de PIB en plus : ", f(b[2]), " point de lumière (erreur type ", f(b[3]), ") ; R2 ", f(b[4]))
}

# Le gaz brûlé : la lumière sans habitants suit-elle les émissions des torchères ?
partie4 <- function() {
  v <- colSums(VIDE) / 1000; t <- P$torchage
  dire("lumière sans habitants : ", ligne(v, 1)); dire("CO2 des torchères, en millions de tonnes : ", ligne(t, 1))
  corr("niveaux", log(v), log(t)); corr("croissances", croit(v), croit(t))
}

# Les wilayas : la lumière suit-elle les habitants ? En 2025 avec WorldPop ; en 2012 avec le recensement de 2008, sur les 48 anciennes wilayas.
partie5 <- function() {
  y <- log(HAB[, 14]); x <- log(W$population_2025); b <- droite(x, y); q <- exp(y - b[1] - b[2] * x); o <- order(-q)
  dire("69 wilayas, 2025 : dix fois plus d'habitants, lumière multipliée par ", f(10^b[2], 1), " ; pente ", f(b[2]), " (erreur type ", f(b[3]), ") ; R2 ", f(b[4]))
  s <- !NOM %in% c("Ouargla", "Illizi"); b <- droite(x[s], y[s]); dire("sans Ouargla ni Illizi : pente ", f(b[2]), " (erreur type ", f(b[3]), ") ; R2 ", f(b[4]))
  dire("lumière observée / lumière attendue : ", paste(NOM[o[1:4]], f(q[o[1:4]], 1), collapse = ", "), " ... ", paste(NOM[o[66:69]], f(q[o[66:69]], 1), collapse = ", "))
  z <- 1000 * HAB[, 14] / W$population_2025; dire("lumière pour 1000 habitants : médiane ", f(median(z), 1), " ; Béjaïa ", f(z[NOM == "Béjaïa"], 1), ", Alger ", f(z[NOM == "Alger"], 1), ", Ouargla ", f(z[NOM == "Ouargla"], 1), ", Illizi ", f(z[NOM == "Illizi"], 1))
  h <- log(as.vector(tapply(HAB[, 1], W$mere_48, sum))); r <- log(W$recensement_2008[1:48]); b <- droite(r, h); s <- !NOM[1:48] %in% c("Ouargla", "Illizi"); c <- droite(r[s], h[s])
  dire("48 wilayas, lumière de 2012 et recensement de 2008 : pente ", f(b[2]), " (", f(b[3]), "), R2 ", f(b[4]), " ; sans Ouargla ni Illizi : pente ", f(c[2]), " (", f(c[3]), "), R2 ", f(c[4]))
}

# Deux mesures valent mieux qu'une ? Le poids du PIB officiel dans la meilleure moyenne, selon la confiance qu'on lui donne.
partie6 <- function() {
  g <- croit(P$pib); l <- croit(LUM); r2 <- cor(g, l)^2; b <- droite(l, g); a <- b[1] + b[2] * l
  dire("croissance du PIB lue dans la lumière : ", ligne(a, 1), " ; R2 ", f(r2))
  for (phi in c(1, 0.9, 0.7, 0.5)) { w <- (phi - r2) / (1 - r2); dire("confiance ", f(phi, 1), " : poids du PIB officiel ", f(w), ", de la lumière ", f(1 - w), " ; croissance de 2025 : ", f(w * g[13] + (1 - w) * a[13], 1), " %") }
}

# La lumière de l'année aide-t-elle à deviner la croissance du PIB ? De 2018 à 2025, chaque droite n'utilise que les années passées.
partie7 <- function() {
  g <- croit(P$pib); l <- croit(LUM); E <- NULL
  for (t in 6:13) { b <- droite(l[1:(t - 1)], g[1:(t - 1)]); E <- rbind(E, abs(g[t] - c(mean(g[1:(t - 1)]), g[t - 1], b[1] + b[2] * l[t]))) }
  noms <- c("la moyenne du passé", "comme l'an dernier", "avec la lumière de l'année"); s <- (2018:2025) != 2020
  for (j in 1:3) { d <- E[, j] - E[, 1]; dire(noms[j], " : erreur ", f(mean(E[, j])), " point", if (j > 1) paste0(" ; écart ", f(mean(d)), ", erreur type ", f(sd(d) / sqrt(8))), " ; sans 2020 : ", f(mean(E[s, j]))) }
  dire("erreur par année, avec la lumière : ", ligne(E[, 3], 1)); dire("erreur par année, la moyenne : ", ligne(E[, 1], 1))
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
