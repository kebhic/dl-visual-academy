# ============================================================================================
#  Module 7, séance 7.5 — L'Algérie la nuit
#  Une belle image n'est pas une mesure ; puis la lumière de 69 wilayas, chaque année de 2012 à 2025, vue par un satellite
#  Partie 1 : nombres inventés ; 2 : image RÉELLE de la NASA ; 3 à 7 : mesures RÉELLES (NASA Black Marble, calcul par wilaya de data-dz)
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m7s05.R        toutes les parties (quelques secondes) ;   Rscript tp_m7s05.R 4    une seule partie
# ============================================================================================
invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
f <- function(v, k = 2) sprintf(paste0("%.", k, "f"), ifelse(abs(v) < 0.5 * 10^-k, 0, v))
dire <- function(...) cat(..., "\n", sep = "")
ligne <- function(v, k = 2) paste(f(v, k), collapse = " ")

# Le contraste d'un point : sa valeur, moins la moyenne de ses voisins (à r points au plus). Au bord, on répète la dernière ligne.
contraste <- function(X, r = 2) {
  n <- nrow(X); p <- ncol(X); S <- matrix(0, n, p); borne <- function(i, m) pmin(pmax(i, 1), m)
  for (a in -r:r) for (b in -r:r) S <- S + X[borne(seq_len(n) + a, n), borne(seq_len(p) + b, p)]
  X - (S - X) / ((2 * r + 1)^2 - 1)
}

# L'image de la NASA, en trois couleurs : un point tous les 10 km environ. « algerie » vaut 1 à l'intérieur du pays.
lire_image <- function() {
  L <- read.csv("nuit_algerie.csv"); n <- length(unique(L$latitude)); tab <- function(v) matrix(v, n, byrow = TRUE)
  list(rouge = tab(L$rouge), clarte = tab(0.299 * L$rouge + 0.587 * L$vert + 0.114 * L$bleu), dz = tab(L$algerie) == 1, nord = tab(L$latitude) > 34)
}

# Les mesures : une ligne par wilaya, une colonne par année. HAB : zones habitées ; VIDE : zones sans habitants (torchères, sites isolés).
D <- read.csv("lumieres_wilayas.csv"); AN <- 2012:2025; NOM <- D$wilaya[D$annee == 2012]
HAB <- matrix(D$habitee, 69); VIDE <- matrix(D$vide, 69); rownames(HAB) <- rownames(VIDE) <- NOM; colnames(HAB) <- colnames(VIDE) <- AN

# Une droite et l'erreur type de sa pente (robuste : chaque wilaya a sa propre variance).
pente <- function(x, y) { b <- cov(x, y) / var(x); a <- mean(y) - b * mean(x); d <- x - mean(x); c(a, b, sqrt(sum(d^2 * (y - a - b * x)^2) * length(x) / (length(x) - 2)) / sum(d^2)) }

# À la main : une ville sur du sable sombre, puis du sable clair ; et la lumière totale de trois cellules.
partie1 <- function() {
  V <- matrix(40, 3, 3); V[2, 2] <- 90; S <- matrix(90, 3, 3)
  dire("ville : point ", V[2, 2], ", voisins ", V[1, 1], ", contraste ", f(contraste(V, 1)[2, 2], 0), " ; sable clair : point ", S[2, 2], ", voisins ", S[1, 1], ", contraste ", f(contraste(S, 1)[2, 2], 0))
  r <- c(25, 4, 0.5); dire("lumière de trois cellules de 0.2 km2 : ", ligne(r * 0.2, 1), " ; total ", f(sum(r * 0.2), 1), " ; surface éclairée ", f(0.2 * sum(r >= 1), 1), " km2")
}

# L'image : où est la clarté ? Et où sont les lumières, si l'on cherche des points plus rouges que leurs voisins ?
partie2 <- function() {
  I <- lire_image(); N <- I$dz & I$nord; S <- I$dz & !I$nord; dire(nrow(I$rouge), " x ", ncol(I$rouge), " points, dont ", sum(I$dz), " en Algérie ; nord (au-dessus de 34 degrés) : ", f(100 * sum(N) / sum(I$dz), 1), " % de la surface")
  dire("clarté moyenne : nord ", f(mean(I$clarte[N]), 1), ", sud ", f(mean(I$clarte[S]), 1), " ; part de la clarté totale au sud : ", f(100 * sum(I$clarte[S]) / sum(I$clarte[I$dz]), 1), " %")
  K <- contraste(I$rouge); for (t in c(10, 20, 30)) dire("contraste du rouge au-dessus de ", t, " : ", sum(I$dz & K > t), " points, dont ", f(100 * sum(N & K > t) / sum(I$dz & K > t), 0), " % au nord")
}

# Le pays entier, année par année.
partie3 <- function() {
  h <- colSums(HAB); v <- colSums(VIDE); g <- 100 * (h[-1] / h[-14] - 1)
  dire("zones habitées, en milliers : ", ligne(h / 1000, 1)); dire("zones sans habitants, en milliers : ", ligne(v / 1000, 1)); dire("croissance annuelle des zones habitées, en % : ", ligne(g, 1))
  dire("2012 à 2025 : zones habitées ", f(100 * (h[14] / h[1] - 1), 1), " %, soit ", f(100 * ((h[14] / h[1])^(1 / 13) - 1), 1), " % par an ; zones sans habitants ", f(100 * (v[14] / v[1] - 1), 1), " %")
}

# Les wilayas en 2025 : le classement, la concentration, et Béjaïa.
partie4 <- function() {
  x <- HAB[, 14]; o <- order(-x); dire("zones habitées, les dix premières : ", paste(NOM[o[1:10]], f(100 * x[o[1:10]] / sum(x), 1), collapse = ", ")); dire("part des dix premières : ", f(100 * sum(x[o[1:10]]) / sum(x), 1), " %, contre ", f(100 * sum(sort(HAB[, 1], decreasing = TRUE)[1:10]) / sum(HAB[, 1]), 1), " % en 2012")
  b <- "Béjaïa"; dire(b, " : rang ", rank(-x)[[b]], " en 2025, ", rank(-HAB[, 1])[[b]], " en 2012 ; croissance ", f(100 * (HAB[b, 14] / HAB[b, 1] - 1), 0), " %")
  y <- x + VIDE[, 14]; o <- order(-y); dire("avec les zones sans habitants, les cinq premières : ", paste(NOM[o[1:5]], f(100 * y[o[1:5]] / sum(y), 1), collapse = ", "))
}

# La lumière sans habitants : où est-elle ?
partie5 <- function() {
  v <- VIDE[, 14]; o <- order(-v); dire("part dans la lumière du pays : ", f(100 * sum(VIDE[, 1]) / sum(HAB[, 1] + VIDE[, 1]), 1), " % en 2012, ", f(100 * sum(v) / sum(HAB[, 14] + v), 1), " % en 2025"); dire("les cinq premières wilayas : ", paste(NOM[o[1:5]], f(100 * v[o[1:5]] / sum(v), 1), collapse = ", "))
  w <- c("Ouargla", "Illizi"); dire("Ouargla et Illizi : ", f(100 * sum(v[w]) / sum(v), 1), " % en 2025, ", f(100 * sum(VIDE[w, 1]) / sum(VIDE[, 1]), 1), " % en 2012"); for (n in w) dire(n, ", zones sans habitants, en milliers : ", ligne(VIDE[n, ] / 1000, 1))
}

# Les wilayas sombres rattrapent-elles les autres ? Croissance annuelle moyenne contre lumière de départ, en logarithmes.
partie6 <- function() {
  x <- log(HAB[, 1]); y <- 100 * (log(HAB[, 14]) - x) / 13; q <- HAB[, 14] / HAB[, 1]; o <- order(-q)
  dire("lumière multipliée par : ", paste(NOM[o[1:4]], f(q[o[1:4]], 1), collapse = ", "), " ... ", paste(NOM[o[66:69]], f(q[o[66:69]], 1), collapse = ", "))
  b <- pente(x, y); dire("croissance selon le log de la lumière de 2012 : constante ", f(b[1]), ", pente ", f(b[2]), " ; erreur type ", f(b[3]), " ; R2 ", f(cor(x, y)^2)); dire("deux fois plus de lumière au départ : ", f(b[2] * log(2)), " point de croissance par an")
  z <- 100 * (log(HAB[, 14]) - log(HAB[, 2])) / 12; b <- pente(x, z); dire("départ 2012, croissance mesurée de 2013 à 2025 : pente ", f(b[2]), ", erreur type ", f(b[3])); k <- !(NOM %in% c("Ouargla", "Illizi")); b <- pente(x[k], y[k]); dire("sans Ouargla ni Illizi : pente ", f(b[2]), ", erreur type ", f(b[3]))
  dire("écart type du log de la lumière : ", f(sd(x)), " en 2012, ", f(sd(log(HAB[, 14]))), " en 2025")
}

# Prévoir la lumière d'une wilaya un an à l'avance, de 2018 à 2025. Erreur en % (écart des logarithmes).
partie7 <- function() {
  L <- log(HAB); E <- NULL
  for (t in 7:14) { g <- L[, 2:(t - 1)] - L[, 1:(t - 2)]; s <- rowMeans(g); m <- mean(g); E <- rbind(E, cbind(t, 100 * abs(L[, t] - (L[, t - 1] + cbind(0, s, m, (s + m) / 2))))) }
  noms <- c("comme l'an dernier", "sa propre croissance passée", "la croissance passée de toutes", "moyenne des deux"); A <- sapply(2:5, function(j) tapply(E[, j], E[, 1], mean))
  for (j in 1:4) { d <- A[, j] - A[, 1]; dire(noms[j], " : erreur moyenne ", f(mean(A[, j])), " %", if (j > 1) paste0(" ; écart ", f(mean(d)), ", erreur type par année ", f(sd(d) / sqrt(8)))) }
  dire("erreur par année, comme l'an dernier : ", ligne(A[, 1], 1))
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
