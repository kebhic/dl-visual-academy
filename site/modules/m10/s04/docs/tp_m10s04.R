# ============================================================================================
#  Module 10, séance 10.4 — Combien coûte une erreur ?
#  Une prévision pour décider : coûts inégaux, règle de la part, 197 essais avec les prix d'Alger, puis un an et le dollar
#  Partie 1 : nombres inventés ; 2 : tirages au hasard ; 3 à 7 : prix d'Alger et cours du dollar RÉELS, coûts INVENTÉS
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m10s04.R        toutes les parties (quelques secondes) ;   Rscript tp_m10s04.R 4    une seule partie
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

# Le coût d'une décision q quand le résultat est y : « manque » par point qui manque, « trop » par point de trop.
cout <- function(y, q, manque, trop) ifelse(y > q, manque * (y - q), trop * (q - y))

# La règle : la plus petite valeur qui couvre au moins la part manque / (manque + trop) des cas.
regle <- function(v, manque, trop) sort(v)[ceiling(length(v) * manque / (manque + trop) - 1e-9)]

# Les prix de la consommation à Alger et le cours du dollar, en fin de mois.
lire <- function(fichier, colonne) { L <- read.csv(fichier); L <- L[!is.na(L[[colonne]]), ]; list(L$date, L[[colonne]]) }
A <- lire("ipc_alger_2002_2026.csv", "indice"); DATES <- A[[1]]; PRIX <- A[[2]]
DOLLAR <- lire("monnaie_change_2001_2026.csv", "usd")[[2]]

# Au mois o : le centre = moyenne des hausses passées sur h mois (des mêmes mois de l'année, si saison) ; seulement ce que l'on sait au mois o.
centres <- function(p, h, saison = TRUE) {
  n <- length(p); H <- 100 * (c(p[-(1:h)], rep(NA, h)) / p - 1)
  C <- sapply(1:n, function(o) {
    s <- seq_len(max(0, o - h)); if (saison) s <- s[(o - s) %% 12 == 0]
    if (length(s) >= (if (saison) 3 else 24)) mean(H[s]) else NA
  })
  list(H = H, C = C)
}

# Les surprises (hausse - centre) connues au mois o.
surprises <- function(L, h, o) { e <- (L$H - L$C)[seq_len(max(0, o - h))]; e[!is.na(e)] }

# L'essai : à chaque mois, donner le centre, ou le centre corrigé par la règle ; puis comparer à la vraie hausse. Au moins 60 surprises connues.
essai <- function(p, h, manque, trop, saison = TRUE) {
  L <- centres(p, h, saison); o <- Filter(function(o) length(surprises(L, h, o)) >= 60, 1:(length(p) - h))
  list(o = o, y = L$H[o], c = L$C[o], q = sapply(o, function(i) L$C[i] + regle(surprises(L, h, i), manque, trop)))
}

# Une moyenne et son erreur type, quand les périodes se chevauchent (Newey et West, m retards).
erreur_type <- function(d, m) {
  n <- length(d); x <- d - mean(d); v <- sum(x^2)
  for (k in 1:m) v <- v + 2 * (1 - k / (m + 1)) * sum(x[-(1:k)] * x[1:(n - k)])
  sqrt(v) / n
}

bilan <- function(nom, E, manque, trop, h) {
  a <- cout(E$y, E$c, manque, trop); b <- cout(E$y, E$q, manque, trop); d <- a - b
  dire(nom, " : ", length(d), " essais ; coût ", f(mean(a)), " avec le centre, ", f(mean(b)), " avec la règle ; gain ", f(100 * mean(d) / mean(a), 0), " % ; gain / erreur type ", f(mean(d) / erreur_type(d, 2 * h), 1), " ; couvert ", f(100 * mean(E$y <= E$q), 0), " % (visé ", f(100 * manque / (manque + trop), 0), " %)")
}

# À la main : cinq hausses possibles, une chance sur cinq chacune ; il manque un point : 3 ; un point de trop : 1.
partie1 <- function() {
  y <- 0:4; for (q in 0:4) { c <- cout(y, q, 3, 1); dire("budget prévu pour ", q, " % : coûts ", ligne(c, 0), " ; moyenne ", f(mean(c), 1)) }
  dire("la règle : 3 / (3 + 1) = 75 % des cas, soit la 4e valeur sur 5 : ", f(regle(y, 3, 1), 0), " %")
}

# 10 001 tirages d'une loi penchée à droite : quel nombre coûte le moins, selon la façon de compter l'erreur ?
partie2 <- function() {
  y <- exp(normales(uniformes(1040, 10002))[1:10001]); G <- (0:500) / 100
  montrer <- function(nom, c, v) dire(nom, " : meilleur nombre ", f(G[which.min(sapply(G, function(q) mean(c(q))))]), " ; calcul direct ", f(v))
  montrer("erreur au carré", function(q) (y - q)^2, mean(y)); montrer("erreur simple", function(q) abs(y - q), regle(y, 1, 1))
  montrer("3 pour 1", function(q) cout(y, q, 3, 1), regle(y, 3, 1)); montrer("1 pour 3", function(q) cout(y, q, 1, 3), regle(y, 1, 3))
}

# Aujourd'hui, octobre 2026 : quelle hausse des prix prévoir pour les trois mois qui viennent ?
partie3 <- function() {
  L <- centres(PRIX, 3); o <- length(PRIX); e <- surprises(L, 3, o)
  dire(DATES[o], " : hausse moyenne sur trois mois, aux mêmes mois : ", f(L$C[o]), " % ; ", length(e), " surprises connues, moyenne ", f(mean(e)), ", écart type ", f(sqrt(mean((e - mean(e))^2))))
  for (k in list(c(1, 3), c(1, 1), c(3, 1), c(9, 1))) { r <- regle(e, k[1], k[2]); dire("manque ", k[1], ", trop ", k[2], " : part ", f(100 * k[1] / sum(k), 0), " % ; correction ", f(r), " ; nombre à donner ", f(L$C[o] + r), " %") }
}

# L'essai avec le passé : trois mois à l'avance, sans jamais regarder l'avenir.
partie4 <- function() for (k in list(c(1, 1), c(3, 1), c(5, 1), c(9, 1), c(1, 3))) {
  E <- essai(PRIX, 3, k[1], k[2])
  if (all(k == 1)) dire("premier essai ", DATES[E$o[1]], ", dernier ", DATES[max(E$o)], " ; hausse moyenne ", f(mean(E$y)), " %")
  bilan(paste0("manque ", k[1], ", trop ", k[2]), E, k[1], k[2], 3)
}

# Les mêmes nombres, jugés avec trois règles différentes.
partie5 <- function() {
  E <- essai(PRIX, 3, 3, 1); V <- list("centre" = E$c, "décideur 3 pour 1" = E$q, "décideur 1 pour 3" = essai(PRIX, 3, 1, 3)$q); y <- E$y
  for (n in names(V)) { v <- V[[n]]; dire(n, " : nombre moyen ", f(mean(v)), " ; racine de l'erreur carrée ", f(sqrt(mean((y - v)^2))), " ; coût 3 pour 1 ", f(mean(cout(y, v, 3, 1))), " ; coût 1 pour 3 ", f(mean(cout(y, v, 1, 3)))) }
}

# Et si l'on se trompe sur les coûts ? En ligne, le coût cru ; en colonne, le vrai coût d'un point qui manque.
partie6 <- function() for (m in c(1, 2, 3, 5, 9)) {
  E <- essai(PRIX, 3, m, 1)
  dire("on croit ", m, " pour 1 : coût si le vrai est 1, 2, 3, 5, 9 : ", ligne(sapply(c(1, 2, 3, 5, 9), function(k) mean(cout(E$y, E$q, k, 1)))))
}

# Un an à l'avance, puis le dollar à trois mois.
partie7 <- function() for (k in list(list("prix, 3 mois", PRIX, 3, TRUE), list("prix, 12 mois", PRIX, 12, TRUE), list("dollar, 3 mois", DOLLAR, 3, FALSE))) {
  for (m in c(3, 9)) bilan(paste0(k[[1]], ", ", m, " pour 1"), essai(k[[2]], k[[3]], m, 1, k[[4]]), m, 1, k[[3]])
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
