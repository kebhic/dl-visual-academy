# ============================================================================================
#  Module 9, séance 9.4 — Du bruit aux données
#  La diffusion : ajouter du bruit pas à pas, apprendre à le retirer, puis créer des salariés qui n'existent pas
#  Partie 1 : nombres inventés ; 2 à 7 : données RÉELLES (enquête CPS 1988, États-Unis) et salariés FABRIQUÉS par le réseau
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m9s04.R        toutes les parties (une à deux minutes) ;   Rscript tp_m9s04.R 3    une seule partie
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

# Les données : 28 155 hommes ; logarithme du salaire par semaine, années d'études, années d'expérience.
TOUS <- read.csv("cps1988.csv"); TOUS <- unname(cbind(log(TOUS$wage), TOUS$education, TOUS$experience))
ORDRE <- order(uniformes(940001, nrow(TOUS)))
APP <- TOUS[ORDRE[1:20000], ]; TEST <- TOUS[ORDRE[-(1:20000)], ]  # 20 000 pour apprendre, 8 155 mis de côté
MOY <- colMeans(APP); ECT <- sqrt(colMeans(sweep(APP, 2, MOY)^2))
reduire <- function(D) sweep(sweep(D, 2, MOY), 2, ECT, "/"); remettre <- function(z) sweep(sweep(z, 2, ECT, "*"), 2, MOY, "+")
Z <- reduire(APP)  # chaque variable réduite : moyenne 0, écart type 1

# Le bruit : b[k] est la part de bruit ajoutée au pas k ; reste[k] est la part du signal qui survit après k pas.
calendrier <- function(pas = 50) { b <- seq(0.001, 12.5 / pas, length.out = pas); list(b = b, reste = cumprod(1 - b)) }

# Le réseau : il reçoit une personne bruitée et le numéro du pas ; il devine le bruit. Deux couches de 48 neurones.
entree <- function(x, k, pas) { u <- k / pas * rep(1, nrow(x)); cbind(x, u, sin(pi * u), cos(pi * u), 1) }
avant <- function(e, W) { h1 <- cbind(tanh(e %*% W[[1]]), 1); h2 <- cbind(tanh(h1 %*% W[[2]]), 1); list(h1, h2, h2 %*% W[[3]]) }

# Apprendre : tirer 256 personnes, un pas et un bruit pour chacune ; mélanger ; corriger les poids (Adam, pas décroissant).
entrainer <- function(graine, tours = 4000, pas = 50, H = 48, lot = 256) {
  reste <- calendrier(pas)$reste; w <- normales(uniformes(graine, 7 * H + (H + 1) * H + H)); h <- 1:H
  W <- list(en_lignes(w[1:(7 * H)], 7, H) / sqrt(7), en_lignes(w[7 * H + 1:((H + 1) * H)], H + 1, H) / sqrt(H + 1), matrix(0, H + 1, 3))
  m <- v <- lapply(W, function(a) 0 * a); U <- matrix(uniformes(graine + 500000, 5 * lot * tours), 5 * lot)
  for (i in 1:tours) {
    qui <- floor(nrow(Z) * U[1:lot, i]) + 1; k <- floor(pas * U[lot + 1:lot, i]) + 1
    bruit <- en_lignes(normales(U[-(1:(2 * lot)), i]), lot, 3); r <- reste[k]
    e <- entree(sqrt(r) * Z[qui, ] + sqrt(1 - r) * bruit, k, pas); a <- avant(e, W)
    d3 <- 2 * (a[[3]] - bruit) / (3 * lot); d2 <- (d3 %*% t(W[[3]][h, ])) * (1 - a[[2]][, h]^2); d1 <- (d2 %*% t(W[[2]][h, ])) * (1 - a[[1]][, h]^2)
    G <- list(crossprod(e, d1), crossprod(a[[1]], d2), crossprod(a[[2]], d3))
    for (j in 1:3) {
      m[[j]] <- 0.9 * m[[j]] + 0.1 * G[[j]]; v[[j]] <- 0.999 * v[[j]] + 0.001 * G[[j]]^2
      W[[j]] <- W[[j]] - 0.01 * (1 - (i - 1) / tours) * (m[[j]] / (1 - 0.9^i)) / (sqrt(v[[j]] / (1 - 0.999^i)) + 1e-8)
    }
  }
  W
}

# Créer : partir du bruit pur, et retirer un peu du bruit deviné, pas après pas ; « secousse » : le bruit remis à chaque pas (0 aucun, 1 petit, 2 grand).
creer <- function(devine, n, graine, pas = 50, secousse = 1) {
  q <- calendrier(pas); b <- q$b; reste <- q$reste; B <- normales(uniformes(graine, 3 * n * pas + (3 * n * pas) %% 2))
  tirage <- function(k) en_lignes(B[3 * n * (k - 1) + 1:(3 * n)], n, 3); x <- tirage(pas)
  for (k in pas:1) {
    x <- (x - b[k] / sqrt(1 - reste[k]) * devine(x, k)) / sqrt(1 - b[k])
    if (k > 1) x <- x + c(0, sqrt(b[k] * (1 - reste[k - 1]) / (1 - reste[k])), sqrt(b[k]))[secousse + 1] * tirage(k - 1)
  }
  x
}

# Un réseau entraîné, puis 8 156 salariés fabriqués (gardés en mémoire pour les parties suivantes).
MEMOIRE <- new.env()
reseau <- function(graine, tours = 4000, pas = 50) {
  cle <- paste(graine, tours, pas); if (is.null(MEMOIRE[[cle]])) MEMOIRE[[cle]] <- entrainer(graine, tours, pas); MEMOIRE[[cle]]
}
fabriquer <- function(graine, tours = 4000, pas = 50, secousse = 1) {
  W <- reseau(graine, tours, pas); remettre(creer(function(x, k) avant(entree(x, k, pas), W)[[3]], 8156, graine + 900000, pas, secousse))
}

# L'équation de Mincer : log du salaire = a + b études + c expérience + d expérience au carré (divisée par 100).
mincer <- function(D) {
  X <- cbind(1, D[, 2], D[, 3], D[, 3]^2 / 100); A <- solve(crossprod(X)); c <- as.vector(A %*% crossprod(X, D[, 1]))
  s2 <- sum((D[, 1] - X %*% c)^2) / (nrow(D) - 4); list(c = c[-1], s = sqrt(s2 * diag(A))[-1])
}

# La loi normale à trois variables : mêmes moyennes, mêmes écarts types, mêmes liens que les vrais salariés.
loi_normale <- function(n, graine) remettre(en_lignes(normales(uniformes(graine, 3 * n)), n, 3) %*% chol(crossprod(Z) / nrow(Z)))
GRAINES <- c(941003, 1377001, 2718281)

partie1 <- function() {
  r <- 0.64; x <- sqrt(r) * 2 + sqrt(1 - r) * 0.5
  dire("bruiter : 0.8 x 2 + 0.6 x 0.5 = ", f(x))
  dire("débruiter, bruit deviné 0.5 : ", f((x - 0.6 * 0.5) / 0.8), " ; bruit deviné 0.2 : ", f((x - 0.6 * 0.2) / 0.8, 3))
  dire("un pas en arrière, avec b = 0.2 et un bruit deviné de 0.5 : ", f((x - 0.2 / 0.6 * 0.5) / sqrt(0.8), 3))
  p <- exp(-(0.5 - 0.8 * c(1, -1))^2 / (2 * 0.36))
  dire("deux personnes, 1 et -1 ; on voit 0.5 : poids ", ligne(p, 3), " ; chances ", ligne(p / sum(p), 3), " ; original deviné ", f((p[1] - p[2]) / sum(p), 3))
}

# Que reste-t-il des données après k pas de bruit ?
partie2 <- function() {
  reste <- calendrier()$reste; B <- en_lignes(normales(uniformes(940217, 60000)), 20000, 3)
  for (k in c(0, 5, 10, 20, 30, 50)) {
    r <- if (k == 0) 1 else reste[k]; c <- cor(sqrt(r) * Z + sqrt(1 - r) * B)
    dire("après ", k, " pas : part du signal ", f(100 * r, 1), " % ; lien salaire-études ", f(c[1, 2]), ", études-expérience ", f(c[2, 3]))
  }
}

# Le débruiteur parfait, sans réseau : l'original deviné est la moyenne des vraies personnes, pondérée par leur ressemblance.
partie3 <- function() {
  Y <- Z[1:300, ]; reste <- calendrier()$reste
  carres <- function(x, Y) outer(rowSums(x^2), rowSums(Y^2), "+") - 2 * x %*% t(Y)
  parfait <- function(x, k) {
    d <- carres(x, sqrt(reste[k]) * Y); p <- exp(-(d - apply(d, 1, min)) / (2 * (1 - reste[k])))
    (x - sqrt(reste[k]) * (p %*% Y) / rowSums(p)) / sqrt(1 - reste[k])
  }
  d <- sqrt(pmax(carres(creer(parfait, 300, 940331), Y), 0)); t <- sqrt(pmax(carres(reduire(TEST[1:300, ]), Y), 0)); a <- apply(d, 1, min); b <- apply(t, 1, min)
  dire("300 personnes apprises, 300 créées ; à moins de 0.05 d'une vraie personne : ", f(100 * mean(a < 0.05), 0), " % ; distance médiane ", f(median(a), 3))
  dire("300 vraies personnes jamais vues : ", f(100 * mean(b < 0.05), 0), " % ; distance médiane ", f(median(b), 3))
  dire("vraies personnes recopiées au moins une fois : ", length(unique(apply(d, 1, which.min))), " sur 300")
}

# L'erreur du réseau sur le bruit, mesurée sur les 8 155 hommes jamais vus (1 = ne rien deviner).
partie4 <- function() {
  reste <- calendrier()$reste; W <- reseau(GRAINES[1]); X <- reduire(TEST); B <- en_lignes(normales(uniformes(940441, 3 * 8156)), 8156, 3)[1:8155, ]
  C <- crossprod(Z) / nrow(Z); e <- l <- numeric(50)
  for (k in 1:50) {
    r <- reste[k]; x <- sqrt(r) * X + sqrt(1 - r) * B; e[k] <- mean((avant(entree(x, k, 50), W)[[3]] - B)^2)
    l[k] <- mean((sqrt(1 - r) * x %*% solve(r * C + (1 - r) * diag(3)) - B)^2)
  }
  dire(sum(lengths(W)), " poids, 4000 tours de 256 personnes")
  dire("erreur moyenne : ne rien deviner ", f(mean(B^2), 3), " ; meilleure règle droite ", f(mean(l), 3), " ; réseau ", f(mean(e), 3))
  for (q in c(1, 5, 10, 20, 50)) dire("pas ", q, " : règle droite ", f(l[q], 3), " ; réseau ", f(e[q], 3))
}

decrire <- function(nom, D) {
  q <- sort(D[, 1])[floor(c(0.1, 0.5, 0.9) * nrow(D)) + 1]; c <- cor(D); e <- floor(D[, 2] + 0.5)
  dire(nom, " : salaire ", ligne(exp(q), 0), " ; 12 ans d'études ", f(100 * mean(e == 12), 1), " %, 16 ans ", f(100 * mean(e == 16), 1), " % ; expérience moyenne ", f(mean(D[, 3]), 1),
       ", sous -1 : ", f(100 * mean(D[, 3] < -1), 1), " % ; liens ", ligne(c(c[1, 2], c[1, 3], c[2, 3])))
}

partie5 <- function() {
  dire("salaire par semaine : un sur dix en dessous, médiane, un sur dix au-dessus ; liens salaire-études, salaire-expérience, études-expérience")
  decrire("vrais salariés, jamais vus", TEST); decrire("loi normale", loi_normale(8156, 940551)); decrire("diffusion", fabriquer(GRAINES[1]))
}

partie6 <- function() {
  dire("études, expérience, expérience au carré / 100 (erreurs types)")
  L <- list("vrais salariés, jamais vus" = TEST, "loi normale" = loi_normale(8156, 940551), "diffusion" = fabriquer(GRAINES[1]))
  for (nom in names(L)) {
    m <- mincer(L[[nom]]); c <- m$c
    dire(nom, " : ", ligne(c, 3), " (", ligne(m$s, 3), ") ; salaire le plus haut à ", if (c[3] < -0.01) f(-50 * c[2] / c[3], 0) else "—", " ans d'expérience")
  }
}

# Trois entraînements : seul le hasard du départ et des tirages change.
partie7 <- function() {
  R <- sapply(GRAINES, function(g) mincer(fabriquer(g))$c)
  for (i in 1:3) dire("entraînement ", i, " : ", ligne(R[, i], 3))
  dire("moyenne : ", ligne(rowMeans(R), 3), " ; vrais salariés : ", ligne(mincer(TEST)$c, 3))
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
