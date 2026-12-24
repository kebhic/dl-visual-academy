# ============================================================================================
#  Module 6, séance 6.2 — Le salaire et l'école
#  L'équation de Mincer face à un petit réseau de neurones : que gagne-t-on, et que voit-on ?
#  Partie 1 : nombres inventés ; 2 à 7 : données RÉELLES (Current Population Survey, États-Unis, mars 1988 ; jeu CPS1988 du paquet R « AER »)
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m6s02.R        toutes les parties (environ une minute) ;   Rscript tp_m6s02.R 3    une seule partie
# ============================================================================================
invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
f <- function(v, k = 2) sprintf(paste0("%.", k, "f"), ifelse(abs(v) < 0.5 * 10^-k, 0, v))
dire <- function(...) cat(..., "\n", sep = "")
liste <- function(v, k = 2) paste(f(v, k), collapse = ", ")

# Générateur de Park et Miller : x <- 16807 x mod (2^31 - 1) ; dix valeurs jetées. Uniformes, puis normales (Box et Muller).
uniformes <- function(graine, n) {
  x <- graine; u <- numeric(n + 10)
  for (i in seq_len(n + 10)) { x <- (16807 * x) %% 2147483647; u[i] <- x / 2147483647 }
  u[-(1:10)]
}
normales <- function(graine, n) { u <- matrix(uniformes(graine, 2 * n), 2); sqrt(-2 * log(u[1, ])) * cos(2 * pi * u[2, ]) }

# Les données : 28 155 hommes salariés. y : logarithme du salaire par semaine. Z : huit variables. x : expérience, en unités de 40 ans.
D <- read.csv("cps1988.csv", stringsAsFactors = FALSE); y <- log(D$wage); s <- D$education; x <- D$experience / 40
Z <- cbind(etudes = s, experience = D$experience, noir = D$ethnicity == "afam", ville = D$smsa == "yes", partiel = D$parttime == "yes",
           midwest = D$region == "midwest", sud = D$region == "south", ouest = D$region == "west") + 0
HASARD <- order(uniformes(6200, length(y))); APP <- HASARD[1:20000]; TEST <- HASARD[20001:28155]
AJU <- APP[1:16000]; VAL <- APP[16001:20000]

# Quatre régressions, de la plus simple à la plus riche. « enrichie » a été écrite après avoir regardé le réseau (partie 5).
COLONNES <- list(mincer = cbind(1, s, x, x^2), controles = cbind(1, s, x, x^2, Z[, 3:8]), souple = cbind(1, s, x, x^2, x^3, x^4, Z[, 3:8]),
                 enrichie = cbind(1, s, x, x^2, x^3, x^4, Z[, 3:8], s^2, s * x, Z[, 5] * s, Z[, 5] * x, Z[, 5] * x^2))
mco <- function(A, y) as.vector(solve(crossprod(A), crossprod(A, y)))
regression <- function(nom, i) { b <- mco(COLONNES[[nom]][i, ], y[i]); function(j) as.vector(COLONNES[[nom]][j, ] %*% b) }
rmse <- function(e) sqrt(mean(e^2))

# Le réseau : une couche cachée de h neurones tanh. Variables et salaire centrés et réduits ; pénalité lambda / n x somme des carrés des poids ; Adam.
reseau <- function(i, h, lambda, graine, tours = 300, pas = 0.02) {
  m <- colMeans(Z[i, ]); e <- sqrt(colMeans((Z[i, ] - rep(m, each = length(i)))^2)); my <- mean(y[i]); ey <- sqrt(mean((y[i] - my)^2))
  reduire <- function(A) (A - rep(m, each = nrow(A))) / rep(e, each = nrow(A))
  X <- reduire(Z[i, ]); t <- (y[i] - my) / ey; n <- length(i); z <- 0.3 * normales(graine, 9 * h)
  p <- list(W = matrix(z[1:(8 * h)], 8), a = matrix(0, 1, h), v = matrix(z[8 * h + 1:h], h), b = 0); u <- r <- lapply(p, function(w) 0 * w)
  for (k in seq_len(tours)) {
    H <- tanh(X %*% p$W + rep(p$a, each = n)); d <- 2 * (H %*% p$v + p$b - t) / n; g <- (1 - H^2) * (d %*% t(p$v))
    G <- list(W = crossprod(X, g), a = matrix(colSums(g), 1), v = crossprod(H, d), b = sum(d))
    for (w in names(p)) {
      q <- G[[w]] + 2 * lambda / n * p[[w]]; u[[w]] <- 0.9 * u[[w]] + 0.1 * q; r[[w]] <- 0.999 * r[[w]] + 0.001 * q^2
      p[[w]] <- p[[w]] - pas * (u[[w]] / (1 - 0.9^k)) / (sqrt(r[[w]] / (1 - 0.999^k)) + 1e-8)
    }
  }
  function(A) { A <- reduire(A); my + ey * as.vector(tanh(A %*% p$W + rep(p$a, each = nrow(A))) %*% p$v + p$b) }
}
# On garde la moyenne de trois réseaux, appris depuis trois départs différents.
trois <- function(i, h = 8, lambda = 10) { N <- lapply(6201:6203, function(g) reseau(i, h, lambda, g)); function(A) Reduce(`+`, lapply(N, function(p) p(A))) / 3 }
MEMO <- new.env()
final <- function() { if (is.null(MEMO$r)) MEMO$r <- trois(APP); MEMO$r }

# Un homme type : blanc, en ville, dans le Sud, à temps plein, sauf indication contraire.
homme <- function(etudes, experience, partiel = 0) cbind(etudes, experience, 0, 1, partiel, 0, 1, 0)

partie1 <- function() {
  l <- function(s, x) 4 + 0.10 * s + 0.08 * x - 0.002 * x^2
  dire("12 ans d'études, 10 ans d'expérience : ln(salaire) = ", f(l(12, 10)), " ; salaire ", f(exp(l(12, 10)), 0)); dire("une année d'études de plus : salaire ", f(exp(l(13, 10)), 0), " ; hausse de ", f(100 * (exp(0.10) - 1), 1), " %")
  dire("sommet de l'expérience : 0.08 / (2 x 0.002) = ", f(0.08 / 0.004, 0), " ans"); dire("un neurone : 5.5 + 1.2 x tanh(0.5) = ", f(5.5 + 1.2 * tanh(0.5), 3), " ; pente au même point : ", f(1.2 * (1 - tanh(0.5)^2), 3))
}

partie2 <- function() {
  q <- function(v, p) sort(v)[ceiling(p * length(v))]
  dire(length(y), " hommes ; salaire par semaine : ", paste(c("décile bas", "médiane", "décile haut"), f(sapply(c(0.1, 0.5, 0.9), function(p) q(D$wage, p)), 0), collapse = ", "), " ; moyenne ", f(mean(D$wage), 0)); dire("études : médiane ", q(s, 0.5), " ans ; expérience : médiane ", q(D$experience, 0.5), " ans, de ", min(D$experience), " à ", max(D$experience))
  for (k in list(0:11, 12, 13:15, 16, 17:18)) { i <- APP[s[APP] %in% k]; dire("études ", min(k), if (length(k) > 1) paste0(" à ", max(k)), " ans : ", length(i), " hommes, salaire médian ", f(q(D$wage[i], 0.5), 0)) }
  dire("apprentissage ", length(APP), " (dont ", length(VAL), " pour choisir) ; test ", length(TEST))
}

# Mincer : coefficients, erreurs types classiques, puis robustes à l'hétéroscédasticité (White).
partie3 <- function() {
  for (nom in c("mincer", "controles")) {
    A <- COLONNES[[nom]][APP, ]; b <- mco(A, y[APP]); e <- y[APP] - as.vector(A %*% b); V <- solve(crossprod(A)); et <- sqrt(diag(V) * sum(e^2) / (nrow(A) - ncol(A))); er <- sqrt(diag(V %*% crossprod(A * e) %*% V))
    dire(nom, " : études ", f(b[2], 4), " (erreur type ", f(et[2], 4), ", robuste ", f(er[2], 4), ") ; expérience ", f(b[3] / 40, 4), " ; carré ", f(b[4] / 1600, 5), " ; sommet à ", f(-40 * b[3] / (2 * b[4]), 0), " ans ; R2 ", f(1 - sum(e^2) / sum((y[APP] - mean(y[APP]))^2), 3))
    if (nom == "controles") dire("   ", paste(colnames(Z)[3:8], f(b[5:10], 3), collapse = ", "))
  }
}

# Choisir la taille et la pénalité : 16 000 hommes pour ajuster, 4 000 pour comparer. Le test reste fermé.
partie4 <- function() {
  for (nom in names(COLONNES)[1:3]) dire("régression ", nom, ", ", ncol(COLONNES[[nom]]), " coefficients : RMSE ", f(rmse(y[VAL] - regression(nom, AJU)(VAL)), 4))
  for (h in c(4, 8, 16)) dire("réseau de ", h, " neurones, ", 10 * h + 1, " paramètres : ", paste0("lambda ", c(1, 10, 100), " : ", sapply(c(1, 10, 100), function(l) f(rmse(y[VAL] - reseau(AJU, h, l, 6201)(Z[VAL, ])), 4)), collapse = " ; "))
}

# Que voit le réseau ? On fait varier une chose à la fois, pour un homme type. Puis on écrit la régression « enrichie ».
partie5 <- function() {
  r <- final(); g <- function(...) r(homme(...)); k <- c(0, 5, 10, 20, 30, 40, 50)
  for (p in 0:1) dire(c("temps plein", "temps partiel")[p + 1], ", 12 ans d'études, salaire à ", paste(k, collapse = ", "), " ans d'expérience : ", liste(exp(g(12, k, p)), 0))
  k <- c(2, 10, 20, 30, 40); dire("une année d'études de plus, entre 12 et 16, à ", paste(k, collapse = ", "), " ans d'expérience : ", liste(100 * (g(16, k) - g(12, k)) / 4, 1), " %")
  k <- c(6, 8, 10, 12, 14, 16); dire("une année d'études de plus à partir de ", paste(k, collapse = ", "), " ans, à 20 ans d'expérience : ", liste(100 * (g(k + 1, 20) - g(k, 20)), 1), " %")
  dire("régression enrichie, ", ncol(COLONNES$enrichie), " coefficients : RMSE de validation ", f(rmse(y[VAL] - regression("enrichie", AJU)(VAL)), 4)); dire("trois réseaux : RMSE de validation ", f(rmse(y[VAL] - trois(AJU)(Z[VAL, ])), 4))
}

# Le test, une seule fois : 8 155 hommes. Comparaison de deux modèles : différence moyenne des carrés, divisée par son erreur type.
partie6 <- function() {
  E <- c(list(moyenne = y[TEST] - mean(y[APP])), lapply(setNames(nm = names(COLONNES)), function(n) y[TEST] - regression(n, APP)(TEST)), list(reseau = y[TEST] - final()(Z[TEST, ])))
  for (n in names(E)) dire(n, " : RMSE ", f(rmse(E[[n]]), 4), " ; R2 ", f(1 - sum(E[[n]]^2) / sum((y[TEST] - mean(y[TEST]))^2), 3), " ; erreur typique : un facteur ", f(exp(rmse(E[[n]])), 2))
  for (n in c("controles", "enrichie")) { d <- E[[n]]^2 - E$reseau^2; dire("réseau contre ", n, " : RMSE ", f(100 * (1 - rmse(E$reseau) / rmse(E[[n]])), 2), " % plus basse ; z = ", f(mean(d) / sqrt(mean((d - mean(d))^2) / length(d)), 2)) }
}

# Combien d'hommes faut-il au réseau ? Dix tirages par taille ; un seul départ ; RMSE sur les 4 000 de validation.
partie7 <- function() {
  for (n in c(100, 300, 1000, 3000, 10000)) {
    r <- sapply(1:10, function(k) { i <- AJU[order(uniformes(6210 + k, 16000))[1:n]]; c(rmse(y[VAL] - regression("controles", i)(VAL)), rmse(y[VAL] - reseau(i, 8, 10, 6201)(Z[VAL, ]))) })
    dire(n, " hommes : régression avec contrôles ", f(mean(r[1, ]), 4), " ; réseau ", f(mean(r[2, ]), 4), " ; le réseau gagne ", sum(r[2, ] < r[1, ]), " fois sur 10")
  }
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
