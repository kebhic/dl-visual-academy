# ============================================================================================
#  Module 9, séance 9.5 — Des salariés qui n'existent pas
#  Des données inventées sont-elles fidèles ? Trahissent-elles les vraies personnes ? Mesurer les deux, puis promettre une protection
#  Partie 1 : nombres inventés ; 2 à 7 : données RÉELLES (enquête CPS 1988, États-Unis) et salariés FABRIQUÉS
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m9s05.R        toutes les parties (deux minutes) ;   Rscript tp_m9s05.R 3    une seule partie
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
APP <- TOUS[ORDRE[1:20000], ]; TEST <- TOUS[ORDRE[-(1:20000)], ]  # deux groupes tirés au sort : 20 000 et 8 155
MOY <- colMeans(APP); ECT <- sqrt(colMeans(sweep(APP, 2, MOY)^2))
reduire <- function(D) sweep(sweep(D, 2, MOY), 2, ECT, "/"); remettre <- function(z) sweep(sweep(z, 2, ECT, "*"), 2, MOY, "+")
Z <- reduire(APP); ZT <- reduire(TEST)  # chaque variable réduite : moyenne 0, écart type 1

# Le bruit : b[k] est la part de bruit ajoutée au pas k ; reste[k] est la part du signal qui survit après k pas.
calendrier <- function(pas = 50) { b <- seq(0.001, 12.5 / pas, length.out = pas); list(b = b, reste = cumprod(1 - b)) }

# Le réseau : il reçoit une personne bruitée et le numéro du pas ; il devine le bruit. Deux couches de 48 neurones.
entree <- function(x, k, pas) { u <- k / pas * rep(1, nrow(x)); cbind(x, u, sin(pi * u), cos(pi * u), 1) }
avant <- function(e, W) { h1 <- cbind(tanh(e %*% W[[1]]), 1); h2 <- cbind(tanh(h1 %*% W[[2]]), 1); list(h1, h2, h2 %*% W[[3]]) }

# Apprendre : tirer 256 personnes, un pas et un bruit pour chacune ; mélanger ; corriger les poids (Adam, pas décroissant).
entrainer <- function(Z, graine, tours = 4000, pas = 50, H = 48, lot = 256) {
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

# L'équation de Mincer : log du salaire = a + b études + c expérience + d expérience au carré (divisée par 100).
mincer <- function(D) { X <- cbind(1, D[, 2], D[, 3], D[, 3]^2 / 100); as.vector(solve(crossprod(X), crossprod(X, D[, 1])))[-1] }

# Les distances entre deux groupes ; l'énergie de la séance 9.3 (0 : mêmes lois).
distances <- function(A, B) sqrt(pmax(outer(rowSums(A^2), rowSums(B^2), "+") - 2 * A %*% t(B), 0))
energie <- function(F, V) { dedans <- function(A) { D <- distances(A, A); (sum(D) - sum(diag(D))) / (nrow(A) * (nrow(A) - 1)) }; 2 * mean(distances(F, V)) - dedans(F) - dedans(V) }
plus_pres <- function(A, F) { D <- -distances(A, F); -D[cbind(seq_len(nrow(D)), max.col(D, "first"))] }  # distance au plus proche

# L'enquêteur : il connaît une personne, et regarde la plus proche dans le fichier publié. Était-elle dans le vrai fichier ?
# L'aire : 0.5, il devine au hasard ; 1, il ne se trompe jamais.
aire <- function(dedans, dehors) mean(outer(dedans, dehors, "<") + 0.5 * outer(dedans, dehors, "=="))
enquete <- function(A, W, F) aire(plus_pres(A, F), plus_pres(W, F))

# Les façons de publier : le fichier sans les noms, les copies bougées d'un bruit h, la loi normale, la diffusion.
bouger <- function(A, h, graine) { n <- nrow(A); A + h * en_lignes(normales(uniformes(graine, 3 * n + n %% 2))[1:(3 * n)], n, 3) }
loi_normale <- function(A, graine) { m <- colMeans(A); sweep(bouger(0 * A, 1, graine) %*% chol(crossprod(sweep(A, 2, m)) / nrow(A)), 2, m, "+") }
diffusion <- function(A, graine, n = nrow(A)) { W <- entrainer(A, graine); creer(function(x, k) avant(entree(x, k, 50), W)[[3]], n, graine + 900000) }

bloc <- function(M, n, i, q = n) M[n * (i - 1) + 1:q, ]  # le i-ième groupe de n personnes

# Le bruit de Laplace, de taille t : petit le plus souvent, parfois grand.
laplace <- function(t, graine, n) { u <- uniformes(graine, n) - 0.5; -t * sign(u) * log(1 - 2 * abs(u)) }

# Un fichier entier avec promesse : compter les personnes par case, bruiter chaque compte, tirer des salariés dans les cases.
BORNES <- list(log(c(100, 200, 300, 400, 550, 700, 900, 1200)), c(8, 11, 12, 13, 16, 17), c(3, 7, 12, 18, 25, 35))
CENTRES <- list(log(c(70, 150, 250, 350, 475, 625, 800, 1050, 1500)), c(5, 9.5, 11, 12, 14, 16, 18), c(1, 5, 9.5, 15, 21.5, 30, 43))
promettre <- function(D, epsilon, graine) {
  i <- sapply(1:3, function(v) findInterval(D[, v], BORNES[[v]])); compte <- tabulate(49 * i[, 1] + 7 * i[, 2] + i[, 3] + 1, 441)
  if (!is.null(epsilon)) compte <- pmax(compte + laplace(2 / epsilon, graine, 441), 0)
  q <- findInterval(uniformes(graine + 1009, 8155), cumsum(compte) / sum(compte), left.open = TRUE)
  cbind(CENTRES[[1]][q %/% 49 + 1], CENTRES[[2]][q %/% 7 %% 7 + 1], CENTRES[[3]][q %% 7 + 1])
}

partie1 <- function() {
  dire("moyenne de 10 salaires : 500 ; de 11 salaires : 520 ; le onzième gagne ", 11 * 520 - 10 * 500)
  dire("l'enquêteur : dedans 0.1 et 0.4, dehors 0.3 et 0.9 : aire ", f(aire(c(0.1, 0.4), c(0.3, 0.9))))
  for (n in c(20, 500)) dire("moyenne de ", n, " salaires, plafond 2000, epsilon 1 : bruit de taille ", f(2000 / n, 0))
  for (e in c(0.1, 1, 3)) dire("epsilon ", e, " : l'enquêteur a raison au plus ", f(100 * exp(e) / (1 + exp(e)), 1), " fois sur 100")
}

# Effacer les noms : combien de personnes restent seules de leur espèce ?
partie2 <- function() {
  L <- read.csv("cps1988.csv")[, c("education", "experience", "region", "smsa", "parttime")]; noms <- c("28155 personnes", "500 personnes"); quoi <- c("études, expérience", "+ région", "+ ville, temps partiel")
  for (g in 1:2) for (k in 1:3) {
    x <- do.call(paste, L[if (g == 1) 1:nrow(L) else ORDRE[1:500], 1:c(2, 3, 5)[k]]); t <- as.vector(table(x)[x])
    dire(noms[g], " ; ", quoi[k], " : seules ", f(100 * mean(t == 1), 1), " %, moins de cinq ", f(100 * mean(t < 5), 1), " %")
  }
}

# Trois fichiers de 500 personnes ; pour chacun, 500 autres personnes, qui n'y sont pas.
partie3 <- function() {
  c0 <- mincer(TEST); dire("vrais salariés : études ", f(c0[1], 3), ", expérience ", f(c0[2], 3))
  bruite <- function(h) { force(h); function(a, i) bouger(a, h, 950000 + 1013 * (i - 1)) }
  facons <- list("sans les noms" = function(a, i) a, "bougé de 0.1" = bruite(0.1), "bougé de 0.2" = bruite(0.2), "bougé de 0.4" = bruite(0.4),
                 "loi normale" = function(a, i) loi_normale(a, 951000 + 1013 * (i - 1)), "diffusion" = function(a, i) diffusion(a, 952000 + 7919 * (i - 1)))
  for (nom in names(facons)) {
    F <- lapply(1:3, function(i) facons[[nom]](bloc(Z, 500, i), i)); T <- do.call(rbind, F); m <- mincer(remettre(T))
    pres <- mean(sapply(1:3, function(i) mean(plus_pres(F[[i]], bloc(Z, 500, i)) < plus_pres(F[[i]], bloc(ZT, 500, i)))))
    e <- mean(sapply(1:3, function(i) enquete(bloc(Z, 500, i), bloc(ZT, 500, i), F[[i]])))
    dire(nom, " : énergie ", f(energie(T, tail(ZT, 2000)), 3), ", études ", f(m[1], 3), ", expérience ", f(m[2], 3), " ; plus près du fichier ", f(100 * pres, 0), " % ; enquêteur ", f(e))
  }
}

# La diffusion recopie-t-elle ? Des fichiers de 100, 500 et 20 000 personnes.
partie4 <- function() {
  for (g in 1:3) {
    n <- c(100, 500, 20000)[g]; q <- min(n, 4000)
    v <- sapply(1:c(4, 3, 1)[g], function(i) enquete(bloc(Z, n, i, q), bloc(ZT, q, i), diffusion(bloc(Z, n, i), 952000 + 7919 * (i - 1), min(n, 8000))))
    dire("fichier de ", f(n, 0), " : enquêteur ", ligne(v), " ; moyenne ", f(mean(v)))
  }
}

# Les personnes rares : celles dont le dixième voisin, parmi 10 000 autres, est loin.
partie5 <- function() {
  isole <- function(A) apply(distances(A, Z[10001:20000, ]), 1, function(d) sort(d, partial = 10)[10])
  A <- lapply(1:8, function(i) bloc(Z, 500, i)); W <- lapply(1:8, function(i) bloc(ZT, 500, i)); IA <- lapply(A, isole); IW <- lapply(W, isole)
  s <- sapply(IA, function(i) sort(i)[450])  # au-dessus : les 50 plus isolées du fichier
  for (h in c(0.1, 0.2, 0.4)) {
    v <- sapply(1:8, function(i) {
      F <- bouger(A[[i]], h, 953000 + 1013 * (i - 1)); a <- plus_pres(A[[i]], F); w <- plus_pres(W[[i]], F); ra <- IA[[i]] > s[i]; rw <- IW[[i]] > s[i]
      c(aire(a[ra], w[rw]), aire(a[!ra], w[!rw]))
    })
    dire("bougé de ", h, " : personnes rares ", f(mean(v[1, ])), " ; les autres ", f(mean(v[2, ])))
  }
}

# Une promesse : publier un salaire moyen avec un bruit de Laplace (salaires ramenés entre 0 et 2000).
partie6 <- function() {
  s <- pmin(exp(APP[, 1]), 2000); dire("salaire moyen, 20 000 personnes : ", f(mean(s), 1)); ect <- sqrt(mean((s - mean(s))^2))
  for (n in c(20, 500, 20000)) for (e in c(1, 0.1)) {
    t <- 2000 / (n * e); b <- laplace(t, 954000 + n, 4000)
    dire(f(n, 0), " personnes, epsilon ", e, " : bruit de taille ", f(t, 1), " ; erreur moyenne simulée ", f(mean(abs(b)), 1), " ; hasard de l'enquête ", f(ect / sqrt(n), 1))
  }
}

partie7 <- function() {
  dire("vrais salariés : ", ligne(mincer(TEST), 3))
  for (n in c(500, 20000)) for (e in list(NULL, 1, 0.1)) {
    M <- sapply(0:4, function(i) mincer(promettre(APP[1:n, ], e, 955000 + 2027 * i)))
    dire(f(n, 0), " personnes, ", if (is.null(e)) "sans promesse" else paste("epsilon", e), " : ", ligne(rowMeans(M), 3), " ; études de ", f(min(M[1, ]), 3), " à ", f(max(M[1, ]), 3))
  }
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
