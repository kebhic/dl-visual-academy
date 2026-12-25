# ============================================================================================
#  Module 10, séance 10.1 — Trop beau pour être vrai
#  Une information de l'examen, ou du futur, s'est glissée dans l'apprentissage : la provoquer, la mesurer, la trouver
#  Partie 1 : nombres inventés ; 2 et 7 : tirages au HASARD ; 3 et 6 : crédits RÉELS ; 4 et 5 : prix RÉELS d'Alger, 2002-2026
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m10s01.R        toutes les parties (dix à vingt secondes) ;   Rscript tp_m10s01.R 3    une seule partie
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

# Les crédits de la séance 6.5 : 3 200 dossiers pour apprendre, 1 254 pour l'examen ; quinze variables.
credits <- function() {
  C <- read.csv("credit.csv"); nombre <- function(k) { v <- C[[k]]; s <- sort(v); ifelse(is.na(v), s[(length(s) - 1) %/% 2 + 1], v) }; oui <- function(k, w) as.numeric(C[[k]] == w)
  X <- cbind(nombre("seniority"), nombre("time"), nombre("age"), nombre("expenses"), nombre("income"), as.numeric(is.na(C$income)), log(1 + nombre("assets")), log(1 + nombre("debt")),
             nombre("amount"), nombre("amount") / nombre("price"), oui("records", "yes"), oui("job", "fixed"), oui("job", "partime"), oui("home", "owner"), oui("marital", "married")); X[is.na(X)] <- 0
  o <- order(uniformes(6500, nrow(C))); A <- X[o[1:3200], ]; B <- X[o[-(1:3200)], ]; y <- C$status[o] == "bad"
  list(A = A, B = B, ya = y[1:3200], yb = y[-(1:3200)])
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

# Les voisins : la réponse moyenne des k cas appris les plus proches.
distances <- function(A, B) sqrt(pmax(outer(rowSums(A^2), rowSums(B^2), "+") - 2 * A %*% t(B), 0))
voisins <- function(A, a, B, k) apply(round(distances(B, A), 9), 1, function(d) mean(a[order(d)[1:k]]))
droite <- function(A, a, B) { X <- cbind(1, A); as.vector(cbind(1, B) %*% solve(crossprod(X), crossprod(X, a))) }

# Un partage au sort : la place de chaque cas dans une file tirée au hasard.
file_au_sort <- function(graine, n) order(uniformes(graine, n))

# Choisir les k variables qui séparent le mieux les deux groupes (statistique t).
choisir <- function(X, y, k = 10) { a <- X[y, ]; b <- X[!y, ]; v <- function(M) colMeans(sweep(M, 2, colMeans(M))^2) / nrow(M); order(-abs(colMeans(a) - colMeans(b)) / sqrt(v(a) + v(b)))[1:k] }

# Validation croisée en cinq paquets : on choisit les variables, puis on classe par le centre le plus proche.
# avant = TRUE : les variables sont choisies UNE FOIS, avec tous les cas, donc avec ceux de l'examen.
validation <- function(X, y, graine, avant) {
  n <- length(y); juste <- 0; tous <- choisir(X, y); paquet <- integer(n); paquet[file_au_sort(graine, n)] <- (0:(n - 1)) %% 5
  for (q in 0:4) {
    l <- paquet != q; j <- if (avant) tous else choisir(X[l, ], y[l]); A <- X[l, j]; a <- y[l]; B <- X[!l, j]
    d <- function(M) rowSums(sweep(B, 2, colMeans(M))^2); juste <- juste + sum((d(A[a, ]) < d(A[!a, ])) == y[!l])
  }
  100 * juste / n
}

# Équilibrer en recopiant des mauvais payeurs tirés au sort, jusqu'à la moitié du fichier.
equilibrer <- function(X, y, graine) { i <- which(y); m <- length(y) - 2 * sum(y); j <- i[floor(length(i) * uniformes(graine, m)) + 1]; list(X = rbind(X, X[j, ]), y = c(y, y[j])) }

# Les prix d'Alger : indice mensuel, janvier 2002 à octobre 2026.
prix <- function() read.csv("ipc_alger_2002_2026.csv")$indice

# Prévoir l'inflation annuelle d'Alger douze mois plus tard. Variables : l'inflation annuelle maintenant, il y a 3, 6 et 12 mois, et la date.
alger <- function() { I <- prix(); N <- length(I); g <- c(rep(NA, 12), 100 * (I[13:N] / I[1:(N - 12)] - 1)); t <- 25:(N - 12); list(X = cbind(g[t], g[t - 3], g[t - 6], g[t - 12], (t - 1) / 12), y = g[t + 12]) }
METHODES <- list("1 voisin" = function(A, a, B) voisins(reduire(A, A), a, reduire(A, B), 1), "3 voisins" = function(A, a, B) voisins(reduire(A, A), a, reduire(A, B), 3), "régression" = droite)
DEBUT <- 108

# recul = 12 : on n'apprend que des années dont la fin est déjà connue ; recul = 1 : on triche un peu.
passe <- function(m, X, y, recul) sapply((DEBUT + 1):length(y), function(i) m(X[1:(i - recul), ], y[1:(i - recul)], X[i, , drop = FALSE]))

# Lisser une série avec une moyenne mobile, puis la prévoir un mois à l'avance : la part expliquée, sur la seconde moitié.
expliquer <- function(d, w) {
  s <- rowMeans(embed(d, w)); n <- length(s); M <- cbind(s[3:(n - 1)], s[2:(n - 2)], s[1:(n - 3)]); y <- s[4:n]; a <- length(y) %/% 2; e <- (a + 1):length(y)
  p <- sapply(e, function(i) droite(M[1:(i - 1), ], y[1:(i - 1)], M[i, , drop = FALSE])); c <- sapply(e, function(i) mean(y[1:(i - 1)])); 100 * (1 - sum((p - y[e])^2) / sum((c - y[e])^2))
}

partie1 <- function() {
  dire("examen de 10 cas, dont 4 déjà vus ; 4 bonnes réponses sur 4, puis 3 sur 6 : annoncé ", f(70, 0), " %, vrai ", f(100 * (0.7 - 0.4) / 0.6, 0), " %")
  e <- c(0, 0, 6, 0, 0); dire("cinq mois 0 0 6 0 0 ; moyennes de trois : ", ligne(rowMeans(embed(e, 3)), 0))
}

# Des variables tirées au sort, et des réponses sans aucun lien avec elles. Le vrai score est de 50 %.
partie2 <- function() {
  y <- 1:50 <= 25
  for (p in c(10, 100, 1000)) {
    v <- sapply(0:39, function(i) { X <- en_lignes(normales(uniformes(970000 + 1013 * i + p, 50 * p)), 50, p); sapply(c(TRUE, FALSE), function(a) validation(X, y, 971000 + 31 * i, a)) })
    dire("50 personnes, ", p, " variables au hasard : choisies avant le partage ", f(mean(v[1, ]), 0), " % ; choisies après ", f(mean(v[2, ]), 0), " %")
  }
}

# Recopier les mauvais payeurs AVANT de partager : des jumeaux se retrouvent des deux côtés.
partie3 <- function() {
  D <- credits(); q <- equilibrer(D$A, D$ya, 972001); n <- length(q$y); o <- file_au_sort(972101, n); e <- o[1:(n %/% 4)]; l <- o[-(1:(n %/% 4))]; L <- q$X[l, ]
  d <- apply(round(distances(reduire(L, q$X[e, ]), reduire(L, L)), 9), 1, min)
  dire(n - length(D$ya), " copies ; examen de ", length(e), " dossiers, dont ", f(100 * mean(d < 1e-6), 0), " % ont un jumeau dans l'apprentissage")
  M <- list("1 voisin" = function(U, u, W) voisins(U, u, W, 1), "5 voisins" = function(U, u, W) voisins(U, u, W, 5), "logit" = function(U, u, W) chance(logit(U, u), W))
  for (nom in names(M)) dire(nom, " : copier puis partager ", f(aire(M[[nom]](reduire(L, L), q$y[l], reduire(L, q$X[e, ])), q$y[e]), 3), " ; partager puis copier ", f(aire(M[[nom]](reduire(D$A, q$X), q$y, reduire(D$A, D$B)), D$yb), 3))
}

partie4 <- function() {
  D <- alger(); X <- D$X; y <- D$y; n <- length(y); v <- y[(DEBUT + 1):n]; dire(n, " dates ; examen sur les ", n - DEBUT, " dernières ; erreur moyenne, en points")
  for (nom in names(METHODES)) {
    m <- METHODES[[nom]]; r <- sapply(0:19, function(i) { o <- file_au_sort(973000 + 31 * i, n); e <- o[1:(n %/% 4)]; l <- o[-(1:(n %/% 4))]; e <- e[e > DEBUT]; mean(abs(m(X[l, ], y[l], X[e, ]) - y[e])) })
    dire(nom, " : dates mélangées ", f(mean(r)), " ; passé, mais années pas finies ", f(mean(abs(passe(m, X, y, 1) - v))), " ; passé connu ", f(mean(abs(passe(m, X, y, 12) - v))))
  }
  c <- sapply((DEBUT + 1):n, function(i) mean(y[1:(i - 12)])); dire("sans modèle : l'inflation d'aujourd'hui ", f(mean(abs(X[(DEBUT + 1):n, 1] - v))), " ; la moyenne du passé ", f(mean(abs(c - v))))
}

partie5 <- function() {
  d <- 100 * diff(log(prix())); B <- lapply(0:19, function(i) normales(uniformes(974000 + 1013 * i, 298))[1:length(d)])
  for (w in c(1, 3, 5, 13)) dire("moyenne mobile de ", w, " mois : inflation mensuelle d'Alger ", f(expliquer(d, w), 0), " % ; tirages au hasard ", f(mean(sapply(B, expliquer, w)), 0), " %")
}

# Une fuite sans gravité ? Réduire les variables avec les moyennes de tous les dossiers, examen compris.
partie6 <- function() {
  D <- credits()
  for (n in c(60, 3200)) {
    r <- sapply(1:(if (n == 60) 40 else 1) - 1, function(i) { k <- file_au_sort(975000 + 31 * i, 3200)[1:n]; A <- D$A[k, ]; sapply(list(rbind(A, D$B), A), function(S) aire(chance(logit(reduire(S, A), D$ya[k], 1), reduire(S, D$B)), D$yb)) })
    dire(n, " dossiers : réduits avec l'examen ", f(mean(r[1, ]), 3), " ; sans lui ", f(mean(r[2, ]), 3))
  }
}

# Le détecteur : mélanger les réponses, puis refaire TOUTE la chaîne. Un score élevé dénonce une fuite.
partie7 <- function() {
  y <- 1:50 <= 25; X <- en_lignes(normales(uniformes(976001, 50000)), 50, 1000)
  s <- sapply(c(TRUE, FALSE), function(a) mean(sapply(0:39, function(i) validation(X, y[file_au_sort(976100 + 31 * i, 50)], 976900 + 31 * i, a))))
  dire("variables choisies avant le partage, réponses mélangées : ", f(s[1], 0), " % en moyenne ; choisies après : ", f(s[2], 0), " %"); D <- credits(); A <- D$A
  v <- sapply(0:4, function(i) {
    z <- D$ya[file_au_sort(977000 + 31 * i, 3200)]; o <- file_au_sort(977500 + 31 * i, 3200); U <- equilibrer(A, z, 978000 + 31 * i); n <- length(U$y); q <- file_au_sort(978500 + 31 * i, n); e <- q[1:(n %/% 4)]; l <- q[-(1:(n %/% 4))]; L <- U$X[l, ]
    a <- aire(voisins(reduire(L, L), U$y[l], reduire(L, U$X[e, ]), 1), U$y[e]); e <- o[1:800]; l <- o[-(1:800)]; L <- A[l, ]; U <- equilibrer(L, z[l], 979000 + 31 * i)
    c(a, aire(voisins(reduire(L, U$X), U$y, reduire(L, A[e, ]), 1), z[e]))
  })
  dire("crédits, 1 voisin, réponses mélangées : copier puis partager ", f(mean(v[1, ]), 2), " ; partager puis copier ", f(mean(v[2, ]), 2))
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
