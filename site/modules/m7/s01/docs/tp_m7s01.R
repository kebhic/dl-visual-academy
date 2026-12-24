# ============================================================================================
#  Module 7, séance 7.1 — Une image est un tableau
#  Lire une image comme des nombres : moyenne, contraste, distance, voisins, résolution, composantes principales
#  Partie 1 : nombres inventés ; 2, 4, 5, 6, 7 : images RÉELLES (Fashion-MNIST, Zalando, 2017) ; 3 : comptage ; 5 : éclairage SIMULÉ
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m7s01.R        toutes les parties (quelques minutes) ;   Rscript tp_m7s01.R 3    une seule partie
# ============================================================================================
invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
f <- function(v, k = 2) sprintf(paste0("%.", k, "f"), ifelse(abs(v) < 0.5 * 10^-k, 0, v))
dire <- function(...) cat(..., "\n", sep = "")

# Les images, une par ligne : 12 000 articles de mode, 28 x 28 points, de 0 (noir) à 1 (blanc), rangés ligne après ligne. 6 000 pour apprendre, 2 000 pour régler, 4 000 pour tester.
CLASSES <- c("t-shirt", "pantalon", "pull", "robe", "manteau", "sandale", "chemise", "basket", "sac", "bottine")
fichier <- gzfile("articles.gz", "rb"); octets <- matrix(readBin(fichier, "integer", 12000 * 785, size = 1, signed = FALSE), 785); close(fichier)
ARTICLE <- octets[1, ]; POINTS <- t(octets[-1, ]) / 255; rm(octets)
APP <- 1:6000; REG <- 6001:8000; TEST <- 8001:12000

# Moyenne et contraste (écart type des points) de chaque image ; et l'image centrée réduite.
moyenne <- function(X) rowMeans(X)
contraste <- function(X) sqrt(rowMeans((X - rowMeans(X))^2))
reduire <- function(X) (X - moyenne(X)) / contraste(X)

# Distances au carré entre chaque ligne de A et chaque ligne de B : |a|2 + |b|2 - 2 a.b
distances <- function(A, B) outer(rowSums(A^2), rowSums(B^2), "+") - 2 * tcrossprod(A, B)

# L'article moyen de chaque classe ; une image reçoit la classe de l'article moyen le plus proche.
articles_moyens <- function(X, y) t(sapply(0:9, function(c) colMeans(X[y == c, , drop = FALSE])))
par_moyenne <- function(X, y, Q) max.col(-distances(Q, articles_moyens(X, y)), "first") - 1

# Les k plus proches voisins : ils votent. À égalité de voix, la plus petite classe.
par_voisins <- function(X, y, Q, k = 5) {
  D <- t(distances(Q, X)); v <- sapply(seq_len(ncol(D)), function(i) { d <- D[, i]; p <- which(d <= sort(d, partial = k)[k]); y[p[order(d[p])][1:k]] })
  v <- matrix(v, k); max.col(sapply(0:9, function(c) colSums(v == c)), "first") - 1
}
juste <- function(r, ou = TEST) 100 * mean(r == ARTICLE[ou])

# Baisser la résolution : la moyenne de chaque carré k x k.
reduire_taille <- function(X, k) {
  n <- 28 %/% k; carre <- rep((0:27) %/% k, each = 28) * n + rep((0:27) %/% k, 28)
  sapply(0:(n^2 - 1), function(j) rowMeans(X[, carre == j, drop = FALSE]))
}

# Composantes principales : les directions où les images varient le plus. Rend la moyenne, les directions (en colonnes) et les variances.
composantes <- function(X) { m <- colMeans(X); e <- eigen(crossprod(X - rep(m, each = nrow(X))) / nrow(X), symmetric = TRUE); list(m = m, U = e$vectors, v = e$values) }
ligne <- function(v, k = 0) paste(f(v, k), collapse = " ")

partie1 <- function() {
  A <- rep(c(2, 2, 6, 6), 4); B <- rep(c(1, 1, 3, 3), 4); C <- rep(4, 16); L <- list("A" = A, "B, moins éclairée" = B, "C, toute grise" = C)
  for (n in names(L)) dire("image ", n, " : moyenne ", f(mean(L[[n]]), 0), ", contraste ", f(contraste(t(L[[n]])), 0))
  a <- reduire(t(A)); b <- reduire(t(B)); d <- function(a, b) sqrt(distances(rbind(as.vector(a)), rbind(as.vector(b))))
  dire("A réduite, une ligne : ", ligne(a[1:4]), " ; B réduite, une ligne : ", ligne(b[1:4]))
  dire("distance de A à B ", f(d(A, B)), " ; de A à C ", f(d(A, C)), " ; de A réduite à B réduite ", f(d(a, b)))
  L <- list(rouge = c(255, 0, 0), vert = c(0, 255, 0), bleu = c(0, 0, 255), jaune = c(255, 255, 0)); for (n in names(L)) dire(n, " : gris ", f(sum(c(0.299, 0.587, 0.114) * L[[n]]), 0))
}

partie2 <- function() for (c in 0:9) {
  Z <- POINTS[APP, ][ARTICLE[APP] == c, ]
  dire(CLASSES[c + 1], " : moyenne ", f(mean(moyenne(Z))), ", contraste ", f(mean(contraste(Z))), ", points noirs ", f(100 * mean(Z == 0), 0), " %")
}

partie3 <- function() {
  L <- list("article de mode" = c(28, 28, 1), "vignette en couleurs" = c(224, 224, 3), "photo de téléphone" = c(3000, 4000, 3))
  for (n in names(L)) dire(n, " : ", L[[n]][1], " x ", L[[n]][2], " points, ", L[[n]][3], " tableau(x), ", f(prod(L[[n]]), 0), " nombres, ", f(prod(L[[n]]) / 1e6, 3), " Mo")
}

partie4 <- function() {
  X <- POINTS[APP, ]; y <- ARTICLE[APP]; dire("article moyen le plus proche : justes au test ", f(juste(par_moyenne(X, y, POINTS[TEST, ])), 1), " %")
  L <- c(1, 3, 5, 10, 20); r <- sapply(L, function(k) juste(par_voisins(X, y, POINTS[REG, ], k), REG)); k <- L[which.max(r)]
  dire("voisins 1 3 5 10 20, justes au réglage : ", ligne(r, 1), " ; choix ", k); r <- par_voisins(X, y, POINTS[TEST, ], k)
  dire(k, " voisins : justes au test ", f(juste(r), 1), " %")
  dire("   ", paste(CLASSES, f(100 * sapply(0:9, function(j) mean(r[ARTICLE[TEST] == j] == j)), 0), collapse = ", "))
}

# Un autre éclairage : chaque point est multiplié par a, puis augmenté de b. Seules les images de test changent.
partie5 <- function() {
  X <- POINTS[APP, ]; y <- ARTICLE[APP]
  for (e in list(c(1, 0), c(0.5, 0), c(0.25, 0), c(0.5, 0.5))) {
    Q <- e[1] * POINTS[TEST, ] + e[2]
    dire("point x ", f(e[1]), " + ", f(e[2]), " : points bruts ", f(juste(par_voisins(X, y, Q)), 1), " % ; images réduites ", f(juste(par_voisins(reduire(X), y, reduire(Q))), 1), " %")
  }
}

partie6 <- function() for (k in c(1, 2, 4, 7, 14, 28)) {
  n <- 28 %/% k; r <- par_voisins(reduire_taille(POINTS[APP, ], k), ARTICLE[APP], reduire_taille(POINTS[TEST, ], k))
  dire(n, " x ", n, " points, ", n^2, " nombres : justes au test ", f(juste(r), 1), " %")
}

partie7 <- function() {
  X <- POINTS[APP, ]; Q <- POINTS[TEST, ]; e <- composantes(X); p <- 100 * cumsum(e$v) / sum(e$v)
  dire("composantes pour 50 80 90 95 % de la variance : ", paste(sapply(c(50, 80, 90, 95), function(s) sum(p < s) + 1), collapse = " "))
  for (q in c(2, 5, 10, 20, 50, 100)) {
    Z <- lapply(list(X, Q), function(A) (A - rep(e$m, each = nrow(A))) %*% e$U[, 1:q])
    dire(q, " composantes : ", f(p[q], 1), " % de la variance, justes au test ", f(juste(par_voisins(Z[[1]], ARTICLE[APP], Z[[2]])), 1), " %")
  }
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
