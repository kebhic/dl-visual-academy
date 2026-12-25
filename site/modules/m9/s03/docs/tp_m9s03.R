# ============================================================================================
#  Module 9, séance 9.3 — Un espace où l'on peut tirer au sort
#  Tirer un code au hasard et le décoder : l'autoencodeur simple, puis l'autoencodeur variationnel ; deux juges pour noter les images inventées
#  Partie 1 : nombres inventés ; 2 à 6 : images RÉELLES (Fashion-MNIST) et images FABRIQUÉES ; 7 : salaires RÉELS (CPS 1988) et FABRIQUÉS
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m9s03.R        toutes les parties (trois minutes) ;   Rscript tp_m9s03.R 3    une seule partie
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

# Les images de la séance 7.1 : 12 000 articles de mode. On réduit 28 x 28 points à 14 x 14, en faisant la moyenne de quatre points voisins.
fichier <- gzfile("articles.gz", "rb"); octets <- matrix(readBin(fichier, "integer", 12000 * 785, size = 1, signed = FALSE), 785); close(fichier)
ARTICLE <- octets[1, ]; GRAND <- octets[-1, ] / 255; coin <- as.vector(outer(seq(1, 27, 2), 28 * seq(0, 26, 2), "+"))
IMAGES <- t(GRAND[coin, ] + GRAND[coin + 1, ] + GRAND[coin + 28, ] + GRAND[coin + 29, ]) / 4
APP <- IMAGES[1:6000, ]; TEST <- IMAGES[8001:12000, ]  # 6 000 images pour apprendre, 4 000 jamais vues
plus <- function(X, m) sweep(X, 2, m, "+"); moins <- function(X, m) sweep(X, 2, m, "-")

# La part gardée : 1 moins l'erreur de reconstruction, divisée par la dispersion autour de l'image moyenne.
part <- function(X, R, m) 1 - sum((X - R)^2) / sum(moins(X, m)^2)

# Les composantes principales : les d directions qui gardent le plus. Résumer : projeter ; reconstruire : revenir.
composantes <- function(A, d) { m <- colMeans(A); list(m = m, V = eigen(crossprod(moins(A, m)), symmetric = TRUE)$vectors[, 1:d, drop = FALSE]) }
projeter <- function(X, q) plus(moins(X, q$m) %*% q$V %*% t(q$V), q$m)

# Le réseau : x -> H neurones -> un centre u et une largeur l (logarithme de la variance) -> un tirage z -> H neurones -> la copie.
centre_largeur <- function(X, r) { s <- plus(tanh(plus(moins(X, r$m) %*% r$W[[1]], r$W[[2]])) %*% r$W[[3]], r$W[[4]]); d <- ncol(s) / 2; list(u = s[, 1:d, drop = FALSE], l = s[, d + 1:d, drop = FALSE]) }
decoder <- function(z, r) plus(plus(tanh(plus(z %*% r$W[[5]], r$W[[6]])) %*% r$W[[7]], r$W[[8]]), r$m)

# Apprendre : erreur de la copie + beta x prix du code. Avec beta = 0, aucun tirage : c'est l'autoencodeur simple de la séance 9.1.
apprendre <- function(A, d, graine, beta, H = 64, tours = 3000, lot = 64, pas = 0.005) {
  m <- colMeans(A); n <- nrow(A); p <- ncol(A); g <- normales(uniformes(graine, 2 * H * (p + 2 * d) + H * d)); W <- list(); D <- 1:d; un <- rep(1, lot)
  for (a in list(c(p, H), c(H, 2 * d), c(d, H), c(H, p))) { W <- c(W, list(matrix(g[1:prod(a)], a[1], a[2], byrow = TRUE) / sqrt(a[1]), numeric(a[2]))); g <- g[-(1:prod(a))] }
  U <- matrix(floor(n * uniformes(graine + 500000, lot * tours)) + 1, lot); E <- if (beta > 0) matrix(normales(uniformes(graine + 900000, lot * tours * d)), lot * d) else matrix(0, lot * d, tours)
  M <- V <- lapply(W, function(w) 0 * w); et <- function(j) outer(un, W[[j]])
  for (i in 1:tours) {
    x <- A[U[, i], ] - outer(un, m); h <- tanh(x %*% W[[1]] + et(2)); s <- h %*% W[[3]] + et(4); u <- s[, D, drop = FALSE]; l <- s[, d + D, drop = FALSE]; b <- matrix(E[, i], lot, d, byrow = TRUE)
    z <- u + exp(l / 2) * b; k <- tanh(z %*% W[[5]] + et(6))
    e <- 2 * (k %*% W[[7]] + et(8) - x) / lot  # la rétropropagation, de la sortie vers l'entrée
    f3 <- (e %*% t(W[[7]])) * (1 - k^2); dz <- f3 %*% t(W[[5]]); ds <- cbind(dz + beta * u / lot, dz * exp(l / 2) * b / 2 + beta * (exp(l) - 1) / (2 * lot)); f1 <- (ds %*% t(W[[3]])) * (1 - h^2)
    G <- list(crossprod(x, f1), colSums(f1), crossprod(h, ds), colSums(ds), crossprod(z, f3), colSums(f3), crossprod(k, e), colSums(e))
    for (j in 1:8) {
      M[[j]] <- 0.9 * M[[j]] + 0.1 * G[[j]]; V[[j]] <- 0.999 * V[[j]] + 0.001 * G[[j]]^2
      W[[j]] <- W[[j]] - pas * (1 - (i - 1) / tours) * (M[[j]] / (1 - 0.9^i)) / (sqrt(V[[j]] / (1 - 0.999^i)) + 1e-8)
    }
  }
  list(m = m, W = W)
}

# Le prix d'un code : nul si le centre vaut 0 et la largeur 1 ; il monte quand le code s'éloigne, ou devient trop précis.
prix <- function(u, l) rowSums(u^2 + exp(l) - 1 - l) / 2

# Tirer n codes : dans la loi normale simple, ou dans une loi normale qui a la forme du nuage des codes Z.
tirer <- function(n, d, graine, Z = NULL) {
  e <- matrix(normales(uniformes(graine, n * d)), n, d, byrow = TRUE); if (is.null(Z)) return(e)
  plus(e %*% chol(crossprod(moins(Z, colMeans(Z))) / nrow(Z)), colMeans(Z))
}

# Deux juges. L'énergie : 2 x distance moyenne vrai-faux, moins les distances moyennes vrai-vrai et faux-faux (0 : mêmes lois).
distances <- function(A, B) sqrt(pmax(outer(rowSums(A^2), rowSums(B^2), "+") - 2 * A %*% t(B), 0))
energie <- function(F, R) { dedans <- function(A) { D <- distances(A, A); (sum(D) - sum(diag(D))) / (nrow(A) * (nrow(A) - 1)) }; 2 * mean(distances(F, R)) - dedans(F) - dedans(R) }

# Le voisin : on mélange vrais et faux ; le plus proche voisin est-il du même camp ? (50 % : impossible à distinguer ; 100 % : toujours).
voisin <- function(F, R, n = 700) { X <- rbind(F[1:n, ], R[1:n, ]); y <- rep(0:1, each = n); D <- distances(X, X) + diag(1e9, 2 * n); 100 * mean(y[max.col(-D, "first")] == y) }

VRAIES <- TEST[1:1500, ]; MEMOIRE <- new.env()  # les vraies images auxquelles on compare ; les réseaux déjà entraînés
reseau <- function(d, beta, depart = 0) { cle <- paste(d, beta, depart); if (is.null(MEMOIRE[[cle]])) MEMOIRE[[cle]] <- apprendre(APP, d, 930000 + 1009 * d + round(1000 * beta) + 77003 * depart, beta); MEMOIRE[[cle]] }
noter <- function(nom, F) dire(nom, " : énergie ", f(energie(F, VRAIES), 3), ", voisin ", f(voisin(F, VRAIES), 0), " %")
ecart <- function(Z) sqrt(colMeans(moins(Z, colMeans(Z))^2))
etendue <- function(v) paste0("de ", f(min(v), 1), " à ", f(max(v), 1))

partie1 <- function() {
  dire("tirer un code : centre 1, largeur 0.5, hasard -0.4 : ", f(1 - 0.5 * 0.4, 1))
  for (q in list(c(0, 1), c(1, 1), c(0, 0.5), c(1, 0.5))) dire("prix du code, centre ", q[1], ", largeur ", f(q[2], 1), " : ", f(prix(matrix(q[1]), matrix(2 * log(q[2]))), 3))
  v <- matrix(c(0, 2)); w <- matrix(c(4, 6)); dire("énergie, vrais 0 et 2, faux 4 et 6 : 2 x ", f(mean(distances(w, v)), 0), " - 2 - 2 = ", f(energie(w, v), 0))
}

# L'autoencodeur simple : ses codes ne suivent pas la loi normale simple. Que devient un code tiré au hasard ?
partie2 <- function() {
  dire("deux lots de vraies images :"); noter("vraies", TEST[1501:3000, ])
  for (d in c(2, 8)) {
    r <- reseau(d, 0); Z <- centre_largeur(APP, r)$u; R <- decoder(centre_largeur(TEST, r)$u, r)
    dire("code de ", d, " nombres : part gardée ", f(100 * part(TEST, R, r$m), 1), " % ; moyennes ", etendue(colMeans(Z)), ", écarts types ", etendue(ecart(Z)))
    noter("   tirage simple", decoder(tirer(1500, d, 931000 + d), r)); noter("   tirage à la forme du nuage", decoder(tirer(1500, d, 931000 + d, Z), r))
  }
}

# L'autoencodeur variationnel : le prix range les codes autour de zéro ; on tire dans la loi normale simple.
partie3 <- function() {
  for (d in c(2, 8)) {
    r <- reseau(d, 0.1); Z <- centre_largeur(APP, r)$u; R <- decoder(centre_largeur(TEST, r)$u, r)
    dire("code de ", d, " nombres : part gardée ", f(100 * part(TEST, R, r$m), 1), " % ; moyennes ", etendue(colMeans(Z)), ", écarts types ", etendue(ecart(Z)))
    noter("   tirage simple", decoder(tirer(1500, d, 931000 + d), r))
  }
  dire("tirage simple, trois départs : énergie")
  for (d in c(2, 8)) for (beta in c(0, 0.1)) dire("   ", d, " nombres, ", if (beta == 0) "autoencodeur simple" else "variationnel", " : ", ligne(sapply(0:2, function(k) energie(decoder(tirer(1500, d, 931000 + d), reseau(d, beta, k)), VRAIES)), 3))
}

# Une méthode sans réseau : composantes principales, et tirage à la forme du nuage.
partie4 <- function() for (d in c(2, 8, 32)) {
  q <- composantes(APP, d); V <- sweep(q$V, 2, sign(colSums(q$V^3)), "*")  # le signe d'une composante est arbitraire : on le fixe
  noter(paste(d, "composantes, forme du nuage"), plus(tirer(1500, d, 931000 + d, moins(APP, q$m) %*% V) %*% t(V), q$m))
}

# Le bouton beta : copier fidèlement, ou bien ranger les codes ?
partie5 <- function() {
  for (beta in c(0.01, 0.1, 0.5, 2)) {
    r <- reseau(8, beta); q <- centre_largeur(TEST, r); F <- decoder(tirer(1500, 8, 931008), r)
    dire("beta ", beta, " : part gardée ", f(100 * part(TEST, decoder(q$u, r), r$m), 1), " %, prix ", f(mean(prix(q$u, q$l)), 1), ", nombres utiles ", sum(ecart(q$u) > 0.1), " sur 8 ; énergie ", f(energie(F, VRAIES), 3), ", voisin ", f(voisin(F, VRAIES), 0), " %")
  }
}

# Marcher entre deux photos : le milieu de deux codes donne-t-il une image qui ressemble à une vraie ?
partie6 <- function() {
  A <- TEST[1:500, ]; B <- TEST[501:1000, ]; pres <- function(X) mean(apply(distances(X, APP), 1, min))
  dire("milieu des images, point par point : distance à la plus proche vraie photo ", f(pres((A + B) / 2)))
  for (beta in c(0, 0.1)) { r <- reseau(8, beta); a <- centre_largeur(A, r)$u; b <- centre_largeur(B, r)$u; dire(if (beta == 0) "autoencodeur simple" else "variationnel", " : milieu des codes ", f(pres(decoder((a + b) / 2, r))), " ; copies des deux photos ", f(pres(decoder(a, r)))) }
}

# Les salaires de la séance 9.4 : log du salaire, études, expérience. Le décodeur donne une moyenne ; il faut lui rajouter un bruit.
partie7 <- function() {
  D <- read.csv("cps1988.csv"); D <- unname(cbind(log(D$wage), D$education, D$experience)); D <- D[order(uniformes(940001, nrow(D))), ]; A <- D[1:20000, ]; B <- D[-(1:20000), ]
  m <- colMeans(A); s <- ecart(A); Z <- sweep(moins(A, m), 2, s, "/"); grand <- function(z) plus(sweep(z, 2, s, "*"), m)
  mincer <- function(F) { X <- cbind(1, F[, 2], F[, 3], F[, 3]^2 / 100); ligne(solve(crossprod(X), crossprod(X, F[, 1]))[-1], 3) }
  r <- apprendre(Z, 2, 937001, 0.1, H = 48, tours = 4000, lot = 256, pas = 0.01); q <- centre_largeur(Z, r)
  b <- sqrt(colMeans((Z - decoder(q$u + exp(q$l / 2) * tirer(20000, 2, 937101), r))^2)); F <- decoder(tirer(8156, 2, 937201), r)
  N <- sweep(matrix(normales(uniformes(937301, 3 * 8156)), 8156, 3, byrow = TRUE), 2, b, "*")
  dire("vrais salariés, jamais vus : ", mincer(B))
  dire("variationnel, sans bruit : ", mincer(grand(F)), " ; écart type du salaire ", f(ecart(grand(F))[1]), " contre ", f(ecart(B)[1]))
  dire("variationnel, avec bruit : ", mincer(grand(F + N)), " ; écart type du salaire ", f(ecart(grand(F + N))[1]), " ; bruit ", ligne(b))
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
