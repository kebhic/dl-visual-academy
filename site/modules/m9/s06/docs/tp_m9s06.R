# ============================================================================================
#  Module 9, séance 9.6 — Les données inventées aident-elles ?
#  Quand les vraies données manquent, peut-on en fabriquer pour mieux apprendre ? Salaires, crédits, images ; puis des modèles nourris de leurs inventions
#  Partie 1 : nombres inventés ; 2, 3 et 7 : salariés RÉELS (CPS 1988) ; 4 et 5 : crédits RÉELS ; 6 : images RÉELLES ; toutes les lignes ajoutées sont FABRIQUÉES
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m9s06.R        toutes les parties (deux minutes) ;   Rscript tp_m9s06.R 3    une seule partie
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

# Les distances entre deux groupes ; l'énergie de la séance 9.3 (0 : mêmes lois).
distances <- function(A, B) sqrt(pmax(outer(rowSums(A^2), rowSums(B^2), "+") - 2 * A %*% t(B), 0))
energie <- function(F, V) { dedans <- function(A) { D <- distances(A, A); (sum(D) - sum(diag(D))) / (nrow(A) * (nrow(A) - 1)) }; 2 * mean(distances(F, V)) - dedans(F) - dedans(V) }

# Ajouter un bruit normal, de taille h, à un tableau ; créer avec la diffusion de la séance 9.4.
bouger <- function(A, h, graine) { k <- length(A); A + h * matrix(normales(uniformes(graine, k + k %% 2))[1:k], nrow(A), ncol(A), byrow = TRUE) }
diffusion <- function(A, graine, n = nrow(A)) { W <- entrainer(A, graine); creer(function(x, k) avant(entree(x, k, 50), W)[[3]], n, graine + 900000) }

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

# L'équation de Mincer : le rendement des études, et l'erreur type annoncée.
rendement <- function(D) {
  X <- cbind(1, D[, 2], D[, 3], D[, 3]^2 / 100); A <- solve(crossprod(X)); c <- A %*% crossprod(X, D[, 1]); s <- sqrt(sum((D[, 1] - X %*% c)^2) / (nrow(D) - 4))
  list(b = c[2], t = s * sqrt(A[2, 2]), X = X, c = c, s = s)
}

# Inventer m salariés à partir du petit fichier D : profils tirés dans D, salaires donnés par l'équation estimée, plus un bruit.
inventer <- function(D, m, graine) { r <- rendement(D); i <- floor(nrow(D) * uniformes(graine, m)) + 1; cbind(r$X[i, ] %*% r$c + r$s * normales(uniformes(graine + 400000, m)), D[i, -1]) }
petit <- function(graine, n, N) order(uniformes(graine, N))[1:n]

# Les crédits de la séance 6.5 : 3 200 dossiers où puiser, 1 254 pour l'examen ; quinze variables réduites.
moins <- function(X, m) sweep(X, 2, m)
credits <- function() {
  C <- read.csv("credit.csv"); nombre <- function(k) { v <- C[[k]]; s <- sort(v); ifelse(is.na(v), s[(length(s) - 1) %/% 2 + 1], v) }; oui <- function(k, w) as.numeric(C[[k]] == w)
  X <- cbind(nombre("seniority"), nombre("time"), nombre("age"), nombre("expenses"), nombre("income"), as.numeric(is.na(C$income)), log(1 + nombre("assets")), log(1 + nombre("debt")),
             nombre("amount"), nombre("amount") / nombre("price"), oui("records", "yes"), oui("job", "fixed"), oui("job", "partime"), oui("home", "owner"), oui("marital", "married")); X[is.na(X)] <- 0
  o <- order(uniformes(6500, nrow(C))); A <- X[o[1:3200], ]; B <- X[o[-(1:3200)], ]; y <- C$status[o] == "bad"; m <- colMeans(A); s <- sqrt(colMeans(moins(A, m)^2)); r <- function(D) sweep(moins(D, m), 2, s, "/")
  list(A = r(A), B = r(B), ya = y[1:3200], yb = y[-(1:3200)])
}

# Le logit ; « prudence » : une pénalité qui empêche les coefficients de grandir (séance 2.4). Presque nulle par défaut.
logit <- function(X, y, prudence = 0.01) {
  G <- cbind(1, X); w <- numeric(ncol(G)); K <- diag(c(1e-6, rep(prudence, ncol(X))))
  for (i in 1:40) { p <- as.vector(1 / (1 + exp(-G %*% w))); w <- w + as.vector(solve(crossprod(G * (p * (1 - p)), G) + K, crossprod(G, y - p) - K %*% w)) }
  w
}
chance <- function(w, X) as.vector(1 / (1 + exp(-(w[1] + X %*% w[-1]))))

# L'aire (séance 9.2) : un mauvais payeur a-t-il un score plus haut qu'un bon ?
aire <- function(s, y) { b <- sort(s[!y]); mean(findInterval(s[y], b, left.open = TRUE) + findInterval(s[y], b)) / (2 * length(b)) }

# Trois façons d'inventer des dossiers : bouger les vrais ; une loi normale par groupe ; SMOTE, des mauvais payeurs entre deux vrais.
dossiers_bouges <- function(X, y, m, h, graine) { i <- floor(nrow(X) * uniformes(graine, m)) + 1; list(X = rbind(X, bouger(X[i, ], h, graine + 400000)), y = c(y, y[i])) }
dossiers_normaux <- function(X, y, m, graine) {
  F <- X; Y <- y; p <- ncol(X)
  for (g in 0:1) {
    Q <- X[y == g, ]; k <- floor(m * nrow(Q) / nrow(X) + 0.5); C <- crossprod(sweep(Q, 2, colMeans(Q))) / nrow(Q)
    F <- rbind(F, sweep(bouger(matrix(0, k, p), 1, graine + 400000 * g) %*% chol(C + 0.01 * diag(p)), 2, colMeans(Q), "+")); Y <- c(Y, rep(g == 1, k))
  }
  list(X = F, y = Y)
}
smote <- function(X, y, graine, voisins = 5) {
  Q <- X[y, ]; m <- nrow(X) - 2 * nrow(Q); D <- round(distances(Q, Q) + diag(1e9, nrow(Q)), 9); V <- t(apply(D, 1, order))[, 1:voisins]
  u <- en_lignes(uniformes(graine, 3 * m), m, 3); i <- floor(nrow(Q) * u[, 1]) + 1; j <- V[cbind(i, floor(voisins * u[, 2]) + 1)]
  list(X = rbind(X, Q[i, ] + u[, 3] * (Q[j, ] - Q[i, ])), y = c(y, rep(TRUE, m)))
}

# Les images de la séance 9.1 (14 x 14 points) ; les déplacer d'un point, ou les retourner dans un miroir.
images <- function() {
  h <- gzfile("articles.gz", "rb"); o <- matrix(readBin(h, "integer", 12000 * 785, size = 1, signed = FALSE), 785); close(h); G <- o[-1, ] / 255; q <- as.vector(outer(seq(1, 27, 2), 28 * seq(0, 26, 2), "+"))
  list(I = t(G[q, ] + G[q + 1, ] + G[q + 28, ] + G[q + 29, ]) / 4, c = o[1, ])
}
place <- function(a, b) as.vector(outer((0:13 - b) %% 14 + 1, 14 * ((0:13 - a) %% 14), "+"))
PLACES <- list(); for (a in -1:1) for (b in -1:1) PLACES <- c(PLACES, list(place(a, b)))  # la cinquième ne bouge rien
MIROIR <- as.vector(outer(14:1, 14 * (0:13), "+"))

# Un réseau à une couche de 64 neurones, qui reconnaît dix articles (module 1).
classer <- function(A, c, B, graine, H = 64, tours = 2000, lot = 64, pas = 0.005) {
  m <- colMeans(A); w <- normales(uniformes(graine, 206 * H)); un <- rep(1, lot); I <- diag(10)
  W <- list(en_lignes(w[1:(196 * H)], 196, H) / 14, numeric(H), en_lignes(w[-(1:(196 * H))], H, 10) / sqrt(H), numeric(10)); M <- V <- lapply(W, function(a) 0 * a)
  U <- matrix(floor(nrow(A) * uniformes(graine + 500000, lot * tours)) + 1, lot)
  for (i in 1:tours) {
    x <- A[U[, i], ] - outer(un, m); h <- tanh(x %*% W[[1]] + outer(un, W[[2]])); s <- h %*% W[[3]] + outer(un, W[[4]])
    p <- exp(s - s[cbind(1:lot, max.col(s, "first"))]); e <- (p / rowSums(p) - I[c[U[, i]] + 1, ]) / lot; d <- (e %*% t(W[[3]])) * (1 - h^2)
    G <- list(crossprod(x, d), colSums(d), crossprod(h, e), colSums(e))
    for (j in 1:4) {
      M[[j]] <- 0.9 * M[[j]] + 0.1 * G[[j]]; V[[j]] <- 0.999 * V[[j]] + 0.001 * G[[j]]^2
      W[[j]] <- W[[j]] - pas * (1 - (i - 1) / tours) * (M[[j]] / (1 - 0.9^i)) / (sqrt(V[[j]] / (1 - 0.999^i)) + 1e-8)
    }
  }
  lapply(B, function(b) max.col(sweep(tanh(sweep(sweep(b, 2, m) %*% W[[1]], 2, W[[2]], "+")) %*% W[[3]], 2, W[[4]], "+"), "first") - 1)
}

partie1 <- function() {
  x <- c(1, 3, 5, 7); un <- function(nom, v) dire(nom, " : moyenne ", f(mean(v), 1), ", erreur type annoncée ", f(sd(v) / sqrt(length(v)), 3))
  un("quatre vrais nombres", x); un("chacun recopié cent fois", rep(x, each = 100))
  dire("variance après 1, 8 et 20 générations de 10 personnes : ", f(0.9), ", ", f(0.9^8), ", ", f(0.9^20))
}

# De petits fichiers, complétés par des salariés inventés à partir d'eux-mêmes. L'erreur baisse-t-elle ? Et l'erreur annoncée ?
partie2 <- function() {
  vrai <- rendement(TEST)$b; dire("vrai rendement des études : ", f(vrai, 3))
  for (n in c(100, 500)) for (m in if (n == 100) c(0, 1, 10, 100) else c(0, 1, 10)) {
    q <- sapply(0:199, function(i) { D <- TEST[petit(960000 + 31 * i, n, nrow(TEST)), ]; r <- rendement(if (m) rbind(D, inventer(D, m * n, 961000 + 1013 * i)) else D); c(abs(r$b - vrai), r$t) })
    dire(n, " vrais, ", f(m * n, 0), " inventés : erreur moyenne ", f(mean(q[1, ]), 3), " ; erreur type annoncée ", f(mean(q[2, ]), 3), " ; le vrai est dans l'intervalle ", f(100 * mean(q[1, ] < 1.96 * q[2, ]), 0), " fois sur 100")
  }
}

# D'où viennent les inventions ? Du petit fichier lui-même, ou d'un grand fichier que l'on ne pouvait pas nous montrer (séance 9.5).
partie3 <- function() {
  vrai <- rendement(TEST)$b
  q <- sapply(0:19, function(i) { D <- TEST[petit(960000 + 31 * i, 100, nrow(TEST)), ]; abs(c(rendement(D)$b, rendement(inventer(D, 8000, 961000 + 1013 * i))$b, rendement(promettre(APP, 1, 962000 + 2027 * i))$b) - vrai) })
  dire("erreur moyenne, 20 essais : 100 vrais salariés ", f(mean(q[1, ]), 3)); dire("8000 inventés à partir de ces 100 : ", f(mean(q[2, ]), 3)); dire("8155 inventés à partir de 20000 autres, avec promesse : ", f(mean(q[3, ]), 3))
}

# De petits fichiers de crédits. Chaque méthode est comparée au logit appris sur les seuls vrais dossiers ; entre parenthèses, l'erreur type de l'écart.
partie4 <- function() {
  D <- credits()
  for (n in c(60, 200, 1000)) {
    r <- sapply(0:39, function(i) {
      k <- petit(963000 + 31 * i, n, 3200); X <- D$A[k, ]; y <- D$ya[k]; b <- dossiers_bouges(X, y, 2000, 1, 964000 + 1013 * i); g <- dossiers_normaux(X, y, 2000, 965000 + 1013 * i)
      sapply(list(logit(X, y), logit(b$X, b$y), logit(g$X, g$y), logit(X, y, 10)), function(w) aire(chance(w, D$B), D$yb))
    })
    m <- f(rowMeans(r), 3); e <- f(apply(r[-1, ] - rep(r[1, ], each = 3), 1, sd) / sqrt(40), 3)
    dire(f(n, 0), " dossiers : seuls ", m[1], " ; + 2000 bougés ", m[2], " (", e[1], ") ; + 2000 normaux ", m[3], " (", e[2], ") ; sans rien inventer, avec prudence ", m[4], " (", e[3], ")")
  }
}

# Les mauvais payeurs sont rares : faut-il en inventer pour équilibrer ?
partie5 <- function() {
  D <- credits(); yb <- D$yb; dire(f(100 * mean(D$ya), 1), " % de mauvais payeurs pour apprendre ; ", f(100 * mean(yb), 1), " % à l'examen")
  s <- smote(D$A, D$ya, 966001); p <- chance(logit(D$A, D$ya), D$B); q <- chance(logit(s$X, s$y), D$B)
  un <- function(nom, p) dire(nom, " : aire ", f(aire(p, yb), 3), " ; chance moyenne annoncée ", f(100 * mean(p), 1), " % ; erreur des chances ", f(mean((p - yb)^2), 3), " ; repérés au seuil de 50 % : ", f(100 * mean(p[yb] > 0.5), 0), " %, bons payeurs refusés ", f(100 * mean(p[!yb] > 0.5), 0), " %")
  un("vrais dossiers", p); un(paste0("SMOTE, ", nrow(s$X) - nrow(D$A), " inventés"), q); t <- sort(p)[length(p) - sum(q > 0.5)]
  dire("vrais dossiers, seuil abaissé à ", f(100 * t, 0), " % : repérés ", f(100 * mean(p[yb] > t), 0), " %, bons payeurs refusés ", f(100 * mean(p[!yb] > t), 0), " %")
}

# Mille photos ; on ajoute leurs copies déplacées d'un point, ou leur image dans un miroir. L'examen : photos bien centrées, puis photos déplacées.
partie6 <- function() {
  o <- images(); A <- o$I[1:1000, ]; y <- o$c[1:1000]; B <- o$I[8001:12000, ]; z <- o$c[8001:12000]; k <- floor(8 * uniformes(967001, 4000)); k <- k + (k >= 4) + 1
  BD <- t(sapply(1:4000, function(i) B[i, PLACES[[k[i]]]])); empiler <- function(L) do.call(rbind, lapply(L, function(p) A[, p]))
  un <- function(nom, X, t) { v <- sapply(0:2, function(i) sapply(classer(X, t, list(B, BD), 968000 + 7919 * i), function(r) mean(r == z))); dire(nom, " : photos centrées ", f(100 * mean(v[1, ]), 1), " % ; photos déplacées ", f(100 * mean(v[2, ]), 1), " %") }
  un("1000 vraies photos", A, y); un("+ 8000 copies déplacées", empiler(PLACES), rep(y, 9)); un("+ 1000 copies en miroir", empiler(list(1:196, MIROIR)), rep(y, 2))
}

# Un modèle apprend sur 1 000 vrais salariés, en invente 1 000 ; le suivant apprend sur ces inventions ; et ainsi de suite.
partie7 <- function() {
  un <- function(nom, F) { s <- f(sqrt(colMeans(sweep(F, 2, colMeans(F))^2))); dire(nom, " : écart type du salaire ", s[1], ", des études ", s[2], ", de l'expérience ", s[3], " ; énergie ", f(energie(F, ZT[1:2000, ]), 3)) }
  vrais <- Z[1:1000, ]; un("1000 vrais salariés", vrais); premier <- diffusion(vrais, 960001 + 7919, 1000)
  for (garder in c(FALSE, TRUE)) {
    F <- premier; nom <- if (garder) "inventions et vrais" else "inventions seules"
    for (t in 1:6) { if (t > 1) F <- diffusion(if (garder) rbind(vrais, F) else F, 960001 + 7919 * t, 1000); if (t %in% c(1, 3, 6)) un(paste0(nom, ", génération ", t), F) }
  }
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
