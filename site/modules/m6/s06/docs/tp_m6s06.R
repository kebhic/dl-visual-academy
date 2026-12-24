# ============================================================================================
#  Module 6, séance 6.6 — Prévoir n'est pas expliquer
#  Mesurer l'effet d'une formation : une expérience, une comparaison naïve, une régression, puis le « double machine learning »
#  Partie 1 : nombres inventés ; 2, 3, 5, 6 : données RÉELLES (National Supported Work, États-Unis, 1975-1978) ; 4 : SIMULATION ; 7 : données RÉELLES (CPS 1988)
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m6s06.R        toutes les parties (quelques minutes) ;   Rscript tp_m6s06.R 3    une seule partie
# ============================================================================================
invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
f <- function(v, k = 2) sprintf(paste0("%.", k, "f"), ifelse(abs(v) < 0.5 * 10^-k, 0, v))
dire <- function(...) cat(..., "\n", sep = "")

# Générateur de Park et Miller : x <- 16807 x mod (2^31 - 1) ; dix valeurs jetées. Uniformes, puis normales (Box et Muller).
uniformes <- function(graine, n) {
  x <- graine; u <- numeric(n + 10)
  for (i in seq_len(n + 10)) { x <- (16807 * x) %% 2147483647; u[i] <- x / 2147483647 }
  u[-(1:10)]
}
normales <- function(graine, n) { u <- matrix(uniformes(graine, 2 * n), 2); sqrt(-2 * log(u[1, ])) * cos(2 * pi * u[2, ]) }

# L'expérience : 185 chômeurs formés et 260 témoins, tirés au sort. L'enquête : 15 992 hommes, non formés, pris dans la population.
VARIABLES <- c("age", "educ", "black", "hisp", "marr", "nodegree", "re74", "re75")  # âge, études, noir, hispanique, marié, sans diplôme, gains 1974 et 1975
E <- read.csv("experience.csv"); Q <- read.csv("enquete.csv"); XE <- as.matrix(E[, VARIABLES]); DE <- E$treat; YE <- E$re78; XQ <- as.matrix(Q[, VARIABLES])
# Le « faux groupe témoin » : les 185 formés de l'expérience, comparés aux hommes de l'enquête.
X <- unname(rbind(XE[DE == 1, ], XQ)); D <- c(DE[DE == 1], Q$treat); Y <- c(YE[DE == 1], Q$re78); XE <- unname(XE); XQ <- unname(XQ)
expit <- function(z) 1 / (1 + exp(-z))

# Régression : effet de la première colonne, erreur type robuste (White), R2.
regression <- function(A, y) {
  Z <- cbind(1, A); V <- solve(crossprod(Z), tol = 1e-30); b <- V %*% crossprod(Z, y); e <- as.vector(y - Z %*% b)
  c(b[2], sqrt((V %*% crossprod(Z, Z * e^2) %*% V)[2, 2]), 1 - mean(e^2) / mean((y - mean(y))^2))
}
# Variables d'un modèle linéaire : âge au carré, et indicatrices « aucun gain » (gains : colonnes 7 et 8, si elles sont là).
enrichir <- function(A) cbind(A, A[, 1]^2, if (ncol(A) > 6) (A[, 7:ncol(A)] == 0) + 0)

# Un arbre : à chaque niveau, chaque groupe cherche la question « variable <= seuil ? » qui réduit le plus la somme des carrés.
# X : entiers ; w : poids ; prof : profondeur ; feuille : effectif minimal.
arbre <- function(X, t, w, prof, feuille) {
  bas <- apply(X, 2, min); Q <- X - rep(bas, each = nrow(X)); taille <- apply(Q, 2, max) + 1
  variable <- seuil <- valeur <- numeric(2^(prof + 1)); noeud <- rep(1, length(t)); wt <- w * t; som <- cbind(w, wt)
  for (d in 0:prof) {
    a <- 2^d; i <- which(noeud >= a); k <- noeud[i] - a + 1; N <- S <- numeric(a); r <- rowsum(som[i, , drop = FALSE], k); g <- as.integer(rownames(r)); N[g] <- r[, 1]; S[g] <- r[, 2]
    valeur[a:(2 * a - 1)] <- ifelse(N > 0, S / pmax(N, 1), 0); if (d == prof) break
    meilleur <- rep(1e-9, a); v <- c <- numeric(a)
    for (j in seq_len(ncol(X))) {
      if (taille[j] < 2) next
      cle <- (Q[i, j]) * a + k; r <- rowsum(som[i, , drop = FALSE], cle); g <- as.integer(rownames(r)); nl <- sl <- matrix(0, a, taille[j]); nl[g] <- r[, 1]; sl[g] <- r[, 2]
      for (b in seq_len(taille[j])[-1]) { nl[, b] <- nl[, b] + nl[, b - 1]; sl[, b] <- sl[, b] + sl[, b - 1] }
      nl <- nl[, -taille[j], drop = FALSE]; sl <- sl[, -taille[j], drop = FALSE]; nr <- N - nl; sr <- S - sl
      gain <- ifelse(nl >= feuille & nr >= feuille, sl^2 / pmax(nl, 1) + sr^2 / pmax(nr, 1) - S^2 / pmax(N, 1), -1)
      e <- gain[cbind(1:a, max.col(gain, "first"))]; q <- e > meilleur + 1e-9; pos <- max.col(gain >= e - 1e-9, "first")
      meilleur[q] <- e[q]; v[q] <- j; c[q] <- pos[q] - 1 + bas[j]
    }
    variable[a:(2 * a - 1)] <- v; seuil[a:(2 * a - 1)] <- c; coupe <- v[k] > 0; z <- i[coupe]; n <- noeud[z]
    noeud[i[!coupe]] <- 0; noeud[z] <- 2 * n + (X[cbind(z, variable[n])] > seuil[n])
  }
  list(variable = variable, seuil = seuil, valeur = valeur, prof = prof)
}
suivre <- function(A, X) {
  n <- rep(1, nrow(X))
  for (d in seq_len(A$prof)) { z <- which(A$variable[n] > 0 & n < 2^A$prof); n[z] <- 2 * n[z] + (X[cbind(z, A$variable[n[z]])] > A$seuil[n[z]]) }
  A$valeur[n]
}

# Le boosting : B petits arbres sur des variables coupées en 32 classes au plus. Il rend une fonction. binaire = TRUE : une probabilité (pas de Newton).
boosting <- function(X, y, B = 100, prof = 2, pas = 0.1, feuille = 10, binaire = FALSE) {
  c <- lapply(seq_len(ncol(X)), function(j) unique(sort(X[, j])[(nrow(X) * (1:31)) %/% 32 + 1]))
  classes <- function(A) sapply(seq_along(c), function(j) findInterval(A[, j], c[[j]], left.open = TRUE))
  Z <- classes(X); m <- mean(y); L <- list(); b <- if (binaire) log(m / (1 - m)) else m; F <- rep(b, length(y)); w <- rep(1, length(y))
  for (k in seq_len(B)) {
    if (binaire) w <- expit(F) * (1 - expit(F))
    L[[k]] <- arbre(Z, if (binaire) (y - expit(F)) / w else y - F, w, prof, feuille); F <- F + pas * suivre(L[[k]], Z)
  }
  function(A) { Q <- classes(A); v <- b + pas * Reduce(`+`, lapply(L, suivre, Q)); if (binaire) expit(v) else v }
}
logit <- function(X, y) {
  m <- colMeans(X); s <- sqrt(colMeans((X - rep(m, each = nrow(X)))^2)); r <- function(A) cbind(1, (A - rep(m, each = nrow(A))) / rep(s, each = nrow(A))); Z <- r(X); b <- rep(0, ncol(Z))
  for (k in 1:25) { p <- expit(as.vector(Z %*% b)); b <- b + as.vector(solve(crossprod(Z, Z * (p * (1 - p))), crossprod(Z, y - p), tol = 1e-30)) }
  function(A) expit(as.vector(r(A) %*% b))
}
lineaire <- function(X, y) { Z <- cbind(1, X); b <- solve(crossprod(Z), crossprod(Z, y), tol = 1e-30); function(A) as.vector(cbind(1, A) %*% b) }

# Croiser : chaque personne est prévue par un modèle qui ne l'a jamais vue.
plis <- function(n, K, graine) { r <- integer(n); r[order(uniformes(graine, n))] <- (seq_len(n) - 1) %% K; r }
croiser <- function(apprendre, X, y, k, garder = rep(TRUE, length(y))) {
  p <- numeric(length(y)); for (j in sort(unique(k))) p[k == j] <- apprendre(X[k != j & garder, , drop = FALSE], y[k != j & garder])(X[k == j, , drop = FALSE]); p
}

# Double machine learning, modèle partiellement linéaire : on retire de y et de d ce que x prévoit, puis on compare les restes.
double_ml <- function(y, d, x, k, apprendre) { u <- y - croiser(apprendre, x, y, k); v <- d - croiser(apprendre, x, d, k); t <- sum(u * v) / sum(v^2); c(t, sqrt(sum((u - t * v)^2 * v^2)) / sum(v^2)) }

# Effet moyen sur les formés, doublement robuste. m : gain prévu sans formation ; e : probabilité d'être formé. On écarte e < bas et e > 0,9.
effet_formes <- function(X, D, Y, methode, graine = 6600, K = 5, bas = 0.01) {
  k <- plis(length(Y), K, graine)
  if (methode == "linéaire") { m <- croiser(lineaire, enrichir(X), Y, k, D == 0); e <- croiser(logit, enrichir(X), D, k) }
  else { m <- croiser(function(A, y) boosting(A, y, prof = 3, feuille = 20), X, Y, k, D == 0); e <- croiser(function(A, y) boosting(A, y, feuille = 5, binaire = TRUE), X, D, k) }
  g <- e >= bas & e <= 0.9; d <- D[g]; r <- (Y - m)[g]; o <- (e / (1 - e))[g] * (1 - d); a <- sum(d * r) / sum(d); b <- sum(o * r) / sum(o)
  s <- d * (r - a) / mean(d) - o * (r - b) / mean(o); c(a - b, sqrt(mean(s^2) / length(d)), sum(d), sum(1 - d))
}
montre <- function(v) paste0(f(v[1], 0), " (erreur type ", f(v[2], 0), ")")

# Un monde simulé où l'effet vrai est 0,5. x agit sur d et sur y, par des courbes. Trente échantillons de 1 000 personnes.
monde <- function(graine, n = 1000) {
  x <- matrix(uniformes(graine, 5 * n), n); e <- matrix(normales(graine + 50, 2 * n), n); d <- sin(pi * x[, 1]) + (x[, 2] > 0.5) + 0.7 * e[, 1]
  list(x = x, d = d, y = 0.5 * d + 2 * sin(pi * x[, 1]) + 2 * (x[, 2] > 0.5) + x[, 3] + e[, 2])
}

partie1 <- function() {
  n <- rbind(c(80, 20), c(20, 80)); m <- rbind(c(6, 5), c(11, 10)); a <- colSums(n * m) / colSums(n)
  dire("formés ", f(a[1], 0), ", non formés ", f(a[2], 0), " : écart brut ", f(a[1] - a[2], 0), " ; dans chaque groupe : ", f(m[1, 1] - m[1, 2], 0), " et ", f(m[2, 1] - m[2, 2], 0))
  v <- c(-1, 1, -1, 1); u <- c(-1.5, 2.5, -2.5, 1.5); dire("restes : somme des produits ", f(sum(u * v), 0), ", somme des carrés ", f(sum(v * v), 0), ", effet ", f(sum(u * v) / sum(v * v), 0))
}

partie2 <- function() {
  a <- YE[DE == 1]; b <- YE[DE == 0]; t <- mean(a) - mean(b); s <- sqrt(var(a) / length(a) + var(b) / length(b))
  dire("expérience : formés ", f(mean(a), 0), " (", length(a), "), témoins ", f(mean(b), 0), " (", length(b), ") ; effet ", montre(c(t, s)), " ; de ", f(t - 1.96 * s, 0), " à ", f(t + 1.96 * s, 0))
  u <- matrix(uniformes(6620, 2000 * length(YE)), length(YE)); h <- apply(u, 2, function(v) { o <- order(v); mean(YE[o[1:185]]) - mean(YE[o[186:445]]) })
  dire("2000 faux tirages au sort : écart aussi grand ", f(100 * mean(abs(h) >= abs(t) - 1e-9), 1), " % du temps")
  dire("expérience, avec contrôles : ", montre(regression(cbind(DE, enrichir(XE)), YE)))
}

partie3 <- function() {
  noms <- c("âge", "études", "noirs (%)", "hispaniques (%)", "mariés (%)", "sans diplôme (%)", "gains 1974", "gains 1975")
  for (j in 1:8) {
    c <- if (grepl("%", noms[j])) 100 else 1; q <- if (j <= 2) 1 else 0
    dire(noms[j], " : formés ", f(c * mean(XE[DE == 1, j]), q), " ; témoins tirés au sort ", f(c * mean(XE[DE == 0, j]), q), " ; enquête ", f(c * mean(XQ[, j]), q))
  }
  dire("formés contre enquête, écart brut : ", f(mean(Y[D == 1]) - mean(Y[D == 0]), 0)); L <- list("régression, sans les gains passés" = X[, 1:6], "régression, avec les gains passés" = X)
  for (n in names(L)) { r <- regression(cbind(D, enrichir(L[[n]])), Y); dire(n, " : ", montre(r), " ; R2 ", f(r[3])) }
}

partie4 <- function() {
  r <- sapply(6630:6659, function(g) {
    M <- monde(g); b <- boosting(cbind(M$d, M$x), M$y); q <- sort(M$d)[c(250, 750)]; h <- sapply(q, function(v) mean(b(cbind(v, M$x))))
    t <- double_ml(M$y, M$d, M$x, plis(1000, 5, g + 100), boosting)
    c(regression(cbind(M$d), M$y)[1], regression(cbind(M$d, M$x), M$y)[1], (h[2] - h[1]) / (q[2] - q[1]), t[1], abs(t[1] - 0.5) <= 1.96 * t[2])
  })
  noms <- c("écart brut", "régression linéaire", "boosting, effet partiel de d", "double machine learning")
  for (j in 1:4) dire(noms[j], " : moyenne ", f(mean(r[j, ])), ", écart type ", f(sqrt(mean((r[j, ] - mean(r[j, ]))^2))))
  dire("intervalles à 95 % du double machine learning qui contiennent 0.5 : ", sum(r[5, ]), " sur 30")
}

partie5 <- function() for (c in c(8, 6)) for (m in c("linéaire", "boosting")) {
  r <- effet_formes(X[, 1:c], D, Y, m)
  dire(if (c == 8) "toutes les variables" else "sans les gains passés", ", ", m, " : effet ", montre(r), " ; ", r[3], " formés, ", r[4], " hommes de l'enquête gardés")
}

# Un faux effet : les gains de 1975 précèdent la formation ; elle ne peut pas les avoir changés.
partie6 <- function() {
  dire("gains de 1975, expérience : ", montre(regression(cbind(DE, enrichir(XE[, 1:7])), XE[, 8])))
  for (m in c("linéaire", "boosting")) dire("gains de 1975, formés contre enquête, ", m, " : ", montre(effet_formes(X[, 1:7], D, X[, 8], m)))
}

# Retour au salaire (séance 6.2) : 16 000 hommes, une année d'études de plus.
partie7 <- function() {
  L <- read.csv("cps1988.csv", stringsAsFactors = FALSE); L <- L[order(uniformes(6200, nrow(L)))[1:16000], ]; y <- log(L$wage); s <- L$education
  x <- cbind(L$experience, L$ethnicity == "afam", L$smsa == "yes", L$parttime == "yes", L$region == "midwest", L$region == "south", L$region == "west") + 0
  r <- regression(cbind(s, x, x[, 1]^2), y); dire("une année d'études : régression ", f(100 * r[1]), " % (erreur type ", f(100 * r[2]), ")")
  r <- double_ml(y, s, x, plis(16000, 5, 6670), function(A, z) boosting(A, z, prof = 3, feuille = 20)); dire("une année d'études : double machine learning ", f(100 * r[1]), " % (erreur type ", f(100 * r[2]), ")")
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
