# ============================================================================================
#  Module 3, séance 3.7 — Qu'est-ce qui annonce un changement de niveau ?
#  Les huit groupes de l'indice ; expliquer et prévoir avec la monnaie et le dinar (ARDL)
#  Données RÉELLES (ONS, Banque d'Algérie), sauf la partie 4 et les bornes de la partie 6 (SIMULÉES)
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m3s07.R        toutes les parties ;   Rscript tp_m3s07.R 5    une seule partie
# ============================================================================================
M <- 2147483647
f <- function(v, k = 3) { v[abs(v) < 0.5 * 10^-k] <- 0; sprintf(paste0("%.", k, "f"), v) }
ligne <- function(nom, v, k = 3) cat(nom, " : ", paste(f(v, k), collapse = " "), "\n", sep = "")
dire <- function(...) cat(..., "\n", sep = "")

# Générateur de Park et Miller : x <- 16807 x mod (2^31 - 1) ; dix valeurs jetées ; loi normale par l'inverse de sa
# fonction de répartition.
normales <- function(graine, n) {
  x <- graine; u <- numeric(n + 10)
  for (i in seq_len(n + 10)) { x <- (16807 * x) %% M; u[i] <- x / M }
  qnorm(u[-(1:10)])
}

# Calendrier hégirien arithmétique (tabulaire) : 354 ou 355 jours, 11 années abondantes sur 30.
# Date grégorienne du 1er jour d'un mois hégirien ; 1948439,5 = 1er muharram de l'an 1 (jour julien).
date_hegire <- function(an, mois) {
  jj <- 1 + ceiling(29.5 * (mois - 1)) + (an - 1) * 354 + floor((3 + 11 * an) / 30) + 1948439.5 - 1
  as.Date(jj - 2440587.5, origin = "1970-01-01")
}

# Part de Ramadan de chaque mois : r[1] = décembre 2001, r[t + 1] = mois t (t = 1 : janvier 2002).
parts_ramadan <- function(n) {
  A <- date_hegire(1420:1450, 9); B <- date_hegire(1420:1450, 10)
  sapply(0:(n - 1), function(k) {
    an <- 2002 + (k - 1) %/% 12; q <- (k - 1) %% 12 + 1
    d0 <- as.Date(sprintf("%d-%02d-01", an, q)); d1 <- as.Date(sprintf("%d-%02d-01", an + q %/% 12, q %% 12 + 1))
    sum(pmax(0, as.numeric(pmin(d1, B)) - as.numeric(pmax(d0, A)))) / as.numeric(d1 - d0)
  })
}

# Les huit groupes de l'indice (297 mois, janvier 2002 à septembre 2026) et leurs poids ; w somme à 1.
x <- read.csv("ipc_groupes_2002_2026.csv", nrows = 298); GROUPES <- names(x)[2:9]
w <- as.numeric(x[1, 2:9]) / 1000; G <- as.matrix(x[-1, 2:9]); dimnames(G) <- NULL; I <- x[-1, 10]
r <- parts_ramadan(length(I) + 13)

# La monnaie M2 (jusqu'à décembre 2024) et le dinar, en logarithmes ; panier : moitié dollar, moitié euro.
x <- read.csv("monnaie_change_2001_2026.csv")[13:309, ]
P <- log(I); m2 <- log(as.numeric(x$m2[!is.na(x$m2)])); e <- (log(x$usd) + log(x$eur)) / 2

# Taux de variation mensuel en % ; racine de l'erreur quadratique moyenne ; variation cumulée en %.
taux <- function(J) c(NA, 100 * (J[-1] / J[-length(J)] - 1))
rmse <- function(v) sqrt(mean(v^2))
cumul <- function(q) 100 * (prod(1 + q / 100) - 1)
pi <- taux(I); pg <- apply(G, 2, taux)

# Moindres carrés : coefficients, écarts-types, somme des carrés des résidus, nombre d'observations.
mco <- function(X, y) {
  V <- solve(crossprod(X)); b <- as.vector(solve(crossprod(X), crossprod(X, y))); n <- nrow(X); k <- ncol(X); scr <- sum((y - X %*% b)^2)
  list(b = b, se = sqrt(scr / (n - k) * diag(V)), scr = scr, n = n, k = k)
}

# La référence du projet : 12 mois, deux retards, r_t et r_{t-1} ; estimée sur les fin premiers mois.
mois <- function(t) diag(12)[(t - 1) %% 12 + 1, , drop = FALSE]
reference <- function(y, fin) { t <- 4:fin; mco(cbind(mois(t), y[t - 1], y[t - 2], r[t + 1], r[t]), y[t]) }

# Prévision itérée de la référence : o mois connus, les H mois suivants.
prevoir <- function(b, y, o, H) {
  y1 <- y[o]; y2 <- y[o - 1]; out <- numeric(H)
  for (h in 1:H) { t <- o + h; v <- b[(t - 1) %% 12 + 1] + b[13] * y1 + b[14] * y2 + b[15] * r[t + 1] + b[16] * r[t]; y2 <- y1; y1 <- v; out[h] <- v }
  out
}

# Somme des groupes : on prévoit chaque indice de groupe, on additionne avec les poids, puis on calcule le taux d'ensemble.
prevoir_groupes <- function(B, o, H) {
  J <- Reduce(`+`, lapply(1:8, function(g) w[g] * G[o, g] * cumprod(1 + prevoir(B[[g]], pg[, g], o, H) / 100)))
  taux(c(sum(G[o, ] * w), J))[-1]
}

# Statistique t de la moyenne d'un écart d_t, avec la variance de Newey et West (h - 1 retards).
t_nw <- function(d, h) {
  n <- length(d); u <- d - mean(d); v <- sum(u^2) / n
  if (h > 1) for (l in 1:(h - 1)) if (l < n) v <- v + 2 * (1 - l / h) * sum(u[(l + 1):n] * u[1:(n - l)]) / n
  mean(d) / sqrt(v / n)
}

# Modèle ARDL sous forme à correction d'erreur. À gauche : 100 (p_t - p_{t-1}). À droite : 12 mois, r_t, r_{t-1}, les trois
# niveaux p, m, e du mois précédent (si niveaux), puis j1 variations passées de p, j2 variations de m et j3 de e
# (en commençant par celle du mois). Même premier mois (t = 8) pour tous les choix de j.
colonnes <- function(j, t, p, m, e, niveaux = TRUE) {
  X <- cbind(mois(t), r[t + 1], r[t]); if (niveaux) X <- cbind(X, p[t - 1], m[t - 1], e[t - 1])
  for (k in seq_len(j[1])) X <- cbind(X, 100 * (p[t - k] - p[t - k - 1]))
  for (k in seq_len(j[2]) - 1) X <- cbind(X, 100 * (m[t - k] - m[t - k - 1]))
  for (k in seq_len(j[3]) - 1) X <- cbind(X, 100 * (e[t - k] - e[t - k - 1]))
  X
}
ardl <- function(j, debut, fin, niveaux = TRUE) { t <- max(debut, 8):fin; mco(colonnes(j, t, P, m2, e, niveaux), 100 * (P[t] - P[t - 1])) }

# Résumé : coefficient de rappel alpha (en part du déséquilibre par mois), son t, élasticités de long terme, F des trois niveaux.
resume <- function(j, debut, fin) {
  A <- ardl(j, debut, fin); S <- ardl(j, debut, fin, FALSE); F <- ((S$scr - A$scr) / 3) / (A$scr / (A$n - A$k))
  list(alpha = A$b[15] / 100, t = A$b[15] / A$se[15], theta = -A$b[16:17] / A$b[15], F = F, n = A$n, A = A)
}

# Choix des retards : critère d'Akaike n ln(SCR/n) + 2k, sur 2002-2020 seulement.
choisir <- function(fin) {
  C <- expand.grid(j3 = 0:4, j2 = 0:4, j1 = 0:5)[, 3:1]
  aic <- apply(C, 1, function(j) { a <- ardl(j, 1, fin); a$n * log(a$scr / a$n) + 2 * a$k })
  list(j = as.numeric(C[which.min(aic), ]), n = nrow(C))
}

# Prévision de l'inflation cumulée sur H mois. avenir = FALSE : dinar inchangé, M2 au rythme de ses douze derniers mois ;
# avenir = TRUE : on donne au modèle les vraies valeurs futures de M2 et du dinar.
prevoir_ardl <- function(b, j, o, H, avenir = FALSE) {
  p <- c(P[1:o], numeric(H))
  m <- if (avenir) m2[1:(o + H)] else c(m2[1:o], m2[o] + (1:H) * (m2[o] - m2[o - 12]) / 12)
  c_ <- if (avenir) e[1:(o + H)] else c(e[1:o], rep(e[o], H))
  for (t in o + 1:H) p[t] <- p[t - 1] + sum(colonnes(j, t, p, m, c_) * b) / 100
  100 * (exp(p[o + H] - p[o]) - 1)
}

# Bornes simulées : p est une marche au hasard sans lien avec les deux autres variables, qui sont des bruits blancs (borne basse)
# ou des marches au hasard (borne haute). On calcule F à chaque fois ; ses quantiles sont les valeurs critiques.
bornes <- function(n = 228, reps = 2000) {
  z <- matrix(normales(3702, 3 * n * reps), n)
  sapply(c(basse = 1, haute = 2), function(cas) {
    F <- sapply(1:reps, function(k) {
      q <- z[, 3 * k - 2:0]; y <- cumsum(q[, 1]); d <- q[-1, 1]; x <- if (cas == 1) q[, 2:3] else apply(q[, 2:3], 2, cumsum)
      X <- cbind(1, y[-n], x[-n, ], diff(x)); s1 <- mco(X, d)$scr; s0 <- mco(X[, c(1, 5, 6)], d)$scr; ((s0 - s1) / 3) / (s1 / (n - 7))
    })
    sort(F)[round(reps * c(0.90, 0.95, 0.99))]
  })
}

# Trois périodes : validation 2018-2020, test 2021-2025, neuf mois de 2026. Modèles réestimés chaque janvier.
PERIODES <- list("validation 2018-2020" = c(192, 228), "test 2021-2025" = c(228, 288), "neuf mois de 2026" = c(288, 297))
JOUR <- new.env()                                       # les retards choisis (calculés une seule fois)
retards <- function() { if (is.null(JOUR$r)) JOUR$r <- choisir(228); JOUR$r }
janvier <- function(o) 12 * (o %/% 12)

partie1 <- function() {
  dire("Données réelles (ONS, Banque d'Algérie)")
  dire("moyenne pondérée des groupes, écart maximal avec l'indice publié : ", f(max(abs(G %*% w - I))))
  ligne("poids effectifs, janvier 2002", 100 * w * G[1, ] / I[1], 1); ligne("poids effectifs, décembre 2025", 100 * w * G[288, ] / I[288], 1)
  for (a in 2019:2026) {
    k <- 12 * (a - 2002); n <- if (a < 2026) 12 else 9; J <- colMeans(G[k + 1:n, ]); K <- colMeans(G[k - 12 + 1:n, ]); c <- 100 * w * (J - K) / sum(K * w)
    dire(a, if (n == 12) "" else " (9 mois)", " : alimentation ", f(c[1], 2), ", divers ", f(c[8], 2), ", six autres ", f(sum(c[2:7]), 2), ", ensemble ", f(sum(c), 2))
  }
}

partie2 <- function() for (g in 1:9) {
  A <- reference(if (g == 9) pi else pg[, g], 228); s <- sqrt(A$scr / (A$n - 16)); b <- A$b[13:16]; t <- b / A$se[13:16]
  dire(sprintf("%-12s", if (g == 9) "ensemble" else GROUPES[g]), " phi_1 ", f(b[1], 2), ", phi_2 ", f(b[2], 2), ", Ramadan ", f(b[3], 2), " (t = ", f(t[3], 1),
       "), mois suivant ", f(b[4], 2), " (t = ", f(t[4], 1), "), sigma ", f(s, 2))
}

partie3 <- function() for (nom in names(PERIODES)) for (H in c(1, 3, 12)) {
  a <- PERIODES[[nom]][1]; b <- PERIODES[[nom]][2]; if (b - H - a < 1) next
  O <- a:(b - H); A <- lapply(unique(janvier(O)), function(q) list(b = reference(pi, q)$b, B = lapply(1:8, function(g) reference(pg[, g], q)$b))); names(A) <- unique(janvier(O))
  v <- sapply(O, function(o) cumul(pi[o + 1:H])); m <- function(o) A[[as.character(janvier(o))]]
  d <- v - sapply(O, function(o) cumul(prevoir(m(o)$b, pi, o, H))); s <- v - sapply(O, function(o) cumul(prevoir_groupes(m(o)$B, o, H)))
  dire(nom, sprintf(", %2d mois (%d prévisions) : ensemble ", H, length(O)), f(rmse(d)), ", somme des groupes ", f(rmse(s)), ", t du gain ", f(t_nw(d^2 - s^2, H), 2))
}

partie4 <- function() {
  n <- 228; reps <- 500; z <- matrix(normales(3701, 2 * n * reps), n)       # colonnes : y1, x1, y2, x2, ...
  for (nom in c("marches au hasard, en niveau", "les mêmes, en variations")) {
    D <- if (nom == "les mêmes, en variations") z else apply(z, 2, cumsum)
    Q <- sapply(1:reps, function(k) { y <- D[, 2 * k - 1]; A <- mco(cbind(1, D[, 2 * k]), y); c(abs(A$b[2] / A$se[2]), 1 - A$scr / sum((y - mean(y))^2)) })
    dire(nom, " (simulées) : |t| > 1.96 dans ", f(100 * mean(Q[1, ] > 1.959964), 1), " % des cas ; R2 médian ", f(median(Q[2, ])), ", R2 > 0.5 dans ", f(100 * mean(Q[2, ] > 0.5), 1), " %")
  }
  t <- 1:228; X <- cbind(1, m2[t], e[t]); A <- mco(X, P[t]); u <- as.vector(P[t] - X %*% A$b)
  dire("données réelles, p sur m et e, 2002-2020 : coefficients ", f(A$b[2]), " et ", f(A$b[3]), ", R2 ", f(1 - A$scr / sum((P[t] - mean(P[t]))^2)), ", autocorrélation des résidus ", f(sum(u[-1] * u[-228]) / sum(u^2)))
}

partie5 <- function() {
  C <- retards(); j <- C$j; Z <- resume(j, 1, 228); A <- Z$A
  dire(C$n, " choix essayés sur 2002-2020 ; retenu : ", j[1], " variation passée de p, ", j[2], " de m, ", j[3], " de e")
  dire("observations ", Z$n, ", coefficients ", A$k, ", sigma ", f(sqrt(A$scr / (A$n - A$k))))
  ligne("Ramadan : r_t, r_{t-1}", A$b[13:14]); ligne("niveaux p, m, e", A$b[15:17]); ligne("t des niveaux", (A$b / A$se)[15:17], 2); ligne("variations de m", A$b[18:A$k])
  dire("rappel : alpha ", f(Z$alpha, 4), " par mois (t = ", f(Z$t, 2), "), demi-vie ", f(log(0.5) / log(1 + Z$alpha), 1), " mois")
  dire("long terme : élasticité à M2 ", f(Z$theta[1]), ", au dinar ", f(Z$theta[2]), " ; F des trois niveaux ", f(Z$F, 2))
}

partie6 <- function() {
  B <- bornes(); T <- cbind(basse = c(3.17, 3.79, 5.15), haute = c(4.14, 4.85, 6.36)); j <- retards()$j
  for (nom in c("basse", "haute")) dire("borne ", nom, " à 10, 5 et 1 % : simulée ", paste(f(B[, nom], 2), collapse = " "), " ; table de Pesaran, Shin et Smith ", paste(f(T[, nom], 2), collapse = " "))
  for (p in list(list("2002-2020", 1, 228), list("2002-2024", 1, 276), list("2011-2021", 109, 240))) {
    F <- resume(j, p[[2]], p[[3]])$F
    dire(p[[1]], " : F = ", f(F, 2), ", ", if (F > 4.14) "au-dessus de la borne haute à 10 %" else if (F < 3.17) "sous la borne basse à 10 %" else "entre les deux bornes à 10 %")
  }
}

partie7 <- function() {
  j <- retards()$j
  essais <- function(O, H, avenir) {
    A <- lapply(unique(janvier(O)), function(q) list(b = reference(pi, q)$b, a = ardl(j, 1, q)$b)); names(A) <- unique(janvier(O)); m <- function(o) A[[as.character(janvier(o))]]
    v <- sapply(O, function(o) cumul(pi[o + 1:H]))
    c(list(v - sapply(O, function(o) cumul(prevoir(m(o)$b, pi, o, H))), v - sapply(O, function(o) prevoir_ardl(m(o)$a, j, o, H))),
      if (avenir) list(v - sapply(O, function(o) prevoir_ardl(m(o)$a, j, o, H, TRUE))))
  }
  for (p in list(list("validation 2018-2020", 192, 228), list("test 2021-2025", 228, 288))) for (H in c(1, 3, 12)) {
    O <- p[[2]]:(p[[3]] - H); O <- O[O <= 276]; E <- essais(O, H, FALSE)
    dire(p[[1]], sprintf(", %2d mois (%d prévisions) : référence ", H, length(O)), f(rmse(E[[1]]), 2), ", ARDL ", f(rmse(E[[2]]), 2), ", t du gain ", f(t_nw(E[[1]]^2 - E[[2]]^2, H), 2),
         " ; erreurs moyennes ", f(mean(E[[1]]), 2), " et ", f(mean(E[[2]]), 2))
  }
  for (p in list(list("validation", 192, 228), list("test", 228, 276))) {
    O <- p[[2]]:(p[[3]] - 12); s <- f(sapply(essais(O, 12, TRUE), rmse), 2)
    dire(p[[1]], ", 12 mois, ", length(O), " prévisions où l'avenir de M2 est connu : référence ", s[1], ", ARDL ", s[2], ", ARDL qui connaît l'avenir de M2 et du dinar ", s[3])
  }
}

partie8 <- function() {
  j <- retards()$j
  for (a in 2014:2024) {
    Z <- resume(j, 1, 12 * (a - 2001)); dire("jusqu'à décembre ", a, " : alpha ", f(Z$alpha, 3), " (t = ", f(Z$t, 2), "), élasticités ", f(Z$theta[1], 2), " et ", f(Z$theta[2], 2), ", F ", f(Z$F, 2))
  }
  b <- ardl(j, 1, 228)$b; dire("prix en décembre, écart à la relation de long terme de 2002-2020 (en %, moyenne 2002-2020 nulle) :")
  u <- P[1:276] + (b[16] * m2 + b[17] * e[1:276]) / b[15]; u <- 100 * (u - mean(u[1:228])); a <- 2016:2024
  dire(paste0(a, ": ", f(u[12 * (a - 2001)], 1), collapse = " "))
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7, partie8)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:8
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
