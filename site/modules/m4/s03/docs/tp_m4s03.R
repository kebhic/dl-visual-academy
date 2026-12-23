# ============================================================================================
#  Module 4, séance 4.3 — Les intervalles conformes
#  Trier les erreurs passées, lire un rang : une couverture garantie, et ses limites
#  Parties 1 à 4 : nombres inventés et données SIMULÉES ; parties 5 à 7 : données RÉELLES (IPC d'Alger, ONS et Banque d'Algérie)
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m4s03.R        toutes les parties ;   Rscript tp_m4s03.R 5    une seule partie
# ============================================================================================
M <- 2147483647
f <- function(v, k = 3) { r <- sprintf(paste0("%.", k, "f"), ifelse(abs(v) < 0.5 * 10^-k, 0, v)); r[is.infinite(v)] <- "infini"; r }
dire <- function(...) cat(..., "\n", sep = "")

# Générateur de Park et Miller : x <- 16807 x mod (2^31 - 1) ; dix valeurs jetées. Uniformes, puis lois par inversion.
uniformes <- function(graine, n) {
  x <- graine; u <- numeric(n + 10)
  for (i in seq_len(n + 10)) { x <- (16807 * x) %% M; u[i] <- x / M }
  u[-(1:10)]
}

# Quantile conforme : le rang k = plafond de (n + 1)(1 - alpha) parmi les n scores triés ; infini si k > n.
# (Le terme 1e-9 évite qu'une erreur d'arrondi fasse passer un entier au rang suivant.)
rang <- function(n, alpha) ceiling((n + 1) * (1 - alpha) - 1e-9)
quantile_conforme <- function(scores, alpha) {
  n <- length(scores); k <- rang(n, alpha)
  if (k > n) Inf else if (k < 1) 0 else sort(scores, partial = k)[k]
}

# Trois lois d'erreurs simulées, toutes de moyenne nulle : normale, Student à 3 degrés de liberté, exponentielle centrée.
# La loi de Student à 3 degrés se fabrique avec quatre normales : z0 / racine((z1^2 + z2^2 + z3^2) / 3).
# u : une ligne par erreur, quatre colonnes.
erreurs_simulees <- function(loi, u) {
  if (loi == "normale") return(qnorm(u[, 1]))
  if (loi == "exponentielle") return(-log(u[, 1]) - 1)
  z <- qnorm(u); z[, 1] / sqrt((z[, 2]^2 + z[, 3]^2 + z[, 4]^2) / 3)
}

# Intervalles qui avancent dans le temps. e : erreurs ; h : délai avant de connaître une erreur (h mois).
# Pour chaque date i >= debut : demi-largeur q[i] calculée avec les seules erreurs connues (indices k <= i - h).
#   "fixe" : les erreurs connues à la date debut, pour toujours ; "croissant" : toutes les erreurs connues ;
#   "adaptatif" : comme "croissant", mais alpha bouge : alpha <- alpha + gamma (cible - 1 si l'erreur sort, 0 sinon).
avancer <- function(e, h, debut, alpha, methode, gamma = 0.05) {
  s <- abs(e); n <- length(e); q <- rep(NA_real_, n); a <- alpha
  for (i in debut:n) {
    if (methode == "adaptatif" && i - h >= debut) a <- a + gamma * (alpha - (s[i - h] > q[i - h]))
    connus <- s[seq_len((if (methode == "fixe") debut else i) - h)]
    q[i] <- if (a <= 0) Inf else if (a >= 1) 0 else quantile_conforme(connus, a)
  }
  q
}

# Calendrier hégirien arithmétique : date grégorienne du 1er jour d'un mois hégirien, puis part de Ramadan de chaque mois.
# r[1] = décembre 2001, r[t + 1] = mois t (t = 1 : janvier 2002).
date_hegire <- function(an, mois) {
  jj <- 1 + ceiling(29.5 * (mois - 1)) + (an - 1) * 354 + floor((3 + 11 * an) / 30) + 1948439.5 - 1
  as.Date(jj - 2440587.5, origin = "1970-01-01")
}
parts_ramadan <- function(n) {
  A <- date_hegire(1420:1450, 9); B <- date_hegire(1420:1450, 10)
  sapply(0:(n - 1), function(k) {
    an <- 2002 + (k - 1) %/% 12; q <- (k - 1) %% 12 + 1
    d0 <- as.Date(sprintf("%d-%02d-01", an, q)); d1 <- as.Date(sprintf("%d-%02d-01", an + q %/% 12, q %% 12 + 1))
    sum(pmax(0, as.numeric(pmin(d1, B)) - as.numeric(pmax(d0, A)))) / as.numeric(d1 - d0)
  })
}

# La série réelle : 297 mois, janvier 2002 à septembre 2026 ; pi = inflation mensuelle en %.
I <- read.csv("ipc_alger_2002_2026.csv")$indice; N <- length(I); pi <- c(NA, 100 * (I[-1] / I[-N] - 1)); r <- parts_ramadan(N + 13)

# La référence du projet (module 3) : 12 mois, deux retards, Ramadan du mois et du mois d'avant, par moindres carrés.
reference <- function(fin) {
  t <- 4:fin; X <- cbind(diag(12)[(t - 1) %% 12 + 1, ], pi[t - 1], pi[t - 2], r[t + 1], r[t])
  b <- as.vector(solve(crossprod(X), crossprod(X, pi[t]))); list(b = b, s = sqrt(sum((pi[t] - X %*% b)^2) / (length(t) - 16)))
}

# Inflation cumulée prévue sur H mois (o mois connus), et écart-type normal de son erreur : sigma x racine(somme des c_j^2),
# où c_j = psi_0 + ... + psi_j (les chocs s'additionnent dans le cumul).
prevoir <- function(m, o, H) {
  b <- m$b; y1 <- pi[o]; y2 <- pi[o - 1]; J <- 1
  for (t in o + 1:H) { v <- b[(t - 1) %% 12 + 1] + b[13] * y1 + b[14] * y2 + b[15] * r[t + 1] + b[16] * r[t]; y2 <- y1; y1 <- v; J <- J * (1 + v / 100) }
  psi <- c(1, b[13]); while (length(psi) < H) { k <- length(psi); psi <- c(psi, b[13] * psi[k] + b[14] * psi[k - 1]) }
  c(100 * (J - 1), m$s * sqrt(sum(cumsum(psi[1:H])^2)))
}

# Erreurs hors échantillon depuis janvier 2008 (72 mois connus) ; le modèle est réestimé chaque janvier.
DEBUT <- 72; TEST <- 228
erreurs_alger <- function(H) {
  A <- lapply(seq(DEBUT, N - 1, 12), reference); O <- DEBUT:(N - H)
  P <- sapply(O, function(o) prevoir(A[[(o - DEBUT) %/% 12 + 1]], o, H))
  list(e = 100 * (I[O + H] / I[O] - 1) - P[1, ], s = P[2, ])
}

# Bilan d'une période : part des erreurs hors de l'intervalle, largeur médiane, part d'intervalles infinis.
bilan <- function(e, q) paste0(f(100 * mean(abs(e) > q), 1), " % hors, largeur médiane ", f(2 * median(q), 2), ", infinis ", f(100 * mean(is.infinite(q)), 1), " %")

# Tableau comparatif : normal et trois versions conformes, en validation (2018-2020) et au test (2021-2025).
tableau <- function(H, alphas) {
  E <- erreurs_alger(H); e <- E$e; d <- TEST - DEBUT; v <- d - 36; fin <- 288 - H + 1 - DEBUT; a1 <- (v + 1):(d - H + 1); a2 <- (d + 1):fin
  for (a in alphas) for (nom in c("normal", "fixe", "croissant", "adaptatif")) {
    q <- if (nom == "normal") qnorm(1 - a / 2) * E$s else avancer(e, H, v + 1, a, nom); if (nom == "fixe") q[(d + 1):length(e)] <- avancer(e, H, d + 1, a, nom)[(d + 1):length(e)]
    dire("visé ", f(100 * a, 0), " % hors, ", sprintf("%-9s", nom), " : 2018-2020 ", bilan(e[a1], q[a1]), " ; 2021-2025 ", bilan(e[a2], q[a2]))
  }
}

partie1 <- function() {
  s <- c(0.7, 0.1, 1.4, 0.4, 2.1, 0.3, 0.8, 0.5, 1.0); dire("scores triés : ", paste(f(sort(s), 1), collapse = " "))
  for (a in c(0.5, 0.2, 0.1, 0.05)) dire("alpha ", a, " : rang ", rang(9, a), ", demi-largeur ", f(quantile_conforme(s, a), 1))
  for (a in c(0.2, 0.1, 0.05, 0.01)) dire("alpha ", a, " : il faut au moins ", ceiling(1 / a - 1e-9) - 1, " erreurs passées")
}

partie2 <- function(reps = 4000) for (loi in c("normale", "Student", "exponentielle")) for (n in c(19, 99)) {
  u <- matrix(uniformes(4301, reps * (n + 1) * 4), ncol = 4, byrow = TRUE); e <- matrix(erreurs_simulees(loi, u), n + 1)
  c <- e[1:n, ]; x <- abs(e[n + 1, ]); tri <- apply(abs(c), 2, sort)
  for (a in c(0.20, 0.05)) {
    normal <- mean(x <= qnorm(1 - a / 2) * sqrt(colMeans(c^2))); conf <- mean(x <= tri[rang(n, a), ])
    dire(loi, ", n = ", n, ", visé ", f(100 * (1 - a), 0), " % : normal ", f(100 * normal, 1), " %, conforme ", f(100 * conf, 1), " %")
  }
}

partie3 <- function(reps = 2000) for (n in c(19, 99, 499)) {
  k <- rang(n, 0.2); u <- matrix(uniformes(4302, reps * n), n); c <- apply(u, 2, function(x) sort(x)[k])        # couverture réelle de chaque tirage
  q <- sort(c)[c(reps %/% 20, reps - reps %/% 20)]
  dire("n = ", n, ", rang ", k, " : couverture moyenne ", f(100 * mean(c), 1), " % (théorie ", f(100 * k / (n + 1), 1), ") ; neuf calibrations sur dix entre ", f(100 * q[1], 1), " et ", f(100 * q[2], 1), " %")
}

partie4 <- function(reps = 200) {
  z <- matrix(qnorm(uniformes(4303, reps * 400)), 400); z[201:400, ] <- z[201:400, ] + 1.5
  for (nom in c("fixe", "croissant", "adaptatif")) {
    h <- apply(z, 2, function(e) abs(e) > avancer(e, 1, 101, 0.2, nom))
    dire(sprintf("%-9s", nom), " : hors de l'intervalle avant ", f(100 * mean(h[101:200, ]), 1), " %, dans les 50 dates après la rupture ", f(100 * mean(h[201:250, ]), 1), " %, ensuite ", f(100 * mean(h[251:400, ]), 1), " %")
  }
}

partie5 <- function() {
  e <- erreurs_alger(1)$e; n <- TEST - DEBUT; c <- abs(e[1:n]); q <- c(quantile_conforme(c, 0.2), quantile_conforme(c, 0.05))
  dire(length(e), " erreurs à 1 mois, janvier 2008 à septembre 2026 ; dont ", n, " avant 2021")
  dire("quantiles conformes à fin 2020 : 80 % -> ", f(q[1], 2), " (rang ", rang(n, 0.2), "), 95 % -> ", f(q[2], 2), " (rang ", rang(n, 0.05), ")")
  tableau(1, c(0.2, 0.05)); x <- abs(e[(289 - DEBUT):length(e)])
  dire("neuf mois de 2026, intervalles fixes : ", sum(x > q[1]), " hors des 80 %, ", sum(x > q[2]), " hors des 95 % ; mars : erreur ", f(e[291 - DEBUT], 2))
}

partie6 <- function() {
  e <- erreurs_alger(12)$e; d <- TEST - DEBUT; dire(length(e), " erreurs à 12 mois ; demi-largeur conforme à fin 2020 : ", f(avancer(e, 12, d + 1, 0.2, "fixe")[d + 1], 2)); tableau(12, 0.2)
  for (p in list(list(192, 217, "2018-2020"), list(228, 252, "départs 2021-2022"), list(252, 277, "départs 2023 à janvier 2025")))
    dire("erreur moyenne, ", p[[3]], " : ", f(mean(e[(p[[1]] - DEBUT + 1):(p[[2]] - DEBUT)]), 2))
}

partie7 <- function() {
  for (H in c(1, 12)) {
    e <- erreurs_alger(H)$e; d <- TEST - DEBUT; a2 <- (d + 1):(288 - H + 1 - DEBUT)
    for (g in c(0, 0.02, 0.05, 0.1)) { q <- avancer(e, H, d - 35, 0.2, "adaptatif", g); dire(sprintf("%2d", H), " mois, gamma ", f(g, 2), " : 2021-2025 ", bilan(e[a2], q[a2])) }
  }
  for (g in c(0.02, 0.05, 0.1)) dire("gamma ", f(g, 2), " : borne de Gibbs et Candès sur 60 mois, écart à la cible au plus ", f(100 * (0.8 + g) / (60 * g), 0), " points ; sur 600 mois, ", f(100 * (0.8 + g) / (600 * g), 0))
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
